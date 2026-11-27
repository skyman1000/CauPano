"""Train-free, instance-grouped native Qwen joint attention (single-image batch).

Joint order is [global text, entity text, target ERP, Local reference]. Native
weights, QK norms, RoPE and output projections are retained. Only conditional
attention is routed; the negative CFG pass uses the original processor."""

from collections import Counter
from contextlib import contextmanager

import numpy as np
import torch
from diffusers.models.transformers.transformer_qwenimage import apply_rotary_emb_qwen
from torch.nn import functional as F


def project_regions(objects, height, width, padding=1, supersample=4):
    """Independent ray/AABB supports, NOT segmentations or visibility estimates.

    Any intersecting sub-ray activates a packed image token. Keep overlaps and
    both sides of the longitude seam; periodic padding copies the edge supports.
    Sizes are full edge lengths in the x-right/y-up/z-forward camera frame.
    """
    lat = np.pi / 2 - (np.arange(height * supersample) + 0.5) / (height * supersample) * np.pi
    lon = (np.arange(width * supersample) + 0.5) / (width * supersample) * 2 * np.pi - np.pi
    rays = np.stack(
        np.broadcast_arrays(
            np.cos(lat[:, None]) * np.sin(lon), np.sin(lat[:, None]), np.cos(lat[:, None]) * np.cos(lon)
        ),
        axis=-1,
    )
    supports = []
    details = []
    parallel = np.abs(rays) < 1e-12
    denominator = np.where(parallel, 1.0, rays)
    for obj in objects:
        center = np.asarray(obj["center_local_m"])
        size = np.asarray(obj["size_aabb_local_m"])
        low, high = center - size / 2, center + size / 2
        a, b = low / denominator, high / denominator
        near = np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=-1)
        far = np.where(parallel, np.inf, np.maximum(a, b)).min(axis=-1)
        miss_parallel = (parallel & ((low > 0) | (high < 0))).any(axis=-1)
        hits = (far >= np.maximum(near, 0)) & ~miss_parallel
        mask = hits.reshape(height, supersample, width, supersample).any(axis=(1, 3))
        details.append(
            dict(
                id=obj["id"],
                name=obj["name"],
                active_core_tokens=int(mask.sum()),
                core_fraction=float(mask.mean()),
                camera_inside_AABB=bool(((low <= 0) & (high >= 0)).all()),
            )
        )
        if padding:
            mask = np.concatenate((mask[:, -padding:], mask, mask[:, :padding]), axis=1)
        supports.append(mask.reshape(-1))
    return torch.from_numpy(np.stack(supports, axis=1)), details


class RegionalContext:
    def __init__(self, features, support, chunk_size=256):
        self.features = features
        self.support = support.cpu().bool()
        self.chunk_size = chunk_size
        self.base_length = None
        self.masks = None
        self.regional_calls = 0
        self.original_calls = 0

    def append(self, embeddings, mask):
        assert embeddings.shape[0] == 1 and (mask is None or bool(mask.all()))
        self.base_length = embeddings.shape[1]
        extra = torch.cat(self.features, dim=0).to(embeddings)[None]
        return torch.cat((embeddings, extra), dim=1), None

    @property
    def text_length(self):
        return self.base_length + sum(x.shape[0] for x in self.features)

    def text_rope(self, frequencies):
        return frequencies

    def mask_rows(self, start, end, image_tokens):
        """Boolean SDPA mask: True permits attention, False means -infinity."""
        text = self.text_length
        target = self.support.shape[0]
        assert image_tokens >= target and self.support.shape[1] == len(self.features)
        owners = torch.repeat_interleave(
            torch.arange(len(self.features)), torch.tensor([x.shape[0] for x in self.features])
        )
        rows = torch.arange(start, end)
        allowed = torch.ones(end - start, text + image_tokens, dtype=torch.bool)
        # Global text and Local queries cannot directly read any entity text.
        allowed[:, self.base_length : text] = False
        target_rows = (rows >= text) & (rows < text + target)
        allowed[target_rows, self.base_length : text] = self.support[rows[target_rows] - text][:, owners]
        entity_rows = (rows >= self.base_length) & (rows < text)
        if entity_rows.any():
            group = owners[rows[entity_rows] - self.base_length]
            allowed[entity_rows, self.base_length : text] = group[:, None] == owners[None, :]
            allowed[entity_rows, text : text + target] = self.support[:, group].T
        # All image-to-image links remain native. Each entity reads global text,
        # itself, its target region and the observed Local reference.
        return allowed

    def attention(self, query, key, value):
        length = query.shape[1]
        image_tokens = length - self.text_length
        if self.masks is None:
            self.masks = [
                self.mask_rows(i, min(i + self.chunk_size, length), image_tokens).to(query.device)[None, None]
                for i in range(0, length, self.chunk_size)
            ]
        q, k, v = (x.transpose(1, 2) for x in (query, key, value))
        outputs = [
            F.scaled_dot_product_attention(
                q[:, :, i : i + self.chunk_size], k, v, attn_mask=mask, dropout_p=0.0, is_causal=False
            )
            for i, mask in zip(range(0, length, self.chunk_size), self.masks)
        ]
        return torch.cat(outputs, dim=2).transpose(1, 2)


class RegionalProcessor:
    def __init__(self, original, controller):
        self.original = original
        self.controller = controller

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        encoder_hidden_states_mask=None,
        attention_mask=None,
        image_rotary_emb=None,
    ):
        ctx = self.controller.context
        if not self.controller.regional_active:
            self.controller.calls["native_" + str(self.controller.branch)] += 1
            if ctx is not None:
                ctx.original_calls += 1
            return self.original(
                attn,
                hidden_states,
                encoder_hidden_states,
                encoder_hidden_states_mask,
                attention_mask,
                image_rotary_emb,
            )
        assert encoder_hidden_states.shape[1] == ctx.text_length
        assert attention_mask is None and encoder_hidden_states_mask is None
        self.controller.calls["regional_cond"] += 1
        ctx.regional_calls += 1
        iq, ik, iv = (
            fn(hidden_states).unflatten(-1, (attn.heads, -1)) for fn in (attn.to_q, attn.to_k, attn.to_v)
        )
        tq, tk, tv = (
            fn(encoder_hidden_states).unflatten(-1, (attn.heads, -1))
            for fn in (attn.add_q_proj, attn.add_k_proj, attn.add_v_proj)
        )
        if attn.norm_q is not None:
            iq = attn.norm_q(iq)
        if attn.norm_k is not None:
            ik = attn.norm_k(ik)
        if attn.norm_added_q is not None:
            tq = attn.norm_added_q(tq)
        if attn.norm_added_k is not None:
            tk = attn.norm_added_k(tk)
        if image_rotary_emb is not None:
            img_freqs, txt_freqs = image_rotary_emb
            txt_freqs = ctx.text_rope(txt_freqs)
            iq = apply_rotary_emb_qwen(iq, img_freqs, use_real=False)
            ik = apply_rotary_emb_qwen(ik, img_freqs, use_real=False)
            tq = apply_rotary_emb_qwen(tq, txt_freqs, use_real=False)
            tk = apply_rotary_emb_qwen(tk, txt_freqs, use_real=False)
        query = torch.cat((tq, iq), dim=1)
        key, value = torch.cat((tk, ik), dim=1), torch.cat((tv, iv), dim=1)
        result = ctx.attention(query, key, value)
        result = result.flatten(2, 3).to(query.dtype)
        text, image = result[:, : ctx.text_length], result[:, ctx.text_length :]
        image = attn.to_out[0](image.contiguous())
        if len(attn.to_out) > 1:
            image = attn.to_out[1](image)
        return image, attn.to_add_out(text.contiguous())


class RegionalController:
    """Install once, select one case per call, restore original methods on close."""

    def __init__(self, pipe, prompt):
        self.pipe = pipe
        self.context = None
        self.branch = None
        self.step_index = -1
        self.calls = Counter()
        self.encode = pipe.encode_prompt
        self.cache = pipe.transformer.cache_context
        self.processors = dict(pipe.transformer.attn_processors)

        def encode(prompt, image=None, **kwargs):
            embeddings, mask = self.encode(prompt=prompt, image=image, **kwargs)
            if self.context is not None and prompt == self.prompt:
                embeddings, mask = self.context.append(embeddings, mask)
            return embeddings, mask

        @contextmanager
        def cache(name):
            self.branch = name
            if name == "cond":
                self.step_index += 1
            try:
                with self.cache(name):
                    yield
            finally:
                self.branch = None

        self.prompt = prompt
        pipe.encode_prompt = encode
        pipe.transformer.cache_context = cache
        pipe.transformer.set_attn_processor(
            {k: RegionalProcessor(v, self) for k, v in self.processors.items()}
        )

    @property
    def regional_active(self):
        return self.context is not None and self.branch == "cond"

    def close(self):
        self.pipe.encode_prompt = self.encode
        self.pipe.transformer.cache_context = self.cache
        self.pipe.transformer.set_attn_processor(self.processors.copy())
        self.context = None
