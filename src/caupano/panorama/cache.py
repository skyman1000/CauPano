"""Cache native Edit image+text embeddings and clean reference latents, no target ERP."""

import argparse
import json
from pathlib import Path

import caupano.io as io
import caupano.panorama.data as panorama_data
from caupano.panorama.compat import CACHE_ENCODERS

CONDITION_RECIPE = "caupano.panorama.conditioning.v1"


def check_encoder(config):
    if not (
        config.get("recipe") == CONDITION_RECIPE
        or ("recipe" not in config and config.get("cache_sources") in CACHE_ENCODERS)
    ):
        raise ValueError("Unrecognized conditioning encoder recipe")
    return {k: v for k, v in config.items() if k not in {"recipe", "cache_sources"}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prompt-file", type=Path, default=panorama_data.DEFAULT_PROMPT)
    p.add_argument("--model", default=io.DEFAULT_MODEL)
    p.add_argument("--revision")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    io.require_versions()
    import torch
    from diffusers import AutoencoderKLQwenImage, QwenImageEditPlusPipeline
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
        CONDITION_IMAGE_SIZE,
        VAE_IMAGE_SIZE,
        calculate_dimensions,
    )
    from safetensors.torch import load_file, save_file

    rows = panorama_data.paired_rows(args.manifest, "train")
    snapshot = io.model_snapshot(args.model, args.revision, args.local_files_only)
    prompt = args.prompt_file.read_text().strip()
    if not prompt:
        raise ValueError("Empty instruction")
    config = dict(
        conditioning=panorama_data.CONDITIONING,
        base_snapshot=snapshot,
        versions=io.versions(),
        manifest_sha256=io.sha256(args.manifest),
        prompt=prompt,
        flip_variants=[False, True],
        reference_vae_dtype="float32",
        reference_sampling="mode",
        max_sequence_length=1024,
        recipe=CONDITION_RECIPE,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    meta = args.output / "cache_config.json"
    if meta.exists():
        if check_encoder(json.loads(meta.read_text())) != check_encoder(config):
            raise ValueError("Cache configuration changed; use a new output")
    elif any(args.output.iterdir()):
        raise ValueError("Cache directory has no provenance")
    else:
        io.atomic_json(meta, config)
    pipe = None
    for i, row in enumerate(rows):
        for flip in (False, True):
            path = args.output / (panorama_data.cache_key(row, flip) + ".safetensors")
            if path.exists():
                tensors = load_file(str(path))
                if set(tensors) != {"embeddings", "mask", "reference", "ref_shape"}:
                    raise ValueError("Invalid cache entry")
                continue
            if pipe is None:
                vae = AutoencoderKLQwenImage.from_pretrained(
                    snapshot, subfolder="vae", torch_dtype=torch.float32, local_files_only=True
                )
                pipe = QwenImageEditPlusPipeline.from_pretrained(
                    snapshot, transformer=None, vae=vae, torch_dtype=torch.bfloat16, local_files_only=True
                )
                pipe.text_encoder.requires_grad_(False).eval().to(args.device)
                pipe.vae.requires_grad_(False).eval().to(device=args.device, dtype=torch.float32)
            image = panorama_data.local_image(row, flip)
            cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, image.width / image.height)
            vw, vh = calculate_dimensions(VAE_IMAGE_SIZE, image.width / image.height)
            condition = pipe.image_processor.resize(image, ch, cw)
            pixels = (
                pipe.image_processor.preprocess(image, vh, vw)
                .unsqueeze(2)
                .to(args.device, torch.bfloat16)
                .float()
            )  # Match native prepare_latents input cast
            with torch.inference_mode():
                emb, mask = pipe.encode_prompt(
                    prompt=prompt, image=[condition], device=torch.device(args.device)
                )
                latent = pipe._encode_vae_image(pixels, generator=None).to(torch.bfloat16)
                ref = pipe._pack_latents(latent, 1, latent.shape[1], latent.shape[3], latent.shape[4])
            if mask is None:
                mask = torch.ones(emb.shape[:2], device=emb.device, dtype=torch.bool)
            data = dict(
                embeddings=emb[0].cpu().contiguous(),
                mask=mask[0].bool().cpu().contiguous(),
                reference=ref[0].cpu().contiguous(),
                ref_shape=torch.tensor([1, vh // 16, vw // 16]),
            )
            if not all(torch.isfinite(v).all() for v in data.values()):
                raise FloatingPointError("Nonfinite conditioning cache")
            tmp = path.with_suffix(".tmp")
            save_file(data, str(tmp))
            tmp.replace(path)
        print(f"[{i + 1}/{len(rows)}] {row['id']}", flush=True)
    io.atomic_json(args.output / "complete.json", dict(count=len(rows) * 2, config_sha256=io.sha256(meta)))
