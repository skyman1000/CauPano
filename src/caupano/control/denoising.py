"""User-run frozen Panorama: Local alone versus Local + named predicted ERP."""

import math
from contextlib import contextmanager

import torch


def initial_noise(protocol, seed):
    # Matches native _pack_latents layout, before the inherited target-only padding.
    h, w = protocol["height"] // 8, protocol["width"] // 8
    c = protocol["latent_channels"]
    z = torch.randn(
        (1, 1, c, h, w), generator=torch.Generator(device="cpu").manual_seed(seed), dtype=torch.bfloat16
    )
    return (
        z.view(1, 1, c, h // 2, 2, w // 2, 2)
        .permute(0, 1, 3, 5, 2, 4, 6)
        .reshape(1, (h // 2) * (w // 2), c * 4)
    )


def validate_observation(observed, nrefs, steps):
    if (
        observed["cfg_calls"] != dict(cond=steps, uncond=steps)
        or observed["forward_calls"] != 2 * steps
        or observed["reference_counts"] != [nrefs]
        or observed["first_target_matches_explicit_noise"] is not True
        or observed["VL_image_counts"] != [nrefs, nrefs]
    ):
        raise ValueError(
            "Actual native image/CFG/noise observations do not match the requested two-arm comparison"
        )


class NativeProbe:
    """Observe native inputs, never replace a forward output or insert World."""

    def __init__(self, pipe):
        self.pipe = pipe
        self.model = pipe.transformer
        self.original = self.model.cache_context
        self.had_instance = "cache_context" in self.model.__dict__
        self.instance = self.model.__dict__.get("cache_context")

        @contextmanager
        def counted(name):
            if name not in ("cond", "uncond"):
                raise ValueError("Unexpected CFG context")
            self.cfg[name] += 1
            with self.original(name):
                yield

        self.model.cache_context = counted
        self.handles = [
            self.model.register_forward_pre_hook(self.before, with_kwargs=True),
            pipe.text_encoder.register_forward_pre_hook(self.text_before, with_kwargs=True),
        ]

    def reset(self, noise, height, width, padding):
        from caupano.geometry.circular import pad_columns

        self.noise = pad_columns(noise, height // 16, width // 16, padding) if padding else noise
        self.cfg = dict(cond=0, uncond=0)
        self.calls = 0
        self.refs = set()
        self.shapes = []
        self.vl = []
        self.noise_ok = None

    def text_before(self, module, args, kwargs):
        grid = kwargs.get("image_grid_thw")
        self.vl.append(0 if grid is None else int(grid.shape[0]))

    def before(self, module, args, kwargs):
        shapes = kwargs["img_shapes"]
        shape = shapes[0]
        if any(s != shape for s in shapes) or len(shape) < 2:
            raise ValueError("Unexpected native multi-reference shapes")
        target = math.prod(shape[0])
        x = kwargs["hidden_states"]
        if x.shape[1] != sum(math.prod(s) for s in shape):
            raise ValueError("Target/reference boundary differs")
        self.calls += 1
        self.refs.add(len(shape) - 1)
        if self.calls == 1:
            self.noise_ok = torch.equal(x[:, :target].detach().cpu(), self.noise)
            self.shapes = [list(s) for s in shape]

    def result(self):
        return dict(
            cfg_calls=self.cfg,
            forward_calls=self.calls,
            reference_counts=sorted(self.refs),
            first_target_matches_explicit_noise=self.noise_ok,
            VL_image_counts=self.vl,
            first_image_shapes=self.shapes,
        )

    def close(self):
        for h in self.handles:
            h.remove()
        if self.had_instance:
            self.model.cache_context = self.instance
        else:
            del self.model.cache_context
        self.noise = None
