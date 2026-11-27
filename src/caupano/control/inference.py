"""Matched validation: frozen Panorama / trained GT / trained predicted state.

CPU preparation and gallery; CUDA cache/render stages are user-run only.
The entity encoder, RoPE offsets and full-state routing match this trainer."""

from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, set_peft_model_state_dict
from peft.tuners.lora.layer import LoraLayer
from safetensors.torch import load_file

import caupano.control.attention as attention
import caupano.control.data as control_data
import caupano.control.model as control_model
import caupano.control.state_fields as state_fields
import caupano.matterport.build as build


def predicted_objects(state):
    """Same full-state contract as GT: concrete names and valid camera AABBs.

    Raw category is preferred to a descriptive sentence. A concrete description
    recovers specific nouns such as telephone from a generic `objects` category.
    Observation flags never select, clip, rotate or move objects.
    """
    if (
        state["frame"] != "local_view_x_right_y_image_up_z_forward_metres"
        or state["scene_gt_used"] is not False
    ):
        raise ValueError("Predicted state must be camera-local and independent of scene GT")
    objects = []
    excluded = []
    seen = set()
    for obj in state["objects"]:
        oid = str(obj["track_id"])
        if oid in seen:
            raise ValueError("Duplicate predicted object ID: " + oid)
        seen.add(oid)
        name = next(
            (
                control_data.normalize(n)
                for n in (obj.get("raw_category"), obj.get("description"))
                if n and control_data.concrete(n)
            ),
            None,
        )
        center, size = state_fields.value(obj, "center_local_m"), state_fields.value(obj, "size_aabb_local_m")
        if name is None:
            excluded.append(dict(id=oid, reason="generic or absent name"))
            continue
        if center is None or size is None:
            excluded.append(dict(id=oid, reason="geometry marked unknown"))
            continue
        c, s = np.asarray(center, dtype=float), np.asarray(size, dtype=float)
        if c.shape != (3,) or s.shape != (3,) or not np.isfinite([c, s]).all() or (s <= 0).any():
            raise ValueError("Invalid predicted geometry: " + oid)
        objects.append(dict(id=oid, name=name, center_local_m=c.tolist(), size_aabb_local_m=s.tolist()))
    return objects, excluded


def supports(objects, plan):
    h = plan["height"] // 16
    w = 2 * h
    pad = plan["padding_columns"]
    if not objects:
        return torch.zeros(h * (w + 2 * pad), 0, dtype=torch.bool), []
    return attention.project_regions(objects, h, w, pad, plan["projection_supersample"])


def load_panorama_adapter(model, pano):
    config = build.read(pano / "pano_config.json")
    model.add_adapter(
        LoraConfig(
            r=config["rank"],
            lora_alpha=config["lora_alpha"],
            lora_dropout=0.0,
            target_modules=config["targets"],
        ),
        adapter_name="pano",
    )
    result = set_peft_model_state_dict(
        model, load_file(str(pano / "adapter_resume.safetensors")), adapter_name="pano"
    )
    if result.unexpected_keys or any("lora_" in k for k in result.missing_keys):
        raise ValueError("Incomplete Panorama weights")
    model.to(dtype=torch.bfloat16)


def load_adapters(model, protocol):
    load_panorama_adapter(model, Path(protocol["base_checkpoint"]))
    model.add_adapter(
        LoraConfig(
            r=protocol["control_rank"],
            lora_alpha=protocol["control_alpha"],
            lora_dropout=0.0,
            target_modules=control_model.IMAGE + control_model.TEXT,
        ),
        adapter_name="control",
    )
    result = set_peft_model_state_dict(
        model, load_file(str(Path(protocol["checkpoint"]) / "control.safetensors")), adapter_name="control"
    )
    # PEFT also reports the other named adapter as missing; only this adapter is
    # required in its own state dict. No missing control tensor is accepted.
    if result.unexpected_keys or any(".control." in k and "lora_" in k for k in result.missing_keys):
        raise ValueError("Incomplete control weights")
    model.set_adapters(["pano", "control"], weights=[protocol["pano_lora_scale"], protocol["control_scale"]])
    model.requires_grad_(False).eval()


class TrainedController(attention.RegionalController):
    """Match CFG conditioning: control on conditional state, off otherwise."""

    def __init__(self, pipe, prompt, scale):
        super().__init__(pipe, prompt)
        self.scale = scale
        self.branch_scales = Counter()
        self.layers = [
            m for m in pipe.transformer.modules() if isinstance(m, LoraLayer) and "control" in m.scaling
        ]
        if not self.layers:
            raise ValueError("No control LoRA layers loaded")
        regional_cache = pipe.transformer.cache_context

        @contextmanager
        def cache(name):
            weight = self.scale if name == "cond" and self.context is not None else 0.0
            self.set_scale(weight)
            self.branch_scales[(name, weight)] += 1
            try:
                with regional_cache(name):
                    yield
            finally:
                self.set_scale(0.0)

        pipe.transformer.cache_context = cache
        self.set_scale(0.0)

    def set_scale(self, weight):
        for layer in self.layers:
            layer.set_scale("control", weight)

    def reset(self, context):
        self.context = context
        self.step_index = -1
        self.calls.clear()
        self.branch_scales.clear()


def generate(image, state, output, model, panorama, control, *, seed=0, steps=28, cfg=4.0):
    """Generate one ERP with the training contract and the native Edit CFG passes."""
    import gc
    import math
    from tempfile import TemporaryDirectory

    from diffusers import AutoencoderKLQwenImage, QwenImageEditPlusPipeline
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
        CONDITION_IMAGE_SIZE,
        calculate_dimensions,
    )
    from PIL import Image

    from caupano.backbone.eval import enforce_inference_eval
    from caupano.backbone.pipeline import PairedPanoPipeline
    from caupano.control.cache import encode_entities
    from caupano.control.denoising import (
        NativeProbe,
        initial_noise,
        validate_observation,
    )
    from caupano.control.memory import configure_pipeline_memory
    from caupano.io import model_snapshot, require_versions, sha256

    if (state is None) != (control is None):
        raise ValueError("Supply both --state and --control for controlled generation")
    if not 0 <= seed < 2**63 or steps < 1 or not math.isfinite(cfg) or cfg <= 1:
        raise ValueError("Generation needs a nonnegative 63-bit seed, positive steps and CFG > 1")
    output = Path(output).resolve()
    panorama = Path(panorama).resolve()
    if not any((panorama / name).is_file() for name in ("COMPLETE.json", "SMOKE_COMPLETE.json")):
        raise ValueError("Provide a completed Panorama checkpoint")
    require_versions()
    snapshot = model_snapshot(model, local_files_only=True)
    pano = build.read(panorama / "pano_config.json")
    model_config = build.read(Path(snapshot) / "transformer/config.json")
    protocol = dict(
        base_snapshot=snapshot,
        base_checkpoint=str(panorama),
        height=pano["height"],
        width=pano["width"],
        padding_columns=pano["padding_columns"],
        latent_channels=model_config["in_channels"] // 4,
        prompt=pano["prompt"],
        negative_prompt=" ",
        pano_lora_scale=0.5,
        steps=steps,
        text_cfg=cfg,
        chunk_size=1024,
        projection_supersample=4,
    )
    objects, excluded = [], []
    if control is not None:
        control = Path(control).resolve()
        receipt = build.read(control / "COMPLETE.json")
        config = build.read(control / "config.json")
        plan = config["plan"]
        if (plan["height"], plan["padding_columns"], plan["instruction"]) != (
            protocol["height"],
            protocol["padding_columns"],
            protocol["prompt"],
        ):
            raise ValueError("Panorama and Control disagree on image dimensions, padding or instruction")
        baked_panorama = Path(plan["base_checkpoint"]) / "adapter_resume.safetensors"
        requested_panorama = panorama / "adapter_resume.safetensors"
        if baked_panorama.is_file() and baked_panorama != requested_panorama:
            if sha256(baked_panorama) != sha256(requested_panorama):
                raise ValueError("Provide the Panorama weights used to train this Control checkpoint")
        protocol.update(
            checkpoint=str(control),
            checkpoint_step=receipt["step"],
            control_rank=config["rank"],
            control_alpha=config["alpha"],
            control_scale=config["control_scale"],
            pano_lora_scale=config["pano_scale"],
            projection_supersample=plan["projection_supersample"],
        )
        objects, excluded = predicted_objects(build.read(state))
    inputs = dict(
        settings=protocol, seed=seed, rgb_sha256=sha256(image), state_sha256=sha256(state) if state else None
    )
    if output.exists():
        record = build.read(output / "generation.json")
        if not (output / "panorama.png").is_file() or any(record.get(k) != v for k, v in inputs.items()):
            raise ValueError("Existing generation differs. Choose a new output directory.")
        return output / "panorama.png"
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("Allocate a BF16 CUDA GPU for generation")
    torch.cuda.set_device(0)
    with Image.open(image) as source:
        local = source.convert("RGB")
    context = None
    if objects:
        vl = QwenImageEditPlusPipeline.from_pretrained(
            snapshot,
            transformer=None,
            vae=None,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
        vl.text_encoder.requires_grad_(False).eval().to("cuda:0")
        width, height = calculate_dimensions(CONDITION_IMAGE_SIZE, local.width / local.height)
        resized = vl.image_processor.resize(local, height, width)
        with torch.inference_mode():
            values = encode_entities(vl, resized, objects, protocol["prompt"], "cuda:0")
        del vl
        gc.collect()
        torch.cuda.empty_cache()
        support, _ = supports(objects, protocol)
        lengths = values["entity_lengths"].tolist()
        context = control_model.FullGTContext(
            list(values["entities"].split(lengths)),
            support,
            values["entity_offsets"].tolist(),
            protocol["chunk_size"],
        )
    vae = AutoencoderKLQwenImage.from_pretrained(
        snapshot,
        subfolder="vae",
        torch_dtype=torch.float32,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    pipe = PairedPanoPipeline.from_pretrained(
        snapshot,
        vae=vae,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    pipe.vae.to(dtype=torch.float32)
    if control is not None:
        load_adapters(pipe.transformer, protocol)
    else:
        load_panorama_adapter(pipe.transformer, panorama)
        pipe.transformer.set_adapters(["pano"], weights=[protocol["pano_lora_scale"]])
    pipe.enable_pano(protocol["padding_columns"])
    for module in (pipe.transformer, pipe.vae, pipe.text_encoder):
        enforce_inference_eval(module)
        module.requires_grad_(False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".render-", dir=output.parent) as directory:
        stage = Path(directory) / "scene"
        configure_pipeline_memory(pipe, stage)
        controller = None
        if control is not None:
            controller = TrainedController(pipe, protocol["prompt"], protocol["control_scale"])
            controller.reset(context)
        probe = NativeProbe(pipe)
        noise = initial_noise(protocol, seed)
        probe.reset(noise, protocol["height"], protocol["width"], protocol["padding_columns"])
        try:
            with torch.inference_mode():
                result = pipe(
                    image=local,
                    prompt=protocol["prompt"],
                    negative_prompt=protocol["negative_prompt"],
                    height=protocol["height"],
                    width=protocol["width"],
                    num_inference_steps=steps,
                    true_cfg_scale=cfg,
                    generator=torch.Generator(device="cpu").manual_seed(seed),
                    latents=noise.clone(),
                ).images[0]
            observed = probe.result()
            validate_observation(observed, 1, steps)
            if result.size != (protocol["width"], protocol["height"]):
                raise ValueError("Generated ERP dimensions differ from the checkpoint")
            routing = {}
            if controller is not None:
                active = context is not None
                calls = steps * len(controller.processors)
                expected = {"regional_cond" if active else "native_cond": calls, "native_uncond": calls}
                expected_scales = Counter(
                    {("cond", protocol["control_scale"] if active else 0.0): steps, ("uncond", 0.0): steps}
                )
                if dict(controller.calls) != expected or controller.branch_scales != expected_scales:
                    raise RuntimeError("Observed regional or CFG adapter routing differs")
                routing = dict(controller.calls)
            result.save(stage / "panorama.png")
            build.atomic_json(
                stage / "generation.json",
                dict(
                    **inputs,
                    object_count=len(objects),
                    excluded=excluded,
                    observed=observed,
                    routing=routing,
                    timesteps=pipe.scheduler.timesteps.detach().float().cpu().tolist(),
                ),
            )
            stage.rename(output)
        finally:
            probe.close()
            if controller is not None:
                controller.set_scale(0.0)
                controller.close()
    return output / "panorama.png"


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate a 2:1 panoramic image from local RGB and object state"
    )
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--panorama", type=Path, required=True)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seed-mode", choices=("shared", "per-id"), default="shared")
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--cfg", type=float, default=4.0)
    args = parser.parse_args()
    if args.seed_mode == "per-id":
        from caupano.io import per_image_seed

        scene_id = build.read(args.state)["id"] if args.state else args.image.stem
        args.seed = per_image_seed(args.seed, scene_id)
    print(
        generate(
            args.image,
            args.state,
            args.output,
            args.model,
            args.panorama,
            args.control,
            seed=args.seed,
            steps=args.steps,
            cfg=args.cfg,
        )
    )
