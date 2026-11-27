"""User-run GPU caching, strictly local weights; never train the frozen models."""


def check_condition(path):
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as tensors:
        if set(tensors.keys()) != {"embeddings", "mask", "reference", "ref_shape"}:
            raise ValueError("Wrong native condition cache")
        es = tensors.get_slice("embeddings").get_shape()
        ms = tensors.get_slice("mask").get_shape()
        rs = tensors.get_slice("reference").get_shape()
        if len(es) != 2 or es[1] != 3584 or ms != [es[0]] or len(rs) != 2 or rs[1] != 64:
            raise ValueError("Native condition dimensions differ")


def check_posterior(path, height):
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as tensors:
        if set(tensors.keys()) != {"mean", "std"}:
            raise ValueError("Wrong posterior cache")
        expected = [1, 16, 1, height // 8, height // 4]
        if any(tensors.get_slice(key).get_shape() != expected for key in ("mean", "std")):
            raise ValueError("Target posterior resolution differs")


def build_inputs(pack, plan, rows, device):
    """Generate frozen reference features and FP32 target posteriors when absent."""
    import gc
    from pathlib import Path

    import numpy as np
    import torch
    from diffusers import AutoencoderKLQwenImage, QwenImageEditPlusPipeline
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
        CONDITION_IMAGE_SIZE,
        VAE_IMAGE_SIZE,
        calculate_dimensions,
    )
    from PIL import Image

    from caupano.control.records import atomic_tensors, target_image
    from caupano.panorama.data import local_image

    def missing(cache, folder, check):
        pending = []
        for row in rows:
            path = Path(row[cache]).resolve()
            if path.exists():
                check(path)
            elif path.is_relative_to(pack / folder):
                pending.append(row)
            else:
                raise FileNotFoundError(f"Reused input cache is missing: {path}")
        return pending

    height = plan["height"]
    references = missing("condition_cache", "reference", check_condition)
    targets = missing("posterior_cache", "posterior", lambda path: check_posterior(path, height))
    if not references and not targets:
        return
    snapshot = plan["base_snapshot"]
    vae = (
        AutoencoderKLQwenImage.from_pretrained(
            snapshot,
            subfolder="vae",
            torch_dtype=torch.float32,
            local_files_only=True,
        )
        .requires_grad_(False)
        .eval()
        .to(device=device, dtype=torch.float32)
    )
    if references:
        pipe = QwenImageEditPlusPipeline.from_pretrained(
            snapshot,
            transformer=None,
            vae=vae,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        pipe.text_encoder.requires_grad_(False).eval().to(device)
        with torch.inference_mode():
            for row in references:
                image = local_image(row)
                aspect = image.width / image.height
                cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, aspect)
                vw, vh = calculate_dimensions(VAE_IMAGE_SIZE, aspect)
                condition = pipe.image_processor.resize(image, ch, cw)
                pixels = (
                    pipe.image_processor.preprocess(image, vh, vw)
                    .unsqueeze(2)
                    .to(device, torch.bfloat16)
                    .float()
                )
                embedding, mask = pipe.encode_prompt(
                    prompt=plan["instruction"], image=[condition], device=device
                )
                latent = pipe._encode_vae_image(pixels, generator=None).to(torch.bfloat16)
                reference = pipe._pack_latents(latent, 1, latent.shape[1], latent.shape[3], latent.shape[4])
                if mask is None:
                    mask = torch.ones(embedding.shape[:2], device=device, dtype=torch.bool)
                atomic_tensors(
                    row["condition_cache"],
                    dict(
                        embeddings=embedding[0],
                        mask=mask[0].bool(),
                        reference=reference[0],
                        ref_shape=torch.tensor([1, vh // 16, vw // 16]),
                    ),
                )
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    if 2 ** len(vae.temperal_downsample) != 8:
        raise ValueError("Expected VAE factor eight")
    with torch.inference_mode():
        for row in targets:
            rgb = target_image(row).resize((2 * height, height), Image.Resampling.BICUBIC)
            pixels = torch.from_numpy(np.array(rgb).copy()).permute(2, 0, 1).float() / 127.5 - 1
            posterior = vae.encode(pixels[None, :, None].to(device)).latent_dist
            atomic_tensors(row["posterior_cache"], dict(mean=posterior.mean, std=posterior.std))
