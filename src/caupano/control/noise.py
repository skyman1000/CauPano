"""Deterministically sample a target posterior, flow noise and training timestep."""

import torch


def draw_latents(posterior, mean, std, seed, index, num_timesteps):
    """Use the global sample position to reproduce noise across resume and rank counts."""
    if any(t.device.type != "cpu" for t in (posterior["mean"], posterior["std"], mean, std)):
        raise ValueError("Paired latent sampling uses CPU tensors")
    generator = torch.Generator(device="cpu").manual_seed(seed * 1000003 + index)
    sampled = posterior["mean"].float() + posterior["std"].float() * torch.randn(
        posterior["std"].shape, generator=generator
    )
    clean = ((sampled - mean) / std).to(torch.bfloat16)
    noise = torch.randn(clean.shape, generator=generator, dtype=torch.float32).to(torch.bfloat16)
    timestep = int(torch.randint(num_timesteps, (1,), generator=generator))
    return clean, noise, timestep
