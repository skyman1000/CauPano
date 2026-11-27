"""Panorama LoRA hyperparameters and step-wise warmup."""

PANORAMA_PROFILE = dict(
    height=1024,
    batch_size=1,
    accumulation_steps=4,
    learning_rate=5e-5,
    rank=64,
    lora_alpha=64,
    lora_dropout=0.05,
    padding_columns=1,
    lambda_cube=0.5,
    lambda_yaw=0.5,
    geometry_start_epoch=2,
    augment=True,
    weighting_scheme="none",
    logit_mean=0.0,
    logit_std=1.0,
    mode_scale=1.29,
    seed=0,
    mask_reduction="valid",
    drop_last=True,
    vae_dtype="float32",
)


def lr_multiplier(step, warmup_steps):
    return min(1.0, step / warmup_steps) if warmup_steps else 1.0
