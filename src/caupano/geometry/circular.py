"""DiT360 position-aware circular token padding for native QwenImage.

Repeat both boundary tokens and their ORIGINAL complex RoPE frequencies.
Training uses temporary padding; inference can keep the padded state for all
scheduler steps, as in the upstream DiT360 pipeline. Text RoPE uses the original
image shape. No changes to parameter names or attention kernels."""

import torch


def pad_columns(x, h, w, n):
    if not 0 < n <= w or x.shape[-2] != h * w:
        raise ValueError("Invalid circular padding or token count")
    grid = x.reshape(*x.shape[:-2], h, w, x.shape[-1])
    return torch.cat((grid[..., -n:, :], grid, grid[..., :n, :]), dim=-2).flatten(-3, -2)


def crop_columns(x, h, w, n):
    grid = x.reshape(*x.shape[:-2], h, w + 2 * n, x.shape[-1])
    return grid[..., n : n + w, :].flatten(-3, -2)
