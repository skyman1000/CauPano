"""Semantic object tokens, unchanged Fourier geometry and target-only attention."""

import torch
from torch.nn import functional as F


def region_weights(instance, valid, object_ids, size):
    """Equal weight per represented instance, fractional area on the latent grid.

    Construct pixel mass before area pooling. Even a subcell object is retained;
    a large object cannot dominate merely because it covers more pixels.
    """
    ids = torch.as_tensor(instance, dtype=torch.long)
    valid = torch.as_tensor(valid, dtype=torch.bool)
    if ids.ndim != 2 or valid.shape != ids.shape:
        raise ValueError("Expected matching 2D instance and loss-valid maps")
    represented = valid & torch.isin(ids, torch.as_tensor(list(object_ids), dtype=torch.long))
    mass = torch.zeros(ids.shape, dtype=torch.float32)
    if represented.any():
        _, inverse, counts = torch.unique(ids[represented], return_inverse=True, return_counts=True)
        mass[represented] = 1.0 / (len(counts) * counts[inverse].float())
        mass *= ids.numel()
    weights = F.interpolate(mass[None, None], size=size, mode="area")[0, 0]
    # area pooling is mass preserving for the 512->128 default; explicitly
    # normalize for other supported integer sizes too.
    if represented.any():
        weights /= weights.mean()
    return weights


def object_region_loss(prediction, target, weights):
    if (
        prediction.shape != target.shape
        or prediction.ndim != 5
        or prediction.shape[2] != 1
        or prediction.shape[0] != 1
    ):
        raise ValueError("Region weighting supports one sample: expected matching 1,C,1,H,W velocity tensors")
    if weights.shape != prediction.shape[-2:] or not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Invalid latent object weights")
    error = (prediction.float() - target.float()).square().mean(dim=(0, 1, 2))
    return (error * weights.float()).mean()
