"""Flow matching and spherical velocity supervision for paired Panorama LoRA."""

import random

import torch
import torch.nn.functional as F

from caupano.geometry.cubemap import cube_map_from_equirectangular
from caupano.geometry.yaw import equirectangular_rotate_yaw


def masked_mse(prediction, target, mask, reduction="valid"):
    error = (prediction.float() - target.float()).square()
    denominator = mask.sum((-3, -2, -1)) * error.shape[1]
    if (denominator <= 0).any():
        raise ValueError("No fully valid latent cells remain after downsampling mask")
    if reduction == "full":
        return (error * mask).flatten(1).mean(1)
    return (error * mask).sum((-3, -2, -1)) / denominator


def panorama_loss(prediction, target, mask, weighting, epoch, args, *, noise, clean):
    prediction, target = prediction[:, :, 0].float(), target[:, :, 0].float()
    if mask.shape[-2:] != prediction.shape[-2:]:
        mask = F.interpolate(mask.float(), size=prediction.shape[-2:], mode="nearest-exact")
    weights = weighting.reshape(len(prediction), -1)[:, 0].float()
    flow = masked_mse(prediction, target, mask.float(), args.mask_reduction)
    total = flow * weights
    # Retain the separate indexed geometry branch so autograd accumulates
    # the geometry and flow gradients in the same order as the trained model.
    panorama = torch.ones(len(prediction), device=prediction.device, dtype=torch.bool)
    noise, clean = noise[panorama, :, 0].float(), clean[panorama, :, 0].float()
    cube = cube_map_from_equirectangular
    rotate = equirectangular_rotate_yaw
    cube_target = cube(noise) - cube(clean)
    cube_error = (cube(prediction[panorama]) - cube_target).square().flatten(1).mean(1)
    # Draw yaw during warmup as well, preserving the training RNG sequence.
    angle = random.choice((60, 180, 300))
    yaw_target = rotate(noise, angle) - rotate(clean, angle)
    yaw_error = (rotate(prediction[panorama], angle) - yaw_target).square().flatten(1).mean(1)
    geometric = torch.zeros_like(flow[panorama]) + args.lambda_cube * cube_error
    geometric = geometric + args.lambda_yaw * yaw_error
    if epoch >= args.geometry_start_epoch:
        total = total.clone()
        total[panorama] = total[panorama] + weights[panorama] * geometric
    return total.mean(), {
        "flow": flow.mean().detach(),
        "flow_panorama": flow[panorama].mean().detach(),
        "cube": cube_error.mean().detach(),
        "yaw_resampled": yaw_error.mean().detach(),
    }
