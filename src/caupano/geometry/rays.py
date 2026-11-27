"""Versioned lean data interface. Deliberately NOT accepted by legacy encoders."""

import numpy as np


def erp_rays(height, width):
    lon = (np.arange(width) + 0.5) / width * 2 * np.pi - np.pi
    lat = np.pi / 2 - (np.arange(height) + 0.5) / height * np.pi
    lon, lat = np.meshgrid(lon, lat)
    return np.stack([np.sin(lon) * np.cos(lat), np.sin(lat), np.cos(lon) * np.cos(lat)], axis=-1)


def local_rays(size=512):
    u = (np.arange(size) + 0.5) / size * 2 - 1
    x, y = np.meshgrid(u, -u)
    rays = np.stack([x, y, np.ones_like(x)], axis=-1)
    return rays / np.linalg.norm(rays, axis=-1, keepdims=True)


def sample_erp(array, directions, *, nearest=False):
    """Pixel-centre sampling: periodic longitude, clamped latitude; IDs never interpolated."""
    h, w = array.shape[:2]
    lon = np.arctan2(directions[..., 0], directions[..., 2])
    lat = np.arctan2(directions[..., 1], np.hypot(directions[..., 0], directions[..., 2]))
    x = (lon / (2 * np.pi) + 0.5) * w - 0.5
    y = np.clip((0.5 - lat / np.pi) * h - 0.5, 0, h - 1)
    if nearest:
        return array[np.floor(y + 0.5).astype(int), np.floor(x + 0.5).astype(int) % w]
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    dx = x - x0
    dy = y - y0
    if array.ndim == 3:
        dx = dx[..., None]
        dy = dy[..., None]
    top = array[y0, x0 % w] * (1 - dx) + array[y0, (x0 + 1) % w] * dx
    bottom = (
        array[np.minimum(y0 + 1, h - 1), x0 % w] * (1 - dx)
        + array[np.minimum(y0 + 1, h - 1), (x0 + 1) % w] * dx
    )
    value = top * (1 - dy) + bottom * dy
    return np.clip(np.rint(value), 0, 255).astype(np.uint8) if array.dtype == np.uint8 else value
