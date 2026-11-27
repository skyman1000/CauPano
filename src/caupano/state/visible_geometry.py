"""Realize and inspect one layout using only registered camera and AABB evidence."""

import numpy as np

NEAR_PLANE_M = 1e-6


def signed_box_frustum_margin(center, half, tangent):
    low, hi = center - half, center + half
    tx, ty = tangent
    # At the greatest forward depth all four side inequalities are weakest.
    return max(
        low[0] - tx * hi[2],
        -hi[0] - tx * hi[2],
        low[1] - ty * hi[2],
        -hi[1] - ty * hi[2],
        NEAR_PLANE_M - hi[2],
    )


def intersection_fraction(a, b):
    """Intersection over the area of a, with both projections clipped to RGB."""
    if a is None or b is None:
        return None
    a, b = np.clip(a, 0.0, 1.0), np.clip(b, 0.0, 1.0)
    area = float(np.prod(np.maximum(a[2:] - a[:2], 0.0)))
    if not area:
        return None
    intersection = (np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).clip(min=0.0)
    return float(np.prod(intersection)) / area
