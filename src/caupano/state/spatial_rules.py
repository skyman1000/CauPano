"""Geometric predicates for camera-local AABBs and visible projection."""

import math

import numpy as np

import caupano.state.sector as sector


def view_check(center, size, hfov, image_size):
    """Exact AABB/centred-pinhole-cone intersection (up to floating precision).

    At the box's largest z the cone's x/y intervals are widest. Both intervals
    intersect the box iff one common point exists; no LP dependency is needed.
    Intersection describes the solid BOX proxy, not visibility of a real object.
    """
    if not 0 < hfov < 180 or min(image_size) <= 0:
        raise ValueError("Invalid pinhole camera")
    c, s = np.array(center, dtype=float), np.array(size, dtype=float)
    lo, hi = c - s / 2, c + s / 2
    tx = math.tan(math.radians(hfov) / 2)
    ty = tx * image_size[1] / image_size[0]
    x, y = np.clip([0.0, 0.0], lo[:2], hi[:2])
    z = max(1e-6, float(lo[2]), abs(x) / tx, abs(y) / ty)
    intersects = bool(z <= hi[2] + 1e-9)
    return dict(
        intersects_input_box_proxy=intersects,
        frustum_witness_m=[float(x), float(y), float(z)] if intersects else None,
        camera_inside_box_proxy=bool(np.all(lo <= 0) and np.all(hi >= 0)),
        **sector.project_aabb(center, size, hfov, image_size),
    )
