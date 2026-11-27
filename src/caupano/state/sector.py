"""Read-only audit of saved numerical layouts. No model, GT, repair or download."""

import math
from itertools import product

import numpy as np


def project_aabb(center, size, hfov, image_size):
    """Convex-box containment in the pinhole frustum, independent of exporter checks.

    An entire box inside the frustum contradicts 'outside_fov'. It does NOT prove
    visibility: the object may still be occluded. A partially intersecting box is
    deliberately not classified as entirely outside by this test.
    """
    if not 0 < hfov < 180 or min(image_size) <= 0:
        raise ValueError("Invalid pinhole camera")
    corners = np.asarray(center) + np.array(list(product((-1.0, 1.0), repeat=3))) * np.asarray(size) / 2
    tx = math.tan(math.radians(hfov) / 2)
    ty = tx * image_size[1] / image_size[0]
    x, y, z = corners.T
    contained = bool(np.all((z > 0) & (abs(x) <= tx * z) & (abs(y) <= ty * z)))
    bbox = None
    if np.all(z > 0):
        uv = np.column_stack((0.5 + x / (2 * tx * z), 0.5 - y / (2 * ty * z)))
        bbox = [*uv.min(0).tolist(), *uv.max(0).tolist()]
    return dict(
        entire_aabb_inside_input_frustum=contained,
        projected_bbox_xyxy_norm=bbox,
        azimuth_deg=math.degrees(math.atan2(center[0], center[2])),
    )
