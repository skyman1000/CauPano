"""Deterministic camera-centered regional placement and explicit geometry evidence."""

import math
from dataclasses import dataclass

import numpy as np

import caupano.observation.taxonomy as taxonomy
import caupano.state.spatial_rules as spatial_rules
import caupano.state.visible_geometry as visible_geometry

SIZES = {
    "chair": (0.58, 0.88, 0.58),
    "door": (0.88, 2.06, 0.14),
    "table": (1.05, 0.74, 0.75),
    "picture": (0.64, 0.48, 0.08),
    "cabinet": (1.0, 1.14, 0.44),
    "cushion": (0.43, 0.17, 0.43),
    "window": (1.22, 1.10, 0.13),
    "sofa": (1.85, 0.86, 0.87),
    "bed": (1.47, 0.69, 1.98),
    "curtain": (1.10, 1.97, 0.13),
    "chest_of_drawers": (0.88, 0.91, 0.44),
    "plant": (0.37, 0.69, 0.37),
    "sink": (0.60, 0.89, 0.49),
    "stairs": (1.05, 1.46, 1.65),
    "toilet": (0.44, 0.76, 0.66),
    "stool": (0.43, 0.58, 0.43),
    "towel": (0.35, 0.56, 0.07),
    "mirror": (0.56, 0.77, 0.08),
    "tv_monitor": (0.92, 0.56, 0.15),
    "shower": (0.94, 1.91, 0.93),
    "column": (0.37, 2.65, 0.37),
    "bathtub": (1.52, 0.58, 0.71),
    "counter": (1.31, 0.91, 0.59),
    "fireplace": (1.13, 1.05, 0.37),
    "lighting": (0.36, 1.49, 0.36),
    "beam": (1.26, 0.30, 0.29),
    "railing": (1.18, 1.0, 0.13),
    "shelving": (0.89, 1.51, 0.37),
    "blinds": (1.10, 1.15, 0.13),
    "gym_equipment": (0.81, 1.32, 1.09),
    "seating": (0.98, 0.85, 0.69),
    "board_panel": (1.10, 0.74, 0.12),
    "appliances": (0.60, 0.86, 0.65),
    "clothes": (0.37, 0.26, 0.27),
}


FLOOR_REFERENCES = {
    "chair",
    "sofa",
    "bed",
    "cabinet",
    "table",
    "counter",
    "stool",
    "seating",
    "chest_of_drawers",
}


WALL_TYPES = {"picture", "mirror", "window", "curtain", "blinds", "board_panel", "towel"}


SUPPORT_SURFACES = {"table", "counter", "cabinet", "chest_of_drawers", "shelving", "bed", "sofa", "seating"}


SMALL_ITEMS = {"plant", "lighting", "cushion", "clothes", "towel", "tv_monitor", "appliances"}


RANGE_ORDER = {"inner": 0.36, "middle": 0.63, "outer": 0.81}


SCENE_RANGE_M = {"compact": 3.45, "standard": 4.85, "spacious": 6.40}


RADIAL_FRACTIONS = (0.28, 0.37, 0.48, 0.61, 0.73, 0.85, 0.96)


@dataclass
class Box:
    category: str
    center: np.ndarray
    size: np.ndarray
    key: str = ""

    @property
    def half(self):
        return self.size / 2


def bearing(degrees):
    angle = math.radians(degrees)
    return np.array([math.sin(angle), 0.0, math.cos(angle)])


def angle_of(center):
    return math.degrees(math.atan2(center[0], center[2])) % 360


def calibrated_context(observed, scale):
    names = taxonomy.vocabulary()["categories"]
    boxes = [
        Box(
            names.get(str(row["category_id"]["value"]), "unknown"),
            np.array(row["center_local_m"]["value"], dtype=float),
            np.array(row["size_aabb_local_m"]["value"], dtype=float),
            row["track_id"],
        )
        for row in observed["objects"]
    ]
    candidates = [
        (box.key, float(box.center[1] - box.half[1]))
        for box in boxes
        if box.category in FLOOR_REFERENCES
        and np.linalg.norm(box.center[[0, 2]]) <= 5.5
        and 0.55 * SIZES[box.category][1] <= box.size[1] <= 1.7 * SIZES[box.category][1]
    ]
    candidates = [(key, value) for key, value in candidates if -2.15 <= value <= -0.55]
    median = float(np.median([value for _, value in candidates])) if candidates else -1.42
    consistent = [(key, value) for key, value in candidates if abs(value - median) <= 0.28]
    supported = len(consistent) >= 2
    floor = float(np.median([value for _, value in consistent])) if supported else -1.42
    radial_observed = [
        np.linalg.norm(box.center[[0, 2]]) for box in boxes if box.category in FLOOR_REFERENCES
    ]
    room_range = SCENE_RANGE_M[scale]
    if len(radial_observed) >= 2:
        # Influence only the hypothesis scale, never imply an unobserved wall.
        room_range += float(np.clip((np.median(radial_observed) - 2.8) * 0.28, -0.38, 0.8))
    return boxes, dict(
        camera_y_floor_proxy_m=floor,
        source="local_bottom_consensus" if supported else "camera_height_prior",
        anchor_ids=[key for key, _ in consistent] if supported else [],
        candidates=candidates,
        placement_search_radius_m=room_range,
        room_boundary_verified=False,
        gravity_verified=False,
    )


def shape(category, relation=None, motif=None):
    size = SIZES[category]
    if relation == "on_top":
        size = {
            "plant": (0.26, 0.40, 0.26),
            "lighting": (0.26, 0.48, 0.26),
            "appliances": (0.44, 0.34, 0.37),
            "tv_monitor": (0.72, 0.50, 0.13),
        }.get(category, size)
    elif category == "table" and relation == "beside":
        size = (0.57, 0.54, 0.53)
    elif category == "table" and motif == "dining":
        size = (1.24, 0.75, 0.88)
    elif category == "lighting" and relation == "above":
        size = (0.37, 0.27, 0.37)
    return np.array(size, dtype=float)


def center_height(category, size, floor):
    if category in WALL_TYPES:
        return floor + max(1.51, size[1] / 2 + 0.19)
    if category == "beam":
        return floor + 2.38
    if category == "tv_monitor":
        return floor + 1.17
    return floor + size[1] / 2


def box_conflict(box, placed):
    """Return the first substantial box penetration, a conservative coarse proxy."""
    low, hi = box.center - box.half, box.center + box.half
    for peer in placed:
        ext = np.minimum(hi, peer.center + peer.half) - np.maximum(low, peer.center - peer.half)
        if np.min(ext) <= 0.012:
            continue
        fraction = np.prod(ext) / min(np.prod(box.size), np.prod(peer.size))
        if fraction > 0.13 or (
            peer.category == box.category and np.max(np.abs(peer.center - box.center)) < 0.10
        ):
            return peer.key
    return None


def horizontal_ok(box, tangent, radius, bounds, active):
    radial = np.linalg.norm(box.center[[0, 2]])
    if radial > radius or np.all(np.abs(box.center) <= box.half):
        return False
    if visible_geometry.signed_box_frustum_margin(box.center, box.half, tangent) <= 0.012:
        return False
    angle = angle_of(box.center)
    return any(bounds[key][0] <= angle <= bounds[key][1] for key in active)


def support_extent(box, vector):
    return float(np.dot(box.half, np.abs(vector)))


def companion_positions(part, anchor, theta, floor, order):
    category, rel = part["category"], part["relation"]
    size = shape(category, rel)
    if rel == "on_top":
        if (
            anchor.category not in SUPPORT_SURFACES
            or category not in SMALL_ITEMS
            or np.any(size[[0, 2]] > anchor.size[[0, 2]])
        ):
            return
        usable = (anchor.size - size) / 2
        for dx, dz in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, 1), (1, -1)):
            center = anchor.center + np.array(
                [dx * usable[0], (anchor.size[1] + size[1]) / 2, dz * usable[2]]
            )
            yield Box(category, center, size)
        return
    if rel == "above":
        if category not in WALL_TYPES | {"lighting", "tv_monitor", "beam"}:
            return
        center = anchor.center.copy()
        center[1] = max(
            center_height(category, size, floor), anchor.center[1] + anchor.half[1] + size[1] / 2 + 0.09
        )
        if center[1] + size[1] / 2 <= floor + 2.95:
            yield Box(category, center, size)
        return
    if rel == "around":
        offsets = (90, -90, 0, 180, 45, -45, 135, -135)
    elif rel == "beside":
        offsets = (90, -90, 65, -65, 115, -115)
    else:
        offsets = (180, 155, -155, 130, -130)
    if order % 2 and rel in ("around", "beside"):
        offsets = tuple(-value for value in offsets)
    for offset in offsets:
        unit = bearing(theta + offset)
        provisional = Box(category, anchor.center, size)
        gap = 0.70 if rel == "across" else 0.28 if rel == "around" else 0.15
        distance = support_extent(anchor, unit) + support_extent(provisional, unit) + gap
        center = anchor.center + distance * unit
        center[1] = center_height(category, size, floor)
        yield Box(category, center, size)


def local_omissions(plan, observed, fixed, calibration, hfov, image_size):
    result, refused = [], []
    tx = math.tan(math.radians(hfov) / 2)
    ty = tx * image_size[1] / image_size[0]
    references = [o["bbox2d_visible_xyxy_norm"]["value"] for o in observed["objects"]]
    for row in plan["visible"]:
        x0, y0, x1, y1 = row["bbox_xyxy_norm"]
        name = row["category"]
        size = shape(name)
        z = size[1] / (2 * ty * (y1 - y0))
        center = np.array([(x0 + x1 - 1) * tx * z, (1 - y0 - y1) * ty * z, z])
        candidate = Box(name, center, size, f"rgb_omission_{row['index']}")
        check = spatial_rules.view_check(center, size, hfov, image_size)
        overlap = visible_geometry.intersection_fraction(
            row["bbox_xyxy_norm"], check["projected_bbox_xyxy_norm"]
        )
        already_observed = any(
            (visible_geometry.intersection_fraction(row["bbox_xyxy_norm"], box) or 0) >= 0.65
            and (visible_geometry.intersection_fraction(box, row["bbox_xyxy_norm"]) or 0) >= 0.50
            for box in references
            if box is not None
        )
        plausible_ground = (
            name not in FLOOR_REFERENCES
            or abs(center[1] - size[1] / 2 - calibration["camera_y_floor_proxy_m"]) <= 0.48
        )
        if (
            already_observed
            or not 0.65 <= z <= 8.5
            or overlap is None
            or overlap < 0.42
            or not plausible_ground
            or check["camera_inside_box_proxy"]
            or box_conflict(candidate, fixed)
        ):
            refused.append(
                dict(visible=row["index"], category=name, reason="rgb_box_inconsistent_or_already_registered")
            )
            continue
        result.append((candidate, row))
        fixed.append(candidate)
        references.append(row["bbox_xyxy_norm"])
    return result, refused
