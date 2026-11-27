"""Place group footprints and enrich only executable support sites."""

from dataclasses import dataclass

import numpy as np

import caupano.state.activity_program as activity_program
import caupano.state.boxes as boxes_ops

ANGULAR_PREFERENCE = {"lower_azimuth": 0.27, "middle": 0.5, "higher_azimuth": 0.73}


ANGULAR_CANDIDATES = (0.10, 0.22, 0.34, 0.43, 0.50, 0.57, 0.66, 0.78, 0.90)


DEFAULT_BEARING = {"right": 0.39, "rear": 0.57, "left": 0.45}


TOPS = {"table", "cabinet", "shelving", "chest_of_drawers", "counter", "bed", "sofa", "seating", "chair"}


SEATS = {"chair", "sofa", "seating"}


@dataclass
class Site:
    group_key: str
    host: boxes_ops.Box
    options: tuple


@dataclass
class Placement:
    sector: str
    group: dict
    boxes: list
    indices: list


def region(box, bounds):
    angle = boxes_ops.angle_of(box.center)
    return next((name for name, (lo, hi) in bounds.items() if lo <= angle <= hi), None)


def feasible(box, fixed, bounds, intents, tangent, radius):
    if not boxes_ops.horizontal_ok(box, tangent, radius, bounds, bounds):
        return False
    zone = region(box, bounds)
    if zone is None or intents[zone] == "clear":
        return False
    if intents[zone] == "passage":
        # A passage can still have a door or wall object at the inferred edge.
        nearest = np.maximum(np.abs(box.center[[0, 2]]) - box.half[[0, 2]], 0.0)
        if box.category not in activity_program.BOUNDARY or np.linalg.norm(nearest) < 0.68 * radius:
            return False
    return boxes_ops.box_conflict(box, fixed) is None


def shape_at_edge(size, theta):
    result = size.copy()
    # Long horizontal edge follows the closest camera axis tangent. This is
    # an axis-aligned proxy for an inferred backing, not an exported yaw.
    if abs(boxes_ops.bearing(theta)[0]) > abs(boxes_ops.bearing(theta)[2]):
        result[[0, 2]] = result[[2, 0]]
    return result


def candidates_for_part(part, anchor, theta, floor, index):
    label = part["category"]
    if part["relation"] == "on_top":
        yield from top_positions(anchor, label)
        return
    if part["relation"] == "above" and label == "lighting":
        size = boxes_ops.shape(label, "above")
        center = anchor.center.copy()
        center[1] = floor + 2.48 - size[1] / 2
        if center[1] - size[1] / 2 > anchor.center[1] + anchor.half[1] + 0.20:
            yield boxes_ops.Box(label, center, size)
        return
    for box in boxes_ops.companion_positions(part, anchor, theta, floor, index):
        if part["relation"] == "above" and label in activity_program.BOUNDARY:
            unit = boxes_ops.bearing(theta)
            box.size = shape_at_edge(box.size, theta)
            box.center += unit * max(
                0.0, boxes_ops.support_extent(anchor, unit) - boxes_ops.support_extent(box, unit)
            )
        yield box


def support_options(host, placement):
    motif = placement.group["motif"]
    if host.category not in TOPS or host.category in SEATS:
        return ()
    if host.category == "bed":
        return (
            ("cushion",)
            if motif == "sleeping" and not any(b.category == "cushion" for b in placement.boxes)
            else ()
        )
    choices = {
        "washing": ("towel",),
        "reading": ("lighting", "plant"),
        "work": ("lighting",),
        "sleeping": ("lighting",),
        "conversation": ("lighting", "plant"),
        "dining": ("plant",),
        "display": ("plant", "lighting"),
        "storage": ("plant",),
        "entry": ("plant", "lighting"),
        "preparation": ("appliances",),
        "media": ("plant",),
    }.get(motif, ())
    present = {box.category for box in placement.boxes}
    return tuple(name for name in choices if name not in present and fits_top(host, name))


def top_size(category):
    if category == "towel":
        return np.array([0.28, 0.09, 0.24])
    return boxes_ops.shape(category, "on_top")


def fits_top(host, category):
    size = top_size(category)
    return bool(np.all(size[[0, 2]] <= host.size[[0, 2]] - 0.025))


def top_positions(host, category):
    if (
        host.category not in boxes_ops.SUPPORT_SURFACES - SEATS
        or category not in boxes_ops.SMALL_ITEMS
        or not fits_top(host, category)
    ):
        return
    size = top_size(category)
    usable = (host.size - size) / 2
    for u, v in ((0, 0), (-0.84, 0), (0.84, 0), (0, -0.84), (0, 0.84), (-0.84, -0.84), (0.84, 0.84)):
        yield boxes_ops.Box(
            category,
            host.center + np.array([usable[0] * u, (host.size[1] + size[1]) / 2, usable[2] * v]),
            size,
        )
