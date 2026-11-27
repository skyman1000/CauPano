"""Compile missing activity options, then solve the selected additions together."""

import math

import numpy as np

import caupano.state.activity_program as activity_program
import caupano.state.boxes as boxes_ops

EDGE = activity_program.BOUNDARY | {"towel"}


ACCESS = {"cabinet", "chest_of_drawers", "shelving", "sink", "counter", "toilet", "gym_equipment"}


def access_box(box, direction, floor):
    """Reserve a standing area on the inward side of a proposed usable object."""
    if box.category not in ACCESS:
        return None
    axis = int(np.argmax(np.abs(direction[[0, 2]]))) * 2
    lateral = 2 - axis
    size = np.array([0.75, 1.65, 0.75])
    size[lateral] = min(0.9, max(0.60, box.size[lateral]))
    center = box.center.copy()
    center[axis] -= math.copysign(box.half[axis] + size[axis] / 2, direction[axis])
    center[1] = floor + size[1] / 2
    return boxes_ops.Box("__access__", center, size, f"{box.key}_access")


def footprint_near(box, peer):
    overlap = np.minimum(box.center + box.half, peer.center + peer.half) - np.maximum(
        box.center - box.half, peer.center - peer.half
    )
    return bool(np.all(overlap > 0.025))


def available(boxes, space, occupied, reservations):
    if any(
        boxes_ops.box_conflict(box, occupied) is not None
        or any(footprint_near(box, lane) for lane in reservations)
        for box in boxes
    ):
        return False
    return space is None or not any(footprint_near(space, box) for box in occupied)
