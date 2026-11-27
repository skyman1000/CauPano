"""Object attributes only: no hosts, dependency edges, floors or architecture."""

import itertools
import math

import caupano.state.spatial_rules as spatial_rules


def review(observed, new, hfov, image_size):
    checks = [
        dict(
            id=o["track_id"],
            **spatial_rules.view_check(
                o["center_local_m"]["value"], o["size_aabb_local_m"]["value"], hfov, image_size
            ),
        )
        for o in new
    ]
    hard = [c["id"] for c in checks if c["intersects_input_box_proxy"] or c["camera_inside_box_proxy"]]
    all_objects = observed["objects"] + new
    new_ids = {o["track_id"] for o in new}
    overlaps = []
    for a, b in itertools.combinations(all_objects, 2):
        if a["track_id"] not in new_ids and b["track_id"] not in new_ids:
            continue
        ca, cb = a["center_local_m"]["value"], b["center_local_m"]["value"]
        sa, sb = a["size_aabb_local_m"]["value"], b["size_aabb_local_m"]["value"]
        if ca is None or cb is None or sa is None or sb is None:
            continue
        ext = [
            min(ca[k] + sa[k] / 2, cb[k] + sb[k] / 2) - max(ca[k] - sa[k] / 2, cb[k] - sb[k] / 2)
            for k in range(3)
        ]
        if min(ext) > 1e-8:
            overlaps.append(dict(a=a["track_id"], b=b["track_id"], volume_m3=math.prod(ext)))
    return dict(
        object_geometry_passed=not hard,
        blocking_visibility_ids=hard,
        objects=checks,
        overlap_candidates=overlaps,
        overlaps_are_advisory=True,
        reason="Box overlap alone cannot distinguish valid containment from real collision without shape/support data",
        dependencies_predicted=False,
        architecture_predicted=False,
        physical_validity_verified=False,
        semantics_verified=False,
    )
