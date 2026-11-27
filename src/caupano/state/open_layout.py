"""Ground open-ended activity proposals in local evidence and place them across the panorama."""

import math

import caupano.state.activity_program as activity_program
import caupano.state.categories as state_categories
import caupano.state.core_layout as core_layout
import caupano.state.json_schema as json_schema
import caupano.state.program_relations as program_relations
import caupano.state.regional_profiles as regional_profiles

REGIONS = activity_program.SECTORS


SURFACE_ONLY = {"cushion", "clothes", "tv_monitor"}


ARCHITECTURAL = {"door", "window", "stairs", "railing", "beam", "column"}


STRUCTURAL = ARCHITECTURAL | {"curtain", "blinds"}


CATEGORY = dict(enum=list(activity_program.CATEGORIES))


PREFERENCE = json_schema.obj(
    dict(
        region=dict(enum=list(REGIONS)),
        range=dict(enum=list(state_categories.RANGES)),
        bearing=dict(enum=list(activity_program.PREFERENCES)),
    )
)


def evidence_bank(engine):
    cues = {row["id"]: row for row in engine.current_visual["cues"]}
    remote = set(engine.topo["remote_object_ids"])
    observed = {box.key: box.category for box in engine.fixed[: engine.prior_fixed] if box.key not in remote}
    return cues, observed


def admits_structure(category, visual, observed):
    aliases = {
        "door": ("door", "doorway", "entrance", "archway"),
        "stairs": ("stairs", "staircase"),
        "column": ("column", "pillar"),
        "railing": ("railing", "balustrade"),
    }
    return category in observed or any(
        program_relations.has(cue["description"], aliases.get(category, (category,))) for cue in visual
    )


def route_evidence(engine):
    cues, _ = evidence_bank(engine)
    anchors = {
        box.key: box for box in engine.fixed[: engine.prior_fixed] if box.category in {"door", "stairs"}
    }
    result = []
    for opening in engine.topo["front_apertures"]:
        cue = cues[opening["id"]]
        text = cue["description"]
        if cue["kind"] not in {"opening", "stairs", "walkway"}:
            continue
        if program_relations.has(text, ("window frame", "glass partition", "skylight", "glazing")):
            continue
        if cue["kind"] != "stairs" and not program_relations.has(
            text,
            (
                "door",
                "doors",
                "doorway",
                "entrance",
                "exit",
                "archway",
                "stairs",
                "staircase",
                "walkway",
                "passage",
            ),
        ):
            continue
        lo, hi = opening["front_bearings_deg"]
        distances = [
            math.hypot(*anchors[key].center[[0, 2]]) for key in cue["overlaps_observed_2d"] if key in anchors
        ]
        result.append(
            dict(
                id=cue["id"],
                bearings_deg=[lo, hi],
                bearing_deg=(lo + hi) / 2,
                reach_m=float(min(engine.radius, min(distances) + 0.50)) if distances else None,
            )
        )
    return result


def azimuth_gap(a, b):
    return abs((a - b + 180) % 360 - 180)


def fallback_requests(engine, profiles):
    return [
        (name, evidence, regional_profiles.candidates_for_role(engine, name, evidence))
        for name, evidence in regional_profiles.uncovered_roles(engine, profiles).items()
    ]


def compatible(name, pose, picks):
    for other, chosen in picks:
        if name in regional_profiles.ROLES and other in regional_profiles.ROLES:
            if not regional_profiles.compatible(name, pose, [(other, chosen)]):
                return False
            continue
        if not regional_profiles.opposite_clearance(
            pose, chosen.placement.boxes
        ) or not regional_profiles.opposite_clearance(chosen, pose.placement.boxes):
            return False
        anchor, peer = pose.placement.boxes[0], chosen.placement.boxes[0]
        if anchor.category == peer.category and (
            anchor.category in core_layout.FIXTURES or regional_profiles.footprint_gap(anchor, peer) < 0.95
        ):
            return False
    return True


def open_value(engine, pose, evidence, occupancy, inventory):
    region = pose.placement.sector
    boxes = pose.placement.boxes
    used = occupancy[region]
    area = math.radians(engine.bounds[region][1] - engine.bounds[region][0]) * engine.radius**2 / 2
    share = sum(box.size[0] * box.size[2] for box in boxes) / area
    repeat = min(0.42, 0.115 * inventory[boxes[0].category])
    grounded = 0.10 if evidence["cue_ids"] and evidence["observed_ids"] else 0.04
    return 0.41 + grounded + 0.31 / (1 + used) - (pose.cost + repeat + 0.06 * used + 0.48 * share)
