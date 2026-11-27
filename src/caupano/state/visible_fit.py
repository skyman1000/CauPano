"""Complete useful room roles with flexible proportions and clear circulation."""

from collections import Counter

import numpy as np

import caupano.state.boxes as boxes_ops
import caupano.state.core_program as core_program
import caupano.state.placement as placement_ops
import caupano.state.program_relations as program_relations

MOTIFS = core_program.ROLES


FURNITURE_AT_EDGE = {
    "cabinet",
    "counter",
    "chest_of_drawers",
    "shelving",
    "lighting",
    "towel",
    "picture",
    "mirror",
    "board_panel",
    "plant",
}


ARCH_ONLY = ("corridor", "passage", "threshold", "stairwell", "hallway")


ROOMS = {
    "bedroom": (
        ("bedroom", "sleeping"),
        {"sleeping"},
        ("bed", "headboard", "pillow", "nightstand"),
        ("storage", "task_light", "seating"),
    ),
    "kitchen": (
        ("kitchen", "preparation", "cooking"),
        {"cooking"},
        ("counter", "stove", "oven", "cabinet", "kitchen"),
        ("preparation", "storage", "serving"),
    ),
    "bath": (
        ("bathroom", "bathing", "washroom"),
        {"washing", "drying"},
        ("towel", "shower", "bathtub", "sink", "vanity"),
        ("drying", "storage", "grooming"),
    ),
    "living": (
        ("living", "lounge", "conversation", "sitting", "seating"),
        {"seating"},
        ("chair", "sofa", "couch", "bench", "seating", "settee"),
        ("conversation", "storage", "task_light", "display"),
    ),
    "dining": (
        ("dining", "banquet"),
        {"dining"},
        ("dining", "table", "chair", "sideboard"),
        ("serving", "seating", "task_light"),
    ),
    "study": (
        ("reading", "study", "office", "working", "workplace"),
        {"books", "work_surface"},
        ("book", "books", "bookshelf", "desk", "bookcase", "computer", "chair"),
        ("reading", "storage", "task_light"),
    ),
    "gym": (
        ("gym", "exercise"),
        {"exercise"},
        ("exercise machine", "gym equipment", "weights", "treadmill", "rower"),
        ("storage", "exercise"),
    ),
    "exhibit": (
        ("display", "gallery", "chapel", "exhibit"),
        {"display"},
        ("artwork", "picture", "frame", "altar", "pew", "sculpture"),
        ("display", "seating"),
    ),
    "entry": (
        ("entryway", "foyer", "entry"),
        {"storage", "seating"},
        ("wardrobe", "dresser", "console", "bench", "coat rack"),
        ("storage", "seating", "entry"),
    ),
    "sauna": (("sauna",), set(), ("bench", "slats", "heater", "wood panel"), ("seating", "drying")),
}


WALL_ROLES = {"task_light", "display", "entry", "drying", "storage", "serving", "preparation"}


EXISTING = {
    "storage": {"cabinet", "shelving", "chest_of_drawers"},
    "task_light": {"lighting"},
    "seating": {"chair", "seating", "sofa", "stool"},
    "grooming": {"sink"},
    "exercise": {"gym_equipment"},
    "display": {"picture", "board_panel"},
    "drying": {"towel"},
    "preparation": {"counter"},
}


def heading(layout, sector):
    return sum(layout.bounds[sector]) / 2


def corridor_crossing(box, axis, width, end):
    tangent = np.array([axis[2], 0.0, -axis[0]])
    forward, across = np.dot(box.center, axis), np.dot(box.center, tangent)
    along_extent = boxes_ops.support_extent(box, axis)
    across_extent = boxes_ops.support_extent(box, tangent)
    return (
        forward + along_extent > 0.52
        and forward - along_extent < end
        and abs(across) - across_extent < width / 2
    )


def role_proposals(engine, f, visual):
    scene_use = f["scene_use"]
    if f["cue_quality"] == "architectural_only" or program_relations.has(scene_use, ARCH_ONLY):
        return [], []
    observed_names = list(engine.observed_counts)
    selected, profiles = {}, []
    for family, (room_names, cue_kinds, words, roles) in ROOMS.items():
        local_cues = [
            row
            for row in visual["cues"]
            if row["kind"] in cue_kinds or program_relations.has(row["description"], words)
        ]
        inferred_use = program_relations.has(scene_use, room_names)
        generic_use = program_relations.normalized(scene_use) in {
            "unknown",
            "furnished",
            "indoor",
            "room",
            "multi use",
        }
        distinctive = {"cooking", "sleeping", "washing", "exercise", "dining", "books"}
        from_visual_type = generic_use and any(
            row["kind"] in (cue_kinds & distinctive) and program_relations.has(row["description"], words)
            for row in local_cues
        )
        if not inferred_use and not from_visual_type:
            continue
        phrases = [phrase for phrase in f["visual_basis"] if program_relations.has(phrase, words)]
        obs_used = [phrase for phrase in observed_names if program_relations.has(phrase, words)]
        if not (local_cues or phrases or obs_used):
            continue
        entry = dict(
            family=family,
            use_source="functional_reasoning" if inferred_use else "localized_visual_cue",
            visual_ids=[row["id"] for row in local_cues],
            visual_phrases=phrases,
            observed_categories=obs_used,
        )
        profiles.append(entry)
        for role in roles:
            selected.setdefault(role, entry)
    return list(selected.items()), profiles


def current_count(engine):
    return Counter(box.category for row in engine.placed for box in row.boxes)


def candidate_regions(engine, f, role):
    occupancies = Counter(
        placement_ops.region(box, engine.bounds) for row in engine.placed for box in row.boxes
    )
    ranks = []
    for zone, intent in engine.intents.items():
        if intent == "clear" or (intent == "passage" and role not in WALL_ROLES):
            continue
        declared = next((item for item in f["direction_activities"][zone] if item["role"] == role), None)
        stated = program_relations.has(f["directions"][zone]["use"], program_relations.ZONE_USES[role])
        score = (bool(stated or declared), intent != "passage", -occupancies[zone], intent == "furnished")
        ranks.append((score, zone))
    return [zone for _, zone in sorted(ranks, key=lambda row: row[0], reverse=True)]
