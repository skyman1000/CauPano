"""Scene affordances, explicit vocabulary normalization, and conditioned detailing."""

from copy import deepcopy

import caupano.observation.categories as observation_categories
import caupano.state.categories as state_categories
import caupano.state.json_schema as json_schema
import caupano.state.world_contract as world_contract

KIND = "functional_hierarchical_panorama_v6_6"


SECTORS = state_categories.SECTORS


sector_bounds = state_categories.sector_bounds


CATEGORIES = tuple(world_contract.LABEL_TO_ID)


ALIASES = {"writing desk": "desk", "framed picture": "picture"}


MOTIFS = dict(state_categories.MOTIFS)
MOTIFS.update(
    entry=(("cabinet", "shelving", "stool", "chair", "table", "chest_of_drawers", "door"), ()),
    display=(("cabinet", "shelving", "table", "picture", "plant", "fireplace", "board_panel"), ()),
    reading=(("chair", "sofa", "seating"), (("table", "beside"), ("lighting", "beside"))),
    exercise=(("gym_equipment",), ()),
    access=(("door", "window", "railing", "stairs"), ()),
)


MOTIF_ALIASES = {
    "seating": "conversation",
    "passage": "access",
    "structural_support": "single",
    "passage_or_display": "single",
}


BOUNDARY = {"door", "window", "picture", "mirror", "blinds", "curtain", "board_panel"}


PREFERENCES = ("lower_azimuth", "middle", "higher_azimuth")


F_ZONE = json_schema.obj(
    dict(
        use=json_schema.S,
        intent=dict(enum=["furnished", "passage", "clear", "uncertain"]),
        reason=json_schema.S,
    )
)


F_SCHEMA = json_schema.obj(
    dict(
        scene_use=json_schema.S,
        visual_basis=json_schema.arr(json_schema.S),
        assumptions=json_schema.arr(json_schema.S),
        scale=state_categories.F_SCHEMA["properties"]["scale"],
        directions=json_schema.obj({name: F_ZONE for name in SECTORS}),
    )
)


GROUP = json_schema.obj(
    dict(
        motif=json_schema.S,
        anchor=json_schema.S,
        range=dict(enum=list(state_categories.RANGES)),
        companions=json_schema.arr({}),
        reason=json_schema.S,
        bearing=dict(enum=list(PREFERENCES)),
    ),
    required=["motif", "anchor", "range", "companions", "reason"],
)


DIRECTIONS = json_schema.obj({name: json_schema.arr(GROUP) for name in SECTORS})


C_SCHEMA = json_schema.obj(
    dict(directions=DIRECTIONS, visible_omissions=json_schema.arr(state_categories.VISIBLE)),
    required=["directions"],
)


F_PROMPT = """Infer one surrounding indoor scene from the original partial RGB and estimated O. Infer the activities and
approximate scale, and give a decision for each unknown angular region. Different regions can have different uses.
Passage reserves meaningful walking space and may have a door or wall decoration at its edge. Clear means there
is a specific reason to leave the region empty. Furnished means there is a compatible primary activity. Uncertain
is appropriate where the input gives weak information. An unseen direction is not known empty just because the
image cannot see it. Use original cues in visual_basis and separate hypotheses in assumptions. Do not invent rooms
unrelated to the photographed space. Answer with the requested JSON."""


C_PROMPT = """Build the primary layout for ONE 360-degree hypothesis using F and the original image. Per region propose
new physical groups that function together. Identify a specific worthwhile purpose for each group. Retain visible
instances in O and only propose distinct unseen furniture, not a reinterpretation of visible contents as unseen.
Choose the main anchor category and supporting furniture for the function. Use the given motif and category names.
An anchor can have several useful companion roles, e.g. a working seat plus a surface, not repeated props by default.
The precise meters, IDs, collisions and support are program jobs. No size or pose output. range is camera distance.
Within each region bearing lower_azimuth or higher_azimuth biases placement toward one edge of its angular interval.
If the intended use is passage, consider only justified boundary elements, keeping the route clear. For clear use [].
Separate ordinary hypotheses from original evidence. visible_omissions, if used, requires a specific original RGB cue
and its tight normalized box for an eligible physical instance missed in O. Return only JSON."""


def canonical(name):
    normalized = observation_categories.key(name)
    mapping, _ = observation_categories.official_labels()
    raw = ALIASES.get(normalized, name) if normalized not in mapping else name
    try:
        return observation_categories.category(raw)[0]
    except ValueError:
        return normalized.replace(" ", "_")


def functional(value):
    result = deepcopy(value)
    # Older decoder wording "open" did not distinguish walkways from truly clear space.
    for row in (
        result.get("directions", {}).values()
        if isinstance(result, dict) and isinstance(result.get("directions"), dict)
        else ()
    ):
        if isinstance(row, dict) and row.get("intent") == "open":
            row["intent"] = "passage"
    world_contract.wire(result, F_SCHEMA)
    return result


def menu():
    return {
        name: dict(anchors=list(anchors), core_parts=list(parts))
        for name, (anchors, parts) in MOTIFS.items()
        if name != "single"
    }


def content(value, f, prefix="primary"):
    world_contract.wire(value, state_categories.C_ENVELOPE)
    result = dict(sectors={name: [] for name in SECTORS}, visible=[], rejected=[], normalized=[])
    for sector in SECTORS:
        intent = f["directions"][sector]["intent"]
        rows = value["directions"].get(sector, [])
        if not isinstance(rows, list):
            result["rejected"].append(dict(sector=sector, reason="malformed_region"))
            continue
        for i, raw in enumerate(rows):
            key = f"{prefix}_{sector}_{i:02}"
            try:
                world_contract.wire(raw, GROUP)
            except ValueError as exc:
                result["rejected"].append(dict(group=key, reason="bad_group", detail=str(exc)))
                continue
            anchor = canonical(raw["anchor"])
            if (
                anchor not in world_contract.LABEL_TO_ID
                or intent == "clear"
                or (intent == "passage" and anchor not in BOUNDARY)
            ):
                result["rejected"].append(
                    dict(
                        group=key,
                        category=raw["anchor"],
                        reason="unsupported_category"
                        if anchor not in world_contract.LABEL_TO_ID
                        else "clear_space_or_passage_core",
                    )
                )
                continue
            parts = []
            for part in raw["companions"]:
                try:
                    world_contract.wire(part, state_categories.PART)
                except ValueError as exc:
                    result["rejected"].append(dict(group=key, reason="bad_part", detail=str(exc)))
                    continue
                label = canonical(part["category"])
                if label not in world_contract.LABEL_TO_ID or (intent == "passage" and label not in BOUNDARY):
                    result["rejected"].append(
                        dict(group=key, category=part["category"], reason="unsupported_part_or_passage_core")
                    )
                    continue
                if label != part["category"]:
                    result["normalized"].append(
                        dict(group=key, input=part["category"], label=label, role="companion")
                    )
                parts.append(dict(category=label, relation=part["relation"], origin="model", core=False))
            motif = MOTIF_ALIASES.get(raw["motif"], raw["motif"])
            if anchor == "gym_equipment":
                motif = "exercise"
            elif anchor in {"door", "window", "railing", "stairs"}:
                motif = "access"
            if motif not in MOTIFS or anchor not in MOTIFS[motif][0]:
                motif = "single"
            if anchor != raw["anchor"] or motif != raw["motif"]:
                result["normalized"].append(
                    dict(group=key, input=raw["anchor"], label=anchor, input_motif=raw["motif"], motif=motif)
                )
            for label, relation in MOTIFS[motif][1]:
                equivalents = {"chair", "stool", "seating"} if label == "chair" else {label}
                match = next(
                    (
                        part
                        for part in parts
                        if part["category"] in equivalents
                        and part["relation"] == relation
                        and not part["core"]
                    ),
                    None,
                )
                if match is None:
                    parts.append(dict(category=label, relation=relation, origin="functional_core", core=True))
                else:
                    match["core"] = True
            if anchor == "tv_monitor":
                # A TV can be wall-mounted in reality. Here a floor console makes support executable.
                if not any(p["category"] == "cabinet" for p in parts):
                    result["normalized"].append(
                        dict(group=key, input="tv_monitor", label="tv_monitor", added_support="cabinet")
                    )
                parts = [
                    dict(category="tv_monitor", relation="on_top", origin="model", core=True),
                    *(p for p in parts if p["category"] != "cabinet"),
                ]
                anchor = "cabinet"
            result["sectors"][sector].append(
                dict(
                    key=key,
                    motif=motif,
                    anchor=anchor,
                    range=raw["range"],
                    bearing=raw.get("bearing"),
                    companions=parts,
                    activity=f["directions"][sector]["use"],
                    reason=raw["reason"],
                )
            )
    rows = value.get("visible_omissions", [])
    for i, item in enumerate(rows if isinstance(rows, list) else []):
        try:
            world_contract.wire(item, state_categories.VISIBLE)
        except ValueError:
            result["rejected"].append(dict(visible=i, reason="invalid_rgb_omission"))
            continue
        category = canonical(item["category"])
        x0, y0, x1, y1 = item["bbox_xyxy_norm"]
        if category not in world_contract.LABEL_TO_ID or not (x0 < x1 and y0 < y1):
            result["rejected"].append(
                dict(visible=i, category=item["category"], reason="unrepresented_or_invalid_rgb_omission")
            )
            continue
        result["visible"].append(dict(item, category=category, index=i))
    return result
