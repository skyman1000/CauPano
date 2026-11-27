"""Plan open image-conditioned functions first, then realize their object relationships."""

import numpy as np

import caupano.state.activity_program as activity_program
import caupano.state.boxes as boxes_ops
import caupano.state.categories as state_categories
import caupano.state.configurations as configurations
import caupano.state.core_layout as core_layout
import caupano.state.json_schema as json_schema
import caupano.state.open_layout as open_layout
import caupano.state.placement as placement
import caupano.state.program_relations as program_relations
import caupano.state.topology as topology

REGIONS = open_layout.REGIONS


PART = json_schema.obj(
    dict(
        category=open_layout.CATEGORY,
        relation=dict(enum=list(state_categories.RELATIONS)),
        host=dict(type="integer", minimum=0),
        essential=dict(type="boolean"),
    )
)


GROUP = json_schema.obj(
    dict(
        activity=json_schema.S,
        anchor=open_layout.CATEGORY,
        companions=json_schema.arr(PART),
        placements=json_schema.arr(open_layout.PREFERENCE),
        evidence_ids=json_schema.arr(json_schema.S),
        reason=json_schema.S,
    )
)


GROUP_ENVELOPE = json_schema.obj(dict(GROUP["properties"], companions=json_schema.arr(dict(type="object"))))


ZONE = json_schema.obj(
    dict(
        intent=dict(enum=["compatible_use", "circulation", "uncertain"]),
        reason=json_schema.S,
        groups=json_schema.arr(GROUP),
    )
)


SCHEMA = json_schema.obj(dict(regions=json_schema.obj({region: ZONE for region in REGIONS})))


PROMPT = """Build the first object plan for ONE plausible 360-degree state from the original partial RGB and
read-only observations. The empty off-camera sectors are still unexplored. Reason about the visible scene's use,
what other activities would naturally coexist with it, and the actual objects that would serve those activities.
Look beyond the photograph's immediate foreground. Consider the right, rear and left as different opportunities.

For EACH region state what could use that space, or a specific reason for keeping its space open. Unseen alone
does not imply empty or circulation. compatible_use must have at least one concrete group. Use circulation or
uncertain with no groups where that is justified. Consider layers of a plausible layout, including independent
activities and useful objects around their furniture, wherever the observed setting supports them. Activity names
are yours to define. Use the official object labels exactly. No target count. Prefer plausible alternative
activities to repeating the same furnishing everywhere. The room-use interpretation is provisional.

A group has one new anchor and optional companions. Host 0 is the anchor. The first companion is host 1,
the second is host 2, and so on. A companion only references an earlier member. For a reading chair with a side
table and a lamp, the table is beside host 0 and the lamp is on_top of host 1. Mark a part essential only if
the group stops making sense without it. Positions in placements are ranked alternatives for ONE group.
Start with the current region, then optionally list another believable region or a different band.

For grounds use the single evidence_ids list with exact keys from LOCAL_EVIDENCE. Explain why those visible
details suggest the group would belong. Mark unseen functions as inferences. Do not claim unseen locations
or repeat items visible in the source. Keep usable approaches to real openings and stairs clear. A different
level, outdoors, or a room beyond an opening is separate from the camera area. Return the requested JSON."""


def packet(engine, camera_context):
    cues, observed = open_layout.evidence_bank(engine)
    objects = {row["id"]: row for row in camera_context["observed"]}
    bank = {
        key: dict(
            kind="image_cue",
            description=cue["description"],
            scope=cue["scope"],
            bbox_xyxy_norm=cue["image_xyxy"],
        )
        for key, cue in cues.items()
    }
    bank.update({key: dict(objects[key], kind="observed_object") for key in observed})
    return dict(
        LOCAL_EVIDENCE=bank,
        ROOM_USE_HYPOTHESIS=engine.room["scene_use"],
        ROOM_SCALE_HYPOTHESIS=engine.room["scale"],
        ANGULAR_REGIONS_DEG=engine.bounds,
        VIEW_CONVENTION="0 front, 90 right, 180 rear, 270 left",
        VISIBLE_OPENINGS=engine.openings,
        ALLOWED_CATEGORIES=list(activity_program.CATEGORIES),
    )


def validate(raw, engine):
    json_schema.wire(
        raw,
        json_schema.obj(
            dict(
                regions=json_schema.obj(
                    {
                        region: json_schema.obj(
                            dict(
                                intent=ZONE["properties"]["intent"],
                                reason=json_schema.S,
                                groups=json_schema.arr(dict(type="object")),
                            )
                        )
                        for region in REGIONS
                    }
                )
            )
        ),
    )
    cues, observed = open_layout.evidence_bank(engine)
    accepted, rejected, seen = [], [], set()
    for region, zone in raw["regions"].items():
        for index, row in enumerate(zone["groups"]):
            try:
                json_schema.wire(row, GROUP_ENVELOPE)
                refs = list(dict.fromkeys(row["evidence_ids"]))
                cue_ids = [key for key in refs if key in cues]
                observed_ids = [key for key in refs if key in observed]
                unmatched = [key for key in refs if key not in cues and key not in observed]
                if not cue_ids and not observed_ids:
                    raise ValueError("no_valid_local_evidence_id")
                visual = [cues[key] for key in cue_ids]
                labels = [observed[key] for key in observed_ids]
                use_support = any(cue["kind"] not in topology.SHELL for cue in visual) or any(
                    label in activity_program.CATEGORIES and label not in open_layout.STRUCTURAL
                    for label in labels
                )
                if row["anchor"] not in open_layout.STRUCTURAL and not use_support:
                    raise ValueError("group_requires_a_visible_use_cue_or_observed_content")
                if row["anchor"] in open_layout.SURFACE_ONLY:
                    raise ValueError("anchor_needs_an_explicit_support")
                parts, ignored_parts = [], []
                host_index = {0: 0}
                for part_index, part in enumerate(row["companions"], 1):
                    try:
                        json_schema.wire(part, PART)
                        if part["host"] not in host_index:
                            raise ValueError("host_must_reference_a_retained_earlier_member")
                        if part["category"] in open_layout.SURFACE_ONLY and part["relation"] != "on_top":
                            raise ValueError("companion_needs_an_explicit_support")
                    except ValueError as error:
                        if part.get("essential") is not False:
                            raise
                        ignored_parts.append(dict(index=part_index, reason=str(error)))
                        continue
                    parts.append(dict(part, host=host_index[part["host"]]))
                    host_index[part_index] = len(parts)
                categories = {row["anchor"], *(part["category"] for part in parts)}
                if any(core_layout.nonlocal_category(engine, label) for label in categories):
                    raise ValueError("category_supported_only_by_remote_context")
                if any(
                    not open_layout.admits_structure(label, visual, labels)
                    for label in categories & open_layout.ARCHITECTURAL
                ):
                    raise ValueError("architectural_category_missing_specific_evidence")
                placements = list(
                    {(p["region"], p["range"], p["bearing"]): p for p in row["placements"]}.values()
                )
                if not placements:
                    raise ValueError("missing_candidate_location")
                activity = " ".join(row["activity"].split())
                signature = (
                    program_relations.normalized(activity),
                    row["anchor"],
                    tuple((part["category"], part["relation"], part["host"]) for part in parts),
                )
                if signature in seen:
                    raise ValueError("duplicate_group_use_alternate_placements")
            except ValueError as error:
                rejected.append(dict(region=region, index=index, reason=str(error)))
                continue
            seen.add(signature)
            accepted.append(
                dict(
                    row,
                    activity=activity,
                    cue_ids=cue_ids,
                    observed_ids=observed_ids,
                    companions=parts,
                    placements=placements,
                    ignored_ids=unmatched,
                    ignored_parts=ignored_parts,
                    origin_region=region,
                    key=f"global_open_{region}_{index:02d}",
                )
            )
    assessments = {
        region: {k: zone[k] for k in ("intent", "reason")} for region, zone in raw["regions"].items()
    }
    return dict(accepted=accepted, rejected=rejected, assessments=assessments)


def assemble(engine, group, anchor, heading, floor):
    """Instantiate member relations along the model's ordered host graph."""
    members, indices = {0: anchor}, []
    for index, part in enumerate(group["companions"]):
        host = members.get(part["host"])
        if host is None:
            choices = ()
        elif (
            part["relation"] == "on_top"
            and part["category"] == "cushion"
            and host.category in placement.SEATS
        ):
            size = placement.top_size("cushion")
            center = host.center + np.array([0.0, (host.size[1] + size[1]) / 2, 0.0])
            choices = (boxes_ops.Box("cushion", center, size),) if placement.fits_top(host, "cushion") else ()
        else:
            choices = placement.candidates_for_part(part, host, heading, floor, index)
        for child in choices:
            if engine.eligible(child, engine.fixed + list(members.values())):
                child.key = f"{group['key']}_{index}"
                members[index + 1] = child
                indices.append(index)
                break
        else:
            if part["core"]:
                return None
    return list(members.values()), indices


def geometric_candidates(engine, region, group, prefer):
    lower, upper = engine.bounds[region]
    category = group["anchor"]
    floor = engine.calibration["camera_y_floor_proxy_m"]
    perimeter = category in configurations.EDGE
    desired = engine.reaches[region] * (
        0.97 if perimeter else {"inner": 0.50, "middle": 0.73, "outer": 0.93}[group["range"]]
    )
    bearing = placement.ANGULAR_PREFERENCE[group["bearing"]]
    fractions = (0.37, 0.48, 0.57, 0.66, 0.74, 0.82, 0.91, 0.97)
    options = {}
    for u in placement.ANGULAR_CANDIDATES:
        heading = lower + u * (upper - lower)
        axis = boxes_ops.bearing(heading)
        shape = boxes_ops.shape(category)
        if perimeter:
            shape = placement.shape_at_edge(shape, heading)
        for fraction in fractions:
            if perimeter and fraction < 0.60:
                continue
            distance = fraction * engine.radius
            for scale in (1.0, 0.87, 0.75):
                size = shape * np.array([scale, max(0.91, scale), scale])
                center = axis * distance
                center[1] = boxes_ops.center_height(category, size, floor)
                anchor = boxes_ops.Box(category, center, size, group["key"])
                if not engine.eligible(anchor, engine.fixed):
                    continue
                result = assemble(engine, group, anchor, heading, floor)
                if result is None:
                    continue
                boxes, indices = result
                access = configurations.access_box(anchor, axis, floor)
                if not configurations.available(boxes, access, engine.fixed, engine.reservations) or (
                    access is not None
                    and any(configurations.footprint_near(access, box) for box in boxes[1:])
                ):
                    continue
                near_opening = any(
                    row["reach_m"] is None and open_layout.azimuth_gap(heading, row["bearing_deg"]) < 19
                    for row in engine.openings
                )
                missing = len(group["companions"]) - len(indices)
                cost = (
                    abs(distance - desired) / engine.radius
                    + 0.30 * abs(u - bearing)
                    + 0.45 * (1 - scale)
                    + 0.08 * missing
                    + prefer
                    + (0.16 if near_opening else 0.0)
                )
                cell = (min(2, int(3 * u)), np.digitize(fraction, (0.60, 0.82)))
                if cell not in options or cost < options[cell].cost:
                    options[cell] = core_layout.Candidate(
                        placement.Placement(region, group, boxes, indices), access, float(cost), scale
                    )
    return list(options.values())


def requests(engine, plan):
    rows = []
    private = not program_relations.has(engine.room["scene_use"], core_layout.PUBLIC)
    for hypothesis in plan["accepted"]:
        key, category = hypothesis["key"], hypothesis["anchor"]
        parts = [
            dict(part, core=part["essential"], origin="grounded_activity_companion")
            for part in hypothesis["companions"]
        ]
        for index, part in enumerate(parts):
            if part["relation"] == "on_top":
                part["support_key"] = key if part["host"] == 0 else f"{key}_{part['host'] - 1}"
        options = []
        for rank, pref in enumerate(hypothesis["placements"]):
            region = pref["region"]
            if plan["assessments"][region]["intent"] == "circulation" and category not in configurations.EDGE:
                continue
            if private and category in core_layout.FIXTURES and engine.served_fixtures[category]:
                continue
            group = dict(
                key=key,
                anchor=category,
                motif="single",
                companions=parts,
                range=pref["range"],
                bearing=pref["bearing"],
                activity=hypothesis["activity"],
                reason=hypothesis["reason"],
            )
            offset = min(0.17, 0.05 * rank) + (
                0.07 if plan["assessments"][region]["intent"] == "uncertain" else 0.0
            )
            options.extend(geometric_candidates(engine, region, group, offset))
        rows.append((key, hypothesis, options))
    return rows


def annotate_nonroot_relations(engine, audit):
    ids = {
        box.key: f"hidden_{i:03}" for i, box in enumerate(box for row in engine.placed for box in row.boxes)
    }
    by_child = {relation["a"]: relation for relation in audit["authored_layout_relations"]}
    for row in engine.placed:
        for child, index in zip(row.boxes[1:], row.indices):
            part = row.group["companions"][index]
            if part.get("host") and part["relation"] != "on_top":
                by_child[ids[child.key]]["b"] = ids[f"{row.group['key']}_{part['host'] - 1}"]
