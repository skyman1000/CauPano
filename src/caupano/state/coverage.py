"""Find unmet functional prerequisites and fit their realizations against the compiled world."""

import caupano.state.program_relations as program_relations
import caupano.state.requests as requests_ops

BATH = ("bathroom", "washroom", "bathing")


CORE_DETAILS = {
    "work": {"lighting"},
    "reading": {"lighting"},
    "sleeping": {"lighting", "cushion"},
    "preparation": {"appliances"},
    "washing": {"towel"},
}


def primary_plan(raw, f):
    plan = requests_ops.primary(raw, f)
    labels = {"bed"} if program_relations.has(f["scene_use"], ("bedroom", "sleeping")) else set()
    if program_relations.has(f["scene_use"], BATH) and not program_relations.has(
        f["scene_use"], ("spa", "communal", "public")
    ):
        labels |= {"bathtub", "shower", "toilet"}
    # An ordinary bath/bed duplication with the same physical category and no distinct instance evidence
    # gets one realization. Multi-use public scenes retain the model's grouping.
    selected = {}
    for region, groups in plan["sectors"].items():
        retained = []
        for group in groups:
            anchor = group["anchor"]
            if anchor in labels and anchor in selected:
                plan["rejected"].append(
                    dict(
                        group=group["key"],
                        kept=selected[anchor],
                        category=anchor,
                        reason="repeated_ordinary_room_fixture_hypothesis",
                    )
                )
                continue
            retained.append(group)
            if anchor in labels:
                selected[anchor] = group["key"]
        plan["sectors"][region] = retained
    return plan


def legacy_layout_f(f):
    # Integer references are derived from the verified phrases for the prior geometry API.
    notes = {
        key: [
            dict(
                role=item["role"],
                cue_index=f["visual_basis"].index(item["cue"]) if item["cue"] else -1,
                reason=item["reason"],
            )
            for item in proposals
        ]
        for key, proposals in f["direction_activities"].items()
    }
    return dict(f, direction_activities=notes)


def surface_requests(engine, sites, f):
    groups = {row.group["key"]: row for row in engine.placed}
    bath_scene = program_relations.has(f["scene_use"], BATH)
    selected = []
    for site in sites:
        group = groups[site["group"]].group
        if f["cue_quality"] == "architectural_only":
            continue
        allowed = set(CORE_DETAILS.get(group["motif"], ()))
        if bath_scene and site["host"] in {"cabinet", "counter", "chest_of_drawers", "table"}:
            allowed.add("towel")
        if "appliances" in allowed and engine.observed_counts["appliances"]:
            allowed.remove("appliances")
        for label in site["allowed_categories"]:
            if label in allowed:
                selected.append(
                    dict(
                        site=site["site"],
                        category=label,
                        reason=f"{label} serves the realized {group['motif']} function on this support.",
                    )
                )
    # Choose one solution per function in each group, leaving unrelated aesthetic objects out.
    return list(
        {(sites[item["site"]]["group"], item["category"]): item for item in reversed(selected)}.values()
    )
