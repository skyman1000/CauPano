"""Build the full camera-frame state and annotate realized relations."""

from caupano.state import activity_program, world_state


def _assemble_world(observed, f, engine, hfov, dims):
    placements = [(row.sector, row.group, row.boxes, row.indices) for row in engine.placed]
    state, flat, audit = world_state.make_world(
        observed, f, placements, engine.local, engine.diagnostics(), hfov, dims
    )
    box_to_id = {}
    support = {}
    mounts = {}
    i = 0
    for placement in engine.placed:
        group, boxes = placement.group, placement.boxes
        for box in boxes:
            box_to_id[box.key] = f"hidden_{i:03}"
            i += 1
        if boxes[0].category in activity_program.BOUNDARY:
            mounts[box_to_id[boxes[0].key]] = "perimeter_backing_hypothesis"
        for box, index in zip(boxes[1:], placement.indices):
            part = group["companions"][index]
            if part["relation"] == "on_top":
                support[box_to_id[box.key]] = box_to_id[part.get("support_key", boxes[0].key)]
            if part["relation"] == "above":
                mounts[box_to_id[box.key]] = (
                    "ceiling_height_hypothesis"
                    if box.category == "lighting"
                    else "backing_above_anchor_hypothesis"
                )
    bank = {o["track_id"]: o for o in state["objects"]}
    for relation in audit["authored_layout_relations"]:
        child = relation["a"]
        if child not in support:
            continue
        host = support[child]
        a, b = bank[child], bank[host]
        ca, sa = a["center_local_m"]["value"], a["size_aabb_local_m"]["value"]
        cb, sb = b["center_local_m"]["value"], b["size_aabb_local_m"]["value"]
        gap = ca[1] - sa[1] / 2 - cb[1] - sb[1] / 2
        inside = all(abs(ca[k] - cb[k]) + sa[k] / 2 <= sb[k] / 2 + 1e-7 for k in (0, 2))
        if abs(gap) > 1e-7 or not inside:
            raise ValueError(f"Exported on-top geometry disagrees with the host: {child} → {host}")
        relation.update(b=host, vertical_gap_m=gap, footprint_contained=inside)
        a["completion_evidence"]["host_id"] = host
    for oid, assumption in mounts.items():
        bank[oid]["completion_evidence"]["mount_assumption"] = assumption
    audit["rear_center_count"] = sum(
        row["center_local_m"]["value"][2] < -1e-6 for row in state["objects"][len(observed["objects"]) :]
    )
    audit["rear_center_tolerance_m"] = 1e-6
    audit["realized_top_contacts"] = len(support)
    audit["surface_enrichment_objects"] = audit["companion_origins"].get("surface_enrichment", 0)
    return state, flat, audit


def _annotate_opportunities(state, additions):
    if additions:
        keys = {row["group"]: row for row in additions if row["status"] == "placed"}
        bank = {item["track_id"]: item for item in state["objects"]}
        for group in state["functional_compositions"]:
            choice = keys.get(group["key"])
            if choice is None:
                continue
            group.update(activity_role=choice["role"], opportunity_id=choice["option"])
            for member in group["members"]:
                evidence = bank[member["ref"]]["completion_evidence"]
                evidence.update(activity_role=choice["role"], opportunity_id=choice["option"])
                if evidence["source"] == "model_anchor":
                    evidence["source"] = "selected_activity_anchor"
                    if choice["role"] == "drying":
                        evidence["mount_assumption"] = "perimeter_towel_rail_hypothesis"


def _annotate_station(audit, engine, station):
    assigned = {
        box.key: f"hidden_{i:03}" for i, box in enumerate(box for row in engine.placed for box in row.boxes)
    }
    by_child = {assigned[row["child_key"]]: row for row in station if row["status"] == "placed"}
    for rel in audit["authored_layout_relations"]:
        if rel["a"] in by_child:
            source = by_child[rel["a"]]
            rel.update(b=assigned[source["parent_key"]], source="realized_station_affordance")
            source.update(entity_id=rel["a"], parent_id=rel["b"])
            item = audit["geometry_by_instance"][rel["a"]]
            item.update(affordance=source["role"], parent_id=rel["b"])
            if source["relation"] == "wall_beside":
                item["mount_assumption"] = "perimeter_backing_hypothesis"
    audit["surface_enrichment_objects"] += sum(
        row["status"] == "placed" and row["relation"] == "on_top" for row in station
    )


def _annotate_global_activities(state, audit):
    by_id = {row["track_id"]: row for row in state["objects"]}
    global_ids = set()
    for group in state["functional_compositions"]:
        if group["key"].startswith("global_"):
            for i, member in enumerate(group["members"]):
                global_ids.add(member["ref"])
                evidence = by_id[member["ref"]]["completion_evidence"]
                evidence.update(global_role=group["activity"], regional_hypothesis=True)
                if i == 0:
                    evidence["source"] = "panoramic_activity_anchor"
    audit["global_support_contacts"] = sum(
        row["kind"] == "on_top" and row["a"] in global_ids for row in audit["authored_layout_relations"]
    )
    audit["surface_enrichment_objects"] += audit["global_support_contacts"]


def make_world(observed, f, engine, hfov, dims, additions=(), station=()):
    state, flat, audit = _assemble_world(observed, f, engine, hfov, dims)
    _annotate_opportunities(state, additions)
    _annotate_station(audit, engine, station)
    _annotate_global_activities(state, audit)
    return state, flat, audit
