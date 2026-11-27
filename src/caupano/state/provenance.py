"""Attach image evidence references to the realized open activity groups."""


def mark_provenance(state, audit, completed):
    dynamic = {
        row["group"]: row["evidence"]
        for row in completed["resolution"]
        if row["status"] == "placed" and row["source"] == "local_rgb_activity_proposal"
    }
    by_id = {obj["track_id"]: obj for obj in state["objects"]}
    count = 0
    for group in state["functional_compositions"]:
        original = dynamic.get(group["key"])
        if original is None:
            continue
        refs = dict(original_cue_ids=original["cue_ids"], original_observed_ids=original["observed_ids"])
        group.update(activity_hypothesis=original["activity"], **refs)
        for member in group["members"]:
            by_id[member["ref"]]["completion_evidence"].update(
                activity_proposal_source="local_rgb_and_observation", **refs
            )
            count += 1
    audit["open_activity_objects"] = count
    return count
