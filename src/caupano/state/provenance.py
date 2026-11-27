"""Run the image-conditioned, open-activity panorama completion pipeline."""

import caupano.state.activity_program as activity_program
import caupano.state.backend as backend_ops
import caupano.state.camera_context as camera_context
import caupano.state.core_program as core_program
import caupano.state.coverage as coverage
import caupano.state.program_relations as program_relations
import caupano.state.regional_profiles as regional_profiles
import caupano.state.requests as requests
import caupano.state.topology as topology

KIND = "functional_open_activity_panorama_v6_13"


def semantic_inputs(observed, camera, rgb, backend, calls, seed, saved):
    hfov, dimensions = camera["hfov"], camera["image_size"]
    visual = dict(cues=[], rejected=[])
    ask = requests.ask
    if saved is not None:
        raw_v = saved["V"]
        if raw_v is not None:
            visual = topology.extract(raw_v, observed)
        visual["status"] = (
            "saved_v6_12_visual_cues" if raw_v is not None else "unavailable_f_and_c0_still_use_rgb"
        )
        topo = topology.build(visual, hfov)
        f, notes = topology.functional(saved["F"], visual, topo)
        return visual, topo, f, notes, coverage.primary_plan(saved["C0"], f), saved

    raw_v = None
    try:
        visual, raw_v = ask(
            backend,
            "local_scoped_visual_evidence",
            topology.PROMPT,
            dict(HFOV=hfov, IMAGE_SIZE=dimensions),
            topology.SCHEMA,
            lambda raw: topology.extract(raw, observed),
            rgb,
            calls,
            seed,
        )
        visual["status"] = "read_from_local_rgb"
    except backend_ops.InvalidAnswer as error:
        visual.update(status="unavailable_f_and_c0_still_use_rgb", error=str(error))
    topo = topology.build(visual, hfov)
    packet = dict(
        B=camera_context.generation_context(camera),
        V=visual,
        T=topo,
        ANGULAR_REGIONS_DEG=activity_program.sector_bounds(hfov),
        ANGLE_CONVENTION="0 front, 90 right, 180 rear, 270 left",
        ACTIVITY_ROLES=list(core_program.ROLES),
        NUM_ESTIMATED_OBSERVED=len(observed["objects"]),
    )
    (f, notes), raw_f = ask(
        backend,
        "functional_world_program",
        regional_profiles.F_PROMPT,
        packet,
        program_relations.F_SCHEMA,
        lambda raw: topology.functional(raw, visual, topo),
        rgb,
        calls,
        seed,
    )
    packet.update(F=f, MOTIFS=activity_program.menu(), ALLOWED_CATEGORIES=list(activity_program.CATEGORIES))
    plan, raw_c = ask(
        backend,
        "primary_activity_groups",
        regional_profiles.C_PROMPT,
        packet,
        core_program.C_SCHEMA,
        lambda raw: coverage.primary_plan(raw, f),
        rgb,
        calls,
        seed,
    )
    return visual, topo, f, notes, plan, dict(V=raw_v, F=raw_f, C0=raw_c)


def mark_provenance(state, audit, completed):
    state["completion_model_variant"] = KIND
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
