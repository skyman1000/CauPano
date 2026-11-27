"""Run a pre-layout, open-ended panoramic object plan from RGB and frozen observations."""

import caupano.state.activity_program as activity_program
import caupano.state.backend as backend_ops
import caupano.state.camera_context as camera_context
import caupano.state.core_program as core_program
import caupano.state.coverage as coverage
import caupano.state.program_relations as program_relations
import caupano.state.provenance as provenance
import caupano.state.regional_profiles as regional_profiles
import caupano.state.requests as requests
import caupano.state.topology as topology


def context_for_plan(observed, camera, rgb, backend, calls, seed, answers):
    if answers is not None:
        return provenance.semantic_inputs(observed, camera, rgb, backend, calls, seed, answers)
    hfov = camera["hfov"]
    ask = requests.ask
    raw_v = None
    try:
        visual, raw_v = ask(
            backend,
            "local_scoped_visual_evidence",
            topology.PROMPT,
            dict(HFOV=hfov, IMAGE_SIZE=camera["image_size"]),
            topology.SCHEMA,
            lambda raw: topology.extract(raw, observed),
            rgb,
            calls,
            seed,
        )
        visual["status"] = "read_from_local_rgb"
    except backend_ops.InvalidAnswer as error:
        visual = dict(cues=[], rejected=[], status="visual_cue_plan_unavailable", error=str(error))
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
    raw = dict(V=raw_v, F=raw_f)
    return visual, topo, f, notes, None, raw


def fallback_plan(engine, camera, rgb, backend, calls, seed):
    program = activity_program
    packet = dict(
        B=camera_context.generation_context(camera),
        V=engine.visual,
        T=engine.topo,
        F=engine.room,
        MOTIFS=program.menu(),
        ALLOWED_CATEGORIES=list(program.CATEGORIES),
        ANGULAR_REGIONS_DEG=engine.bounds,
        ANGLE_CONVENTION="0 front, 90 right, 180 rear, 270 left",
    )
    return requests.ask(
        backend,
        "fallback_primary_groups",
        regional_profiles.C_PROMPT,
        packet,
        program.C_SCHEMA,
        lambda raw: coverage.primary_plan(raw, engine.room),
        rgb,
        calls,
        seed,
    )
