"""Run a pre-layout, open-ended panoramic object plan from RGB and frozen observations."""

import caupano.state.activity_program as activity_program
import caupano.state.backend as backend_ops
import caupano.state.camera_context as camera_context
import caupano.state.core_program as core_program
import caupano.state.coverage as coverage
import caupano.state.program_relations as program_relations
import caupano.state.regional_profiles as regional_profiles
import caupano.state.topology as topology


def context_for_plan(observed, camera, rgb, questions, seed, answers):
    if answers is not None:
        visual = dict(cues=[], rejected=[])
        if answers["V"] is not None:
            visual = topology.extract(answers["V"], observed)
        visual["status"] = "replayed_visual_cues" if answers["V"] is not None else "visual_cues_unavailable"
        topo = topology.build(visual, camera["hfov"])
        f, notes = topology.functional(answers["F"], visual, topo)
        return visual, topo, f, notes, coverage.primary_plan(answers["C0"], f), answers
    hfov = camera["hfov"]
    raw_v = None
    try:
        visual, raw_v = questions.ask(
            "local_scoped_visual_evidence",
            topology.PROMPT,
            dict(HFOV=hfov, IMAGE_SIZE=camera["image_size"]),
            topology.SCHEMA,
            lambda raw: topology.extract(raw, observed),
            rgb,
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
    (f, notes), raw_f = questions.ask(
        "functional_world_program",
        regional_profiles.F_PROMPT,
        packet,
        program_relations.F_SCHEMA,
        lambda raw: topology.functional(raw, visual, topo),
        rgb,
        seed,
    )
    raw = dict(V=raw_v, F=raw_f)
    return visual, topo, f, notes, None, raw


def fallback_plan(engine, camera, rgb, questions, seed):
    packet = dict(
        B=camera_context.generation_context(camera),
        V=engine.visual,
        T=engine.topo,
        F=engine.room,
        MOTIFS=activity_program.menu(),
        ALLOWED_CATEGORIES=list(activity_program.CATEGORIES),
        ANGULAR_REGIONS_DEG=engine.bounds,
        ANGLE_CONVENTION="0 front, 90 right, 180 rear, 270 left",
    )
    return questions.ask(
        "fallback_primary_groups",
        regional_profiles.C_PROMPT,
        packet,
        activity_program.C_SCHEMA,
        lambda raw: coverage.primary_plan(raw, engine.room),
        rgb,
        seed,
    )
