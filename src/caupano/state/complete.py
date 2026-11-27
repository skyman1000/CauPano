"""Complete one camera-local world from image evidence and functional hypotheses."""

from PIL import Image

import caupano.state.affordances as affordances
import caupano.state.atomic as atomic
import caupano.state.backend as backend_ops
import caupano.state.camera_context as camera_context
import caupano.state.clearance as clearance
import caupano.state.compat as compat
import caupano.state.context as context_ops
import caupano.state.context_queries as context_queries
import caupano.state.core_layout as core_layout
import caupano.state.expansion as expansion_ops
import caupano.state.export as export
import caupano.state.integrity as integrity
import caupano.state.invariants as invariants
import caupano.state.layout as layout
import caupano.state.open_plan as open_plan_ops
import caupano.state.provenance as provenance
import caupano.state.requests as requests
import caupano.state.schema as schema
import caupano.state.selection as selection
import caupano.state.topology as topology

METHOD = "caupano.functional_causal_panorama.v1"


PARENTS = dict(
    V=["I"],
    T=["V", "O", "camera"],
    F=["I", "V", "O", "T", "camera"],
    C_open=["I", "V", "O", "F", "T"],
    C_core=["I", "V", "O", "F", "T"],
    X_core=["C_core", "O", "F", "T", "camera"],
    C_complement=["X_core", "V", "O", "F", "T"],
    X=["C_open", "C_complement", "X_core", "O", "T", "camera"],
    C_expand=["I", "V", "O", "T", "X"],
    X_expanded=["C_expand", "X", "O", "T", "camera"],
    X_refined=["X_expanded", "O", "T", "camera"],
    G_full=["X_refined", "O"],
)


def query_open_plan(engine, camera, rgb, questions, seed, answers):
    if answers is not None:
        raw = answers["free_plan"]
        empty = dict(accepted=[], rejected=[], assessments={})
        parsed = open_plan_ops.validate(raw, engine) if raw is not None else empty
        return dict(parsed, decision="replayed_open_plan"), raw
    try:
        result, raw = questions.ask(
            "early_open_360_plan",
            selection.OPEN_PROMPT,
            open_plan_ops.packet(engine, camera_context.generation_context(camera)),
            open_plan_ops.SCHEMA,
            lambda raw: open_plan_ops.validate(raw, engine),
            rgb,
            seed,
        )
        return dict(result, decision="fresh_open_plan"), raw
    except backend_ops.InvalidAnswer as error:
        return dict(
            accepted=[], rejected=[], assessments={}, decision="open_plan_unavailable", error=str(error)
        ), None


def recover_visual(visual, observed, camera, rgb, questions, seed, notes, raw):
    if visual["cues"] or observed["objects"]:
        return visual
    try:
        cues, answer = questions.ask(
            "recover_original_evidence",
            topology.PROMPT
            + """
Recheck even sparse crops. Identify any actually visible architectural trace, fixture, edge, lighting,
floor material or object hint that is distinctive enough to ground a surrounding-space hypothesis.
Return no cue for content outside the visible pixels.""",
            dict(HFOV=camera["hfov"], IMAGE_SIZE=camera["image_size"]),
            topology.SCHEMA,
            lambda raw: topology.extract(raw, observed),
            rgb,
            seed,
        )
    except backend_ops.InvalidAnswer as error:
        notes.append(dict(stage="recover_original_evidence", reason=str(error)))
        return visual
    raw["V_recovery"] = answer
    return dict(cues, status="second_original_rgb_evidence") if cues["cues"] else visual


def explore(engine, camera, rgb, questions, seed):
    context = camera_context.generation_context(camera)
    plans, replies = {}, {}
    for index, side in enumerate(open_plan_ops.REGIONS):
        try:
            plan, raw = questions.ask(
                f"open_expansion_{side}",
                expansion_ops.PROMPT,
                expansion_ops.packet(engine, context, side),
                expansion_ops.SCHEMA,
                lambda raw: expansion_ops.validate(raw, engine, side),
                rgb,
                (seed + index + 1) % (2**32),
            )
        except backend_ops.InvalidAnswer as error:
            plans[side] = dict(
                groups=[], details=[], status="unavailable", rejected=[dict(reason=str(error))]
            )
        else:
            plans[side], replies[side] = dict(plan, status="accepted"), raw
    return plans, replies


def execute(scene, backend, seed, answers=None, replay=False, *, recorded=None, unsigned=None):
    observed, camera = atomic.make_context(scene)
    owner = scene / "completion"
    owner.mkdir(exist_ok=True)
    questions = requests.RequestLog(backend, owner / "calls", recorded=recorded, unsigned=unsigned)
    with Image.open(scene / "observation/input.png") as image:
        rgb = image.convert("RGB")
    hfov, dimensions = camera["hfov"], camera["image_size"]
    visual, topo, inferred, notes, core, raw = context_queries.context_for_plan(
        observed, camera, rgb, questions, seed, answers
    )
    if not replay:
        raw = dict(raw)
        visual = recover_visual(visual, observed, camera, rgb, questions, seed, notes, raw)
        topo = topology.build(visual, hfov)
    empty = dict(sectors={side: [] for side in open_plan_ops.REGIONS}, visible=[], rejected=[], normalized=[])
    before_layout = layout.Layout(observed, inferred, empty, hfov, dimensions, visual, topo, planning=True)
    open_content, free_raw = query_open_plan(before_layout, camera, rgb, questions, seed, answers)
    if core is None:
        try:
            core, raw["C0"] = context_queries.fallback_plan(before_layout, camera, rgb, questions, seed)
        except backend_ops.InvalidAnswer as error:
            core = empty
            notes = [*notes, dict(stage="core_plan", reason=str(error))]
    f, floor_opportunities = affordances.lower_floor_opportunities(inferred, visual)
    engine = layout.Layout(observed, f, core, hfov, dimensions, visual, topo)
    primary = core_layout.primary_layout(engine, core)
    secondary = core_layout.secondary_layout(engine)
    floor_resolution = affordances.furnish_low_floor(engine, floor_opportunities)
    station = affordances.complete(engine)
    completed = selection.complete(engine, open_content)
    plans, replies = ({}, {}) if replay else explore(engine, camera, rgb, questions, seed)
    extra = expansion_ops.complete(engine, open_content, completed, plans)
    extra_objects = sum(len(row.get("categories", ())) for row in extra["groups"]) + len(extra["details"])
    spatial = clearance.refine(engine)
    placed = [row for row in completed["resolution"] if row["status"] == "placed"]
    additions = secondary["resolution"] + floor_resolution + placed
    state, flat, audit = export.make_world(observed, f, engine, hfov, dimensions, additions, station)
    open_count = provenance.mark_provenance(state, audit, completed)
    state.update(completion_model_variant=METHOD, regional_hypotheses=completed["assessments"])
    expansion_ops.provenance(state, engine, extra)
    open_plan_ops.annotate_nonroot_relations(engine, audit)
    invariants.frozen_observation(observed, state)
    report = dict(
        status=open_content["decision"],
        open_activity_objects=open_count,
        selected_activity_groups=len(engine.placed),
    )
    audit.update(
        enrichment=report,
        regional_expansion=extra,
        expansion_responses=plans,
        visual_evidence=visual,
        cue_diagnostics=notes,
        spatial_topology=topo,
        open_activity=open_content,
        global_activity=completed,
        primary_layout=primary,
        adaptive_completion=secondary,
        station_needs=station,
        low_floor=floor_resolution,
        spatial_refinement=spatial,
    )
    trace = dict(
        kind=METHOD,
        parents=PARENTS,
        values=dict(
            V=visual,
            T=topo,
            F=inferred,
            C=dict(
                open_plan=open_content,
                core=core,
                selected=additions,
                final_groups=state["functional_compositions"],
            ),
        ),
        compiled_world_review=report,
        regional_expansion=extra,
        spatial_refinement=spatial,
        original_evidence=dict(rgb_sha256=camera["rgb_sha256"], observed_sha256=integrity.digest(observed)),
        accepted_model_responses=dict(raw, free_plan=free_raw, regional_expansion=replies),
        request_log=None
        if replay
        else {
            stage: {key: value for key, value in entry.items() if key != "value"}
            for stage, entry in questions.results.items()
        },
        one_world_only=True,
        causal_structure_identified=False,
    )
    out = owner / "world_01"
    if recorded is not None and questions.results.keys() != recorded.keys():
        raise ValueError("Trace stages do not match the completed world")
    out.mkdir(exist_ok=True)
    for name, value in zip(context_ops.EXPORTS, (state, flat, audit, trace)):
        atomic.atomic_write(out / name, value)
    gap = not state["world_state_ready"] or any(row["status"] != "placed" for row in primary["resolution"])
    summary = dict(
        status="complete_with_layout_gaps" if gap else "complete_needs_review",
        world_exported=True,
        observed=len(observed["objects"]),
        new=state["new_object_count"],
        cue_quality=f["cue_quality"],
        distinct_new_categories=len(
            {row["category_id"] for row in flat["objects"] if row["origin"] == "inferred"}
        ),
        actual_offscreen_centers_by_region=audit["actual_offscreen_centers_by_region"],
        offscreen_count=audit["offscreen_count"],
        open_activity_objects=open_count,
        accepted_open_groups=len(open_content["accepted"]),
        open_plan_status=open_content["decision"],
        enrichment=report,
        expansion_objects=extra_objects,
        regional_answers={side: value["status"] for side, value in plans.items()},
        moved_groups=len(spatial["moved_groups"]),
        clearance_before=spatial["before"],
        clearance_after=spatial["after"],
        output_files={name: schema.sha(out / name) for name in context_ops.EXPORTS},
    )
    atomic.atomic_write(owner / "summary.json", summary)
    for name in ("last_failure.json", "error.txt"):
        (owner / name).unlink(missing_ok=True)
    return summary


def saved(scene):
    owner = scene / "completion"
    path = owner / "summary.json"
    if not path.is_file():
        return None
    summary = schema.read(path)
    out = owner / "world_01"
    if (
        not summary["world_exported"]
        or set(summary["output_files"]) != set(context_ops.EXPORTS)
        or any(schema.sha(out / name) != expected for name, expected in summary["output_files"].items())
    ):
        raise ValueError(f"Changed committed world: {scene.name}")
    state = schema.read(out / "G_full.json")
    if state["completion_model_variant"] not in (METHOD, compat.COMPLETION_METHOD):
        raise ValueError(f"Wrong committed state version: {scene.name}")
    invariants.frozen_observation(schema.read(scene / "observation" / context_ops.OBSERVATION), state)
    return summary
