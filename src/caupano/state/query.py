"""Abduce a surrounding activity program and realize one camera-centered object world."""

import hashlib
import json
from collections import Counter

import caupano.observation.provider as provider
import caupano.observation.taxonomy as taxonomy
import caupano.state.atomic as atomic
import caupano.state.backend as backend_ops
import caupano.state.boxes as boxes_ops
import caupano.state.categories as state_categories
import caupano.state.cue_contract as cue_contract
import caupano.state.integrity as integrity
import caupano.state.invariants as invariants
import caupano.state.schema as schema_ops
import caupano.state.world_contract as world_contract


def ask(backend, stage, question, packet, schema, validate, image, calls, seed):
    prompt = question + "\nOUTPUT_JSON_SCHEMA:\n" + json.dumps(schema, ensure_ascii=False)
    prompt += "\nINPUTS_JSON:\n" + json.dumps(packet, ensure_ascii=False, allow_nan=False)
    signature = integrity.digest(
        dict(
            protocol=state_categories.KIND,
            stage=stage,
            prompt=prompt,
            seed=seed,
            image_sha256=hashlib.sha256(provider.image_bytes(image)).hexdigest(),
        )
    )
    checkpoint = calls / (stage + ".accepted.json")
    if checkpoint.exists():
        saved = schema_ops.read(checkpoint)
        if saved["request"] != signature or integrity.digest(saved["value"]) != saved["value_sha256"]:
            raise ValueError(f"Changed accepted checkpoint: {checkpoint}")
        return validate(saved["value"]), saved["value"]
    directory = calls / stage
    index = 1
    while (directory / f"{index:03}").exists():
        index += 1
    detail = ""
    for attempt in (index, index + 1):
        folder = directory / f"{attempt:03}"
        folder.mkdir(parents=True)
        actual_seed = (seed + attempt - 1) % (2**32)
        print(json.dumps(dict(stage=stage, attempt=attempt, seed=actual_seed)), flush=True)
        try:
            value = backend.ask(
                image,
                detail + prompt,
                folder / "response.txt",
                seed=actual_seed,
                max_tokens=4096 if stage != "functional_world_program" else 2304,
                schema=schema,
            )
            parsed = validate(value)
        except (ValueError, KeyError, TypeError) as exc:
            atomic.atomic_write(folder / "validation.json", dict(error=str(exc)))
            if attempt != index:
                raise backend_ops.InvalidAnswer(f"{stage}: {exc}") from exc
            detail = f"Correct the output format for this scene. Last issue: {exc}\n"
        else:
            atomic.atomic_write(
                checkpoint,
                dict(request=signature, value=value, value_sha256=integrity.digest(value), seed=actual_seed),
            )
            return parsed, value


def make_world(observed, f, planned, local, audit, hfov, image_size):
    objects, groups, semantic_relations = [], [], []
    origins = {}

    def add_box(box, role, group_id, source):
        oid = f"hidden_{len(objects):03}"
        objects.append(
            dict(
                id=oid,
                category_id=world_contract.LABEL_TO_ID[box.category],
                role=role,
                group_ref=group_id,
                size_m=box.size.tolist(),
                placement=dict(mode="center", center_m=box.center.tolist()),
            )
        )
        origins[oid] = source
        return oid

    for sector, group, boxes, indices in planned:
        group_id = f"grp_{len(groups):03}"
        anchor = add_box(
            boxes[0],
            "primary",
            group_id,
            dict(mode="off_view_group", sector=sector, motif=group["motif"], source="model_anchor"),
        )
        members = [dict(ref=anchor, role="primary")]
        for box, index in zip(boxes[1:], indices):
            part = group["companions"][index]
            oid = add_box(
                box,
                part["relation"],
                group_id,
                dict(mode="off_view_group", sector=sector, motif=group["motif"], source=part["origin"]),
            )
            members.append(dict(ref=oid, role=part["relation"]))
            semantic_relations.append(
                dict(kind=part["relation"], a=oid, b=anchor, source="programmed_group_geometry")
            )
        groups.append(
            dict(
                id=group_id,
                key=group["key"],
                activity=group["activity"],
                motif=group["motif"],
                sector=sector,
                reason=group["reason"],
                members=members,
            )
        )
    for box, row in local:
        add_box(
            box,
            "visual_omission_candidate",
            None,
            dict(
                mode="estimated_from_original_rgb_box",
                bbox_xyxy_norm=row["bbox_xyxy_norm"],
                cue=row["cue"],
                depth_measured=False,
            ),
        )

    state, computed = cue_contract.compile_world(
        observed, dict(objects=objects, groups=groups, aliases=[]), hfov, image_size
    )
    observed_count = len(observed["objects"])
    rows = state["objects"][observed_count:]
    visibility = {row["id"]: row for row in computed["geometry_advisory"]["objects"]}
    sectors = Counter()
    for row in rows:
        oid = row["track_id"]
        source = origins[oid]
        check_row = visibility[oid]
        if check_row["camera_inside_box_proxy"] or (
            source["mode"] == "off_view_group" and check_row["intersects_input_box_proxy"]
        ):
            raise ValueError(f"Solver/export geometry differs for {oid}")
        row.update(completion_origin="inferred", completion_evidence=source)
        if source["mode"] == "off_view_group":
            angle = boxes_ops.angle_of(row["center_local_m"]["value"])
            region = next(
                name for name, (lo, hi) in state_categories.sector_bounds(hfov).items() if lo <= angle <= hi
            )
            sectors[region] += 1
    gaps = bool(audit["unsatisfied_furnished_regions"] or audit["incomplete_core_groups"])
    audit.update(
        computed,
        authored_layout_relations=semantic_relations,
        geometry_by_instance=origins,
        actual_offscreen_centers_by_region=dict(sectors),
        offscreen_count=sum(sectors.values()),
        rear_center_count=sum(row["center_local_m"]["value"][2] < 0 for row in rows),
        layout_audit="unresolved_program_geometry" if gaps else "composed_proxy_geometry",
        dimensions_source="explicit_category_and_role_full_aabb_priors",
        no_measured_depth_or_room_shell=True,
        review_outcome="programmed_layout_validation",
    )
    camera = dict(hfov_degrees=hfov, image_size=image_size, model="centered_pinhole")
    state.update(
        completion_model_variant=state_categories.KIND,
        functional_structure=f,
        functional_compositions=groups,
        observed_object_count=observed_count,
        new_object_count=len(rows),
        orientation_predicted=False,
        size_semantics="full camera-axis AABB edge lengths",
        projection_camera=camera,
        world_state_ready=not gaps,
        world_state_ready_scope="schema_and_proxy_composition",
        semantics_verified=False,
        physical_validity_verified=False,
        causal_structure_identified=False,
    )
    names = taxonomy.vocabulary()["categories"]
    flat = dict(
        frame=state["frame"],
        size_semantics=state["size_semantics"],
        orientation_predicted=False,
        projection_camera=camera,
        excluded_new_categories=cue_contract.EXCLUDED,
        objects=[],
    )
    for i, row in enumerate(state["objects"]):
        cid = row["category_id"]["value"]
        flat["objects"].append(
            dict(
                id=row["track_id"],
                name=names.get(str(cid), "unmapped"),
                category_id=cid,
                category_valid=row["category_id"]["valid"],
                allowed_for_new=cid in cue_contract.ALLOWED,
                center_local_m=row["center_local_m"]["value"],
                size_aabb_local_m=row["size_aabb_local_m"]["value"],
                origin="observed" if i < observed_count else "inferred",
            )
        )
    invariants.frozen_observation(observed, state)
    return state, flat, audit
