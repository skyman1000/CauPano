"""Assemble resolved AABBs, freeze observed objects and audit projected geometry."""

from copy import deepcopy

import caupano.observation.taxonomy as taxonomy
import caupano.state.angle as angle
import caupano.state.invariants as invariants
import caupano.state.schema as schema

EXCLUDED = {36: "furniture", 39: "objects", 40: "misc"}


ALLOWED = sorted(schema.ELIGIBLE - set(EXCLUDED))


def classes():
    return {k: v for k, v in taxonomy.vocabulary()["categories"].items() if int(k) in ALLOWED}


def compile_world(observed, config, hfov, image_size):
    state = deepcopy(observed)
    state.update(scope="full", schema_version=schema.SCHEMA)
    labels = classes()
    for o in config["objects"]:
        oid = o["id"]
        center = list(o["center_m"])
        size = o["size_m"]
        label = labels[str(o["category_id"])]
        result = dict(
            track_id=oid,
            raw_category=label,
            description=label,
            object_type=label,
            dataset_category_label=label,
            category_id=schema.field(o["category_id"], "pinned_non_generic_training_category"),
            center_local_m=schema.field(center, "functional_camera_AABB_layout"),
            size_aabb_local_m=schema.field(list(size), "direct_camera_axis_full_size"),
            bbox2d_visible_xyxy_norm=schema.field(None, reason="inferred_instance_without_registered_2D_box"),
            in_primary_room=schema.field(None, reason="unknown_room_boundary"),
            local_evidence="unobserved",
            functional_group_id=o["group_ref"],
            functional_role=o["role"],
        )
        state["objects"].append(result)
    invariants.frozen_observation(observed, state)
    new = state["objects"][len(observed["objects"]) :]
    duplicates = []
    coincident = []
    for i, a in enumerate(new):
        for b in new[i + 1 :]:
            if a["center_local_m"]["value"] == b["center_local_m"]["value"]:
                coincident.append(dict(a=a["track_id"], b=b["track_id"]))
                if (a["category_id"]["value"], a["size_aabb_local_m"]["value"]) == (
                    b["category_id"]["value"],
                    b["size_aabb_local_m"]["value"],
                ):
                    duplicates.append(
                        dict(
                            a=a["track_id"],
                            b=b["track_id"],
                            reason="equal class/center/size; review physical identity",
                        )
                    )
    return state, dict(
        observed_preserved=True,
        new_categories_valid=True,
        orientation_predicted=False,
        functional_memberships=deepcopy(config["groups"]),
        compiled_relations=[],
        unresolved_relations=[],
        exact_record_candidates=duplicates,
        coincident_centers=coincident,
        geometry_advisory=angle.review(observed, new, hfov, image_size),
        objects_removed_by_geometry=[],
        excluded_new_categories=EXCLUDED,
        generic_observed_ids_preserved=[
            o["track_id"] for o in observed["objects"] if o["category_id"]["value"] in EXCLUDED
        ],
        gravity_verified=False,
        floor_verified=False,
        physical_validity_verified=False,
        semantics_verified=False,
    )
