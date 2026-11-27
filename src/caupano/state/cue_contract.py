"""One typed-category camera-AABB world, functional membership and explicit hosts.

The final review replaces a configuration by stable identity, never appends a
restated inventory. Evidence O remains immutable; imagined contents are hypotheses."""

from copy import deepcopy

import caupano.observation.taxonomy as taxonomy
import caupano.state.angle as angle
import caupano.state.invariants as invariants
import caupano.state.json_schema as json_schema
import caupano.state.schema as schema

EXCLUDED = {36: "furniture", 39: "objects", 40: "misc"}


ALLOWED = sorted(schema.ELIGIBLE - set(EXCLUDED))


V3 = dict(type="array", items=json_schema.N, minItems=3, maxItems=3)


SIZE = dict(type="array", items=dict(type="number", exclusiveMinimum=0), minItems=3, maxItems=3)


PLACEMENT = dict(
    oneOf=[
        json_schema.obj(dict(mode=dict(const="center"), center_m=V3)),
        json_schema.obj(dict(mode=dict(const="offset"), parent_ref=json_schema.S, offset_m=V3)),
        json_schema.obj(
            dict(mode=dict(const="on_top"), parent_ref=json_schema.S, offset_xz_m=json_schema.V2)
        ),
    ]
)


GROUP = json_schema.obj(
    dict(
        key=json_schema.S,
        activity=json_schema.S,
        reason=json_schema.S,
        function_ref=dict(type=["integer", "null"], minimum=0),
        members=json_schema.arr(json_schema.obj(dict(ref=json_schema.S, role=json_schema.S))),
    )
)


def classes():
    return {k: v for k, v in taxonomy.vocabulary()["categories"].items() if int(k) in ALLOWED}


def compile_world(observed, config, hfov, image_size):
    state = deepcopy(observed)
    state["scope"] = "full"
    obs = {o["track_id"]: o for o in observed["objects"]}
    specs = {o["id"]: o for o in config["objects"]}
    resolved = {}
    relations = []

    def place(oid):
        if oid in obs:
            return obs[oid]
        if oid in resolved:
            return resolved[oid]
        o = specs[oid]
        p = o["placement"]
        size = o["size_m"]
        if p["mode"] == "center":
            center = list(p["center_m"])
        else:
            host = place(p["parent_ref"])
            hc = host["center_local_m"]["value"]
            hs = host["size_aabb_local_m"]["value"]
            if p["mode"] == "offset":
                center = [hc[k] + p["offset_m"][k] for k in range(3)]
                relations.append(
                    dict(type="offset", a=oid, b=p["parent_ref"], offset_m=p["offset_m"], satisfied=True)
                )
            else:
                dx, dz = p["offset_xz_m"]
                center = [hc[0] + dx, hc[1] + (hs[1] + size[1]) / 2, hc[2] + dz]
                contact = all(abs(center[k] - hc[k]) < (size[k] + hs[k]) / 2 for k in (0, 2))
                relations.append(
                    dict(
                        type="on_top",
                        a=oid,
                        b=p["parent_ref"],
                        vertical_gap_m=center[1] - size[1] / 2 - hc[1] - hs[1] / 2,
                        xz_contact_proxy=contact,
                        satisfied=contact,
                        interpretation="camera-Y AABB top approximation",
                    )
                )
        label = classes()[str(o["category_id"])]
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
        resolved[oid] = result
        return result

    for oid in specs:
        place(oid)
    state["objects"].extend(resolved[o["id"]] for o in config["objects"])
    invariants.frozen_observation(observed, state)
    schema.validate_graph(state)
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
        compiled_relations=relations,
        unresolved_relations=[r for r in relations if not r["satisfied"]],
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
