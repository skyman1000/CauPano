"""Fresh, backend-independent RGB -> 2D inventory contract."""

import math

import caupano.observation.categories as observation_categories
import caupano.observation.graph as graph_ops
import caupano.observation.text as text_ops
import caupano.state.schema as schema
from caupano.io import RESOURCES

PROMPT = (
    "Inspect this partial indoor RGB photograph. Return the VISIBLE object instances, not unseen surroundings. "
    "Include furniture and identifiable everyday belongings/decor. Treat each separate instance separately; "
    "do not list an object again under its part, synonym or another overlapping label. Do not add floor/wall/ceiling surfaces. "
    'Return ONE JSON object {"objects":[{"name":"specific noun","category":"ordinary English noun",'
    '"bbox_1000":[x1,y1,x2,y2],"on_floor":true}],"evidence_description":"joint description of visible objects and their relationships"}. '
    "bbox_1000 uses the VISIBLE image rectangle normalized to 0..1000, x right/y down, not pixel coordinates. "
    "0<=x1<x2<=1000 and 0<=y1<y2<=1000. Partly cropped objects get only the visible extent. "
    "on_floor means the whole object rests directly on the floor, excluding table/shelf-supported objects. "
    "No 3D coordinates, hidden objects, room redesign or claims about objects absent outside the photograph. "
    "Use 0..64 records as a computation limit, without a target count. No restricted Adapter vocabulary."
)


def answer(value):
    rows = value.get("objects")
    if not isinstance(rows, list) or len(rows) > 64:
        raise ValueError("objects must contain 0..64 records")
    result = []
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            raise ValueError(f"objects[{i}] must be an object")
        b = r.get("bbox_1000")
        if (
            not isinstance(b, list)
            or len(b) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in b)
            or not 0 <= b[0] < b[2] <= 1000
            or not 0 <= b[1] < b[3] <= 1000
        ):
            raise ValueError(f"objects[{i}].bbox_1000 requires four ordered finite numbers in [0,1000]")
        if type(r.get("on_floor")) is not bool:
            raise ValueError(f"objects[{i}].on_floor must be boolean")
        result.append(
            dict(
                name=text_ops.text(r.get("name"), "name"),
                category=text_ops.text(r.get("category"), "category"),
                bbox_1000=b,
                on_floor=r["on_floor"],
            )
        )
    return dict(
        objects=result,
        evidence_description=text_ops.text(value.get("evidence_description"), "evidence_description"),
    )


def state_from_answer(value, experiment, backend):
    vocab = schema.read(RESOURCES / "vocabulary.json")
    objects = []
    mapping = []
    for i, r in enumerate(value["objects"]):
        raw = r["category"]
        cid = None
        audit = None
        try:
            canonical, audit = observation_categories.category(raw)
            cid = next(k for k, v in graph_ops.CANONICAL_CATEGORIES.items() if v == canonical)
        except ValueError as exc:
            audit = dict(unmapped_reason=str(exc), object_preserved=True)
        oid = f"obs_{i:03d}"
        objects.append(
            dict(
                track_id=oid,
                category_id=schema.field(cid, "noun_category_bridge", reason="unmapped_raw_label"),
                raw_category=raw,
                description=r["name"],
                center_local_m=schema.field(None, reason="not_predicted_yet"),
                size_aabb_local_m=schema.field(None, reason="not_predicted_yet"),
                bbox2d_visible_xyxy_norm=schema.field(
                    [v / 1000 for v in r["bbox_1000"]], "model_prediction", "2d_grounding"
                ),
                in_primary_room=schema.field(None, reason="room_membership_not_inferred"),
                local_evidence="visible",
            )
        )
        mapping.append(dict(id=oid, raw_label=raw, category_id=cid, mapping=audit))
    state = graph_ops.graph(
        experiment["id"], "validation", "observed", objects, vocab["category_mapping_sha256"]
    )
    state.update(observer=backend + "_fresh_2d", scene_gt_used=False)
    return schema.validate_graph(state), mapping
