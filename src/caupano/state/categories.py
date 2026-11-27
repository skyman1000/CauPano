"""Global functional hypotheses and a small, explicit furniture composition grammar."""

import caupano.state.json_schema as json_schema
import caupano.state.world_contract as world_contract

KIND = "functional_surround_layout_v6_5"


SECTORS = ("right", "rear", "left")


RANGES = ("inner", "middle", "outer")


RELATIONS = ("beside", "around", "across", "on_top", "above")


MOTIFS = {
    "conversation": (("sofa", "chair", "seating"), (("table", "beside"),)),
    "dining": (("table", "counter"), (("chair", "around"), ("chair", "around"))),
    "reading": (("chair", "sofa", "seating"), (("lighting", "beside"),)),
    "work": (("table", "counter"), (("chair", "around"),)),
    "sleeping": (("bed",), (("table", "beside"),)),
    "media": (("tv_monitor",), (("seating", "across"),)),
    "storage": (("cabinet", "shelving", "chest_of_drawers"), ()),
    "display": (("cabinet", "shelving", "table", "picture", "plant"), ()),
    "entry": (("cabinet", "shelving", "stool", "chair", "table"), ()),
    "preparation": (("counter", "cabinet", "table"), ()),
    "washing": (("sink", "counter"), (("mirror", "above"),)),
    "single": (tuple(world_contract.LABEL_TO_ID), ()),
}


F_ZONE = json_schema.obj(
    dict(use=json_schema.S, intent=dict(enum=["furnished", "open", "uncertain"]), reason=json_schema.S)
)


F_SCHEMA = json_schema.obj(
    dict(
        scene_use=json_schema.S,
        visual_basis=json_schema.arr(json_schema.S),
        assumptions=json_schema.arr(json_schema.S),
        scale=dict(enum=["compact", "standard", "spacious"]),
        directions=json_schema.obj({name: F_ZONE for name in SECTORS}),
    )
)


PART = json_schema.obj(dict(category=json_schema.S, relation=dict(enum=list(RELATIONS))))


VISIBLE = json_schema.obj(
    dict(
        category=json_schema.S,
        bbox_xyxy_norm=dict(
            type="array", items=dict(type="number", minimum=0, maximum=1), minItems=4, maxItems=4
        ),
        cue=json_schema.S,
    )
)


C_ENVELOPE = dict(type="object", properties=dict(directions=dict(type="object")), required=["directions"])


def sector_bounds(hfov):
    """Signed bearing, with rear represented as one unwrapped interval around 180°."""
    side = (360 - hfov) / 3
    return {name: [hfov / 2 + i * side, hfov / 2 + (i + 1) * side] for i, name in enumerate(SECTORS)}
