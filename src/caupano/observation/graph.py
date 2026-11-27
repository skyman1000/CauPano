"""Small geometry/JSON helpers shared by the two manual inference commands."""

import json
import re

import caupano.state.schema as schema

CATEGORY_GROUPS = {
    3: "chair armchair chinese_chair dining_chair dressing_chair lounge_chair",
    4: "door glass_panel_door lite_door louver_door panel_door",
    5: "table coffee_table console_table corner_side_table desk dining_table dressing_table round_end_table side_table",
    6: "picture wall_art",
    7: "cabinet children_cabinet kitchen_cabinet wardrobe wine_cabinet",
    8: "cushion",
    9: "window",
    10: "sofa chaise_longue_sofa l_shaped_sofa lazy_sofa loveseat_sofa multi_seat_sofa",
    11: "bed kids_bed",
    12: "curtain",
    13: "chest_of_drawers nightstand",
    14: "plant large_plant_container plant_container",
    15: "sink standing_sink",
    16: "stairs",
    18: "toilet",
    19: "stool",
    20: "towel",
    21: "mirror",
    22: "tv_monitor tv monitor",
    23: "shower",
    24: "column",
    25: "bathtub",
    26: "counter kitchen_space",
    27: "fireplace",
    28: "lighting ceiling_lamp desk_lamp floor_lamp pendant_lamp",
    29: "beam",
    30: "railing",
    31: "shelving bookshelf cell_shelf large_shelf shelf",
    32: "blinds",
    33: "gym_equipment",
    34: "seating",
    35: "board_panel",
    36: "furniture tv_stand",
    37: "appliances beverage_fridge dishwasher microwave oven",
    38: "clothes",
    39: "objects balloon book book_column book_stack bottle bowl box can chopsticks clutter cup decoration food_bag food_box fork fruit_container hardware jar knife nature_shelf_trinkets pan plate pot spoon trashcan vase wineglass",
    40: "misc",
}


CANONICAL_CATEGORIES = {cid: names.split()[0] for cid, names in CATEGORY_GROUPS.items()}


def parse_json(text):
    value = text.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
        if value.endswith("```"):
            value = value[:-3].strip()
    return json.loads(value)


def graph(sample_id, split, scope, objects, vocabulary_hash):
    return dict(
        schema_version=schema.SCHEMA,
        frame=schema.FRAME,
        id=sample_id,
        split=split,
        stage="prediction",
        scope=scope,
        vocabulary_sha256=vocabulary_hash,
        objects=objects,
        relations=[],
        ready_for_training=False,
    )
