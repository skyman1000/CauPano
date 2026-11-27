"""Functional opportunity hypotheses and a compact, typed completion protocol."""

from copy import deepcopy

import caupano.state.activity_program as activity_program
from caupano.state import categories

KIND = "functional_opportunity_panorama_v6_7"


ROLES = {
    "grooming": (("sink", "washing", (), "outer"),),
    "drying": (("towel", "single", (), "outer"),),
    "sanitation": (("toilet", "single", (), "outer"),),
    "bathing": (("shower", "single", (), "outer"), ("bathtub", "single", (), "outer")),
    "storage": (
        ("cabinet", "storage", (), "outer"),
        ("shelving", "storage", (), "outer"),
        ("chest_of_drawers", "storage", (), "outer"),
    ),
    "preparation": (
        ("counter", "preparation", (), "outer"),
        ("counter", "preparation", (("appliances", "on_top"),), "outer"),
    ),
    "serving": (("cabinet", "storage", (), "outer"), ("table", "single", (), "outer")),
    "working": (("table", "work", (("lighting", "on_top"),), "middle"), ("table", "work", (), "middle")),
    "reading": (("chair", "reading", (), "middle"),),
    "seating": (
        ("chair", "single", (), "middle"),
        ("seating", "single", (), "middle"),
        ("stool", "single", (), "outer"),
    ),
    "conversation": (("sofa", "conversation", (), "middle"), ("seating", "conversation", (), "middle")),
    "dining": (("table", "dining", (), "middle"),),
    "sleeping": (("bed", "sleeping", (), "middle"),),
    "exercise": (("gym_equipment", "exercise", (), "middle"),),
    "task_light": (("lighting", "single", (), "outer"),),
    "display": (
        ("picture", "display", (), "outer"),
        ("cabinet", "display", (), "outer"),
        ("shelving", "display", (), "outer"),
    ),
    "entry": (("door", "access", (), "outer"), ("mirror", "single", (), "outer")),
}


F_SCHEMA = deepcopy(activity_program.F_SCHEMA)
F_SCHEMA["properties"]["cue_quality"] = dict(enum=["informative", "limited", "architectural_only"])


C_SCHEMA = deepcopy(activity_program.C_SCHEMA)
for sector in activity_program.SECTORS:
    group = C_SCHEMA["properties"]["directions"]["properties"][sector]["items"]
    group["properties"]["companions"]["items"] = categories.PART


F_PROMPT = (
    activity_program.F_PROMPT
    + """
The crop is ALWAYS front (0 degrees), even if it looks like it faces an entrance. Do not attribute a visible item
to rear or claim that an unseen sector is directly observed. Explain how original visual cues constrain the
same connected space. An empty object list can indicate weak detector coverage. Still inspect the RGB for
fixtures, floor, architectural cues, and objects. Separate furnished environments with missing detections from a
bare passage. Give cue_quality and direction_activities keyed by region. Activities are optional distinct needs in
addition to the main use (e.g. grooming, drying and storage); [] is appropriate where unsupported.
For each use a permitted role and a cue_index into visual_basis (zero-based) or -1 for a contextual assumption.
Use clear only for a reason specific to that sector. Do not put ordinary furniture in a circulation lane."""
)


C_PROMPT = (
    activity_program.C_PROMPT
    + """
For every group use exact permitted category labels, e.g. sink for a genuine washbasin and counter for a
countertop. Do not use a brand, material + furniture name, or an unsupported physical item. Each companion
has only category and relation; groups are never nested. Consider intended activities together with the ORIGINAL
front image, in particular what already exists there versus what distinct use is plausible in the unobserved space.
A missing category need not invalidate another activity in the region. For a furnished direction with independent
functions, provide distinct groups if appropriate. Clear and passage can stay sparse."""
)
