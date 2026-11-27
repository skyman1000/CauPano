"""Evidence-preserving abduction, semantic deficit checks and executable closure."""

import re
from copy import deepcopy

import caupano.state.activity_program as activity_program
import caupano.state.core_program as core_program
from caupano.state import json_schema

KIND = "functional_evidence_closure_panorama_v6_8"


F_SCHEMA = deepcopy(core_program.F_SCHEMA)
ROLE = json_schema.obj(
    dict(role=dict(enum=list(core_program.ROLES)), cue=json_schema.S, reason=json_schema.S)
)
properties = F_SCHEMA["properties"]
cue_quality = properties.pop("cue_quality")
properties["direction_activities"] = json_schema.obj(
    {name: json_schema.arr(ROLE) for name in activity_program.SECTORS}
)
properties["cue_quality"] = cue_quality


F_PROMPT = (
    core_program.F_PROMPT.replace(
        "and a cue_index into visual_basis (zero-based) or -1 for a contextual assumption.",
        'and copy the exact short cue phrase from visual_basis; use "context_assumption" when none applies.',
    )
    + """
Classify the actual pictured room before proposing an unseen use. A bench or staircase is not exercise equipment.
A dresser or mirror alone does not show plumbing. Distinguish a sauna bench from a bathtub. State a specific
activity for each furnished region, such as reading, storage, grooming, or dining, including plausible rear
uses when the room evidence supports them. Use plausible hypotheses for sides and rear, with no claims
those regions are visible. Never cite numeric IDs as cues."""
)


C_PROMPT = (
    core_program.C_PROMPT
    + """
Use a full activity group for a plausible separate use before optional decor. Keep ordinary room fixtures distinct:
avoid duplicating an ordinary bath or bed across hidden sectors without evidence for multiple stations. An
architectural threshold can have very little furniture. A furnished room may continue behind the camera if
the activity and layout allow it. Do not infer a new floor or room for that purpose."""
)


ROLE_SIGNALS = {
    "reading": ("book", "books", "bookshelf", "bookcase", "reading", "desk"),
    "working": ("desk", "computer", "monitor", "workbench", "office"),
    "storage": ("shelf", "shelves", "shelving", "cabinet", "dresser", "wardrobe", "armoire", "bookshelf"),
    "conversation": ("sofa", "couch", "armchair", "settee", "seating"),
    "seating": ("bench", "sofa", "couch", "chair", "armchair", "stool", "seating", "settee"),
    "grooming": ("sink", "vanity", "washbasin", "basin", "bathtub", "shower"),
    "drying": ("towel", "shower", "bathtub", "bath"),
    "sanitation": ("toilet", "lavatory"),
    "bathing": ("bathtub", "tub", "shower"),
    "exercise": (
        "exercise machine",
        "gym equipment",
        "treadmill",
        "rowing machine",
        "exercise bike",
        "weights",
    ),
    "sleeping": ("bed", "bedframe", "headboard"),
    "preparation": ("counter", "countertop", "stove", "oven", "cooktop", "kitchen island"),
    "dining": ("dining table", "dining chairs", "dining"),
    "serving": ("sideboard", "buffet", "dining table", "dining chairs"),
    "task_light": ("desk", "lamp", "task lighting", "nightstand", "sconce"),
    "display": ("picture", "artwork", "painting", "display case", "gallery"),
    "entry": ("door", "doorway", "entrance"),
}


ZONE_USES = {
    "reading": ("reading", "study"),
    "working": ("working", "work", "desk", "office"),
    "storage": ("storage", "shelving", "bookshelf"),
    "seating": ("seating", "sitting", "relaxation"),
    "conversation": ("conversation", "lounge"),
    "grooming": ("grooming", "vanity", "washing"),
    "drying": ("drying",),
    "bathing": ("bathing", "shower"),
    "sanitation": ("sanitation", "toilet"),
    "exercise": ("exercise", "workout"),
    "sleeping": ("sleeping", "bed"),
    "preparation": ("preparation", "cooking"),
    "dining": ("dining",),
    "serving": ("serving", "sideboard"),
    "task_light": ("task light",),
    "display": ("display", "exhibit"),
    "entry": ("entry", "entrance"),
}


def normalized(text):
    return re.sub(r"[^\w ]+", " ", text.lower().replace("_", " ")).strip()


def has(text, names):
    clean = normalized(text)
    return any(re.search(r"\b" + re.escape(name) + r"\b", clean) for name in names)


def functional(value):
    if not isinstance(value, dict):
        raise ValueError("Expected a functional-program object")
    # The regional program is essential. Optional activities and references can fail independently.
    f = activity_program.functional(
        {key: item for key, item in value.items() if key in activity_program.F_SCHEMA["properties"]}
    )
    notes = []
    quality = value.get("cue_quality")
    if quality not in ("informative", "limited", "architectural_only"):
        quality = "limited"
    activities = {sector: [] for sector in activity_program.SECTORS}
    raw = value.get("direction_activities", {})
    cues = {normalized(text): text for text in f["visual_basis"]}
    for sector in activities:
        rows = raw.get(sector, []) if isinstance(raw, dict) else []
        if not isinstance(rows, list):
            notes.append(dict(region=sector, reason="malformed_optional_activities"))
            continue
        seen = set()
        for item in rows:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("role"), str)
                or item["role"] not in core_program.ROLES
                or not isinstance(item.get("reason"), str)
                or not item["reason"].strip()
            ):
                notes.append(dict(region=sector, reason="unsupported_optional_activity"))
                continue
            if item["role"] in seen:
                continue
            seen.add(item["role"])
            cue = item.get("cue")
            matched = cues.get(normalized(cue)) if isinstance(cue, str) else None
            if ("cue_index" in item or cue not in (None, "context_assumption")) and matched is None:
                notes.append(
                    dict(
                        region=sector,
                        role=item["role"],
                        reason="cue_reference_unverified",
                        supplied=item.get("cue_index", cue),
                    )
                )
            activities[sector].append(dict(role=item["role"], cue=matched, reason=item["reason"]))
    return dict(f, cue_quality=quality, direction_activities=activities), notes
