"""Propose scene-level functions and allocate them jointly around the camera."""

import math
from collections import Counter
from dataclasses import dataclass

import caupano.state.activity_program as activity_program
import caupano.state.affordances as affordances
import caupano.state.boxes as boxes_ops
import caupano.state.configurations as configurations
import caupano.state.core_layout as core_layout
import caupano.state.placement as placement
import caupano.state.program_relations as program_relations
import caupano.state.visible_fit as visible_fit

BEAM_WIDTH = 18


SOFT_EDGE = {"cabinet", "chest_of_drawers", "shelving", "counter", "picture", "mirror", "towel"}


CAN_USE_EDGE = SOFT_EDGE | {"seating", "chair", "stool", "plant", "table"}


NO_LOCAL_FURNISHINGS = ("corridor", "passage", "stairwell", "hallway", "threshold")


PANEL_CUES = (
    "information panel",
    "display panel",
    "exhibit label",
    "interpretive sign",
    "floor plan diagram",
    "notice board",
)


SHELF_CUES = ("shelf", "shelves", "bookshelf", "bookcase", "shelving", "books")


STORAGE_CUES = SHELF_CUES + ("cabinet", "sideboard", "display case", "wardrobe", "dresser", "cupboard")


F_PROMPT = (
    affordances.F_PROMPT
    + """
For each unseen angular region consider two separate questions: what activities could fit, and whether an
identifiable route or opening requires a central free lane there. A route takes up part of the area. Unseen
walls, no visible furniture, and ordinary room continuity are reasons for uncertainty, not proof of a route.
Keep actual narrow corridors, stairs, and door approaches open. Name original cues and explicitly mark
unseen roles as hypotheses. Consider the left, rear and right at the same time before deciding.
"""
)


C_PROMPT = (
    affordances.C_PROMPT
    + """
Plan distinct activities across the full off-view sweep. Consider room-appropriate floor-scale functions
such as resting, reading, personal storage, serving, washing, or displaying. Keep the most useful primary
groups, avoid clustering independent activities in one direction when other compatible space is available,
and leave circulation space between groups. A passage can include a compatible object along its edge.
"""
)


@dataclass(frozen=True)
class Role:
    labels: tuple
    variants: tuple
    value: float
    cues: tuple = ()
    motifs: tuple = ()


def option(category, motif="single", parts=(), band="outer"):
    return category, motif, parts, band


ROLES = {
    "conversation": Role(
        ("sofa", "seating"),
        (option("seating", "conversation", band="middle"),),
        1.06,
        motifs=("conversation", "media"),
    ),
    "quiet_reading": Role(
        ("chair", "seating"),
        (option("chair", "reading", band="middle"),),
        1.02,
        ("reading", "book", "books", "bookshelf", "bookcase"),
        ("reading", "work"),
    ),
    "secondary_seat": Role(
        ("chair", "seating", "sofa", "stool"),
        (option("chair", band="middle"), option("seating", band="middle")),
        0.81,
    ),
    "object_surface": Role(("table", "cabinet"), (option("table", band="middle"),), 0.84),
    "domestic_storage": Role(
        ("cabinet", "chest_of_drawers", "shelving"),
        (option("cabinet", "storage"), option("shelving", "storage")),
        0.94,
    ),
    "dressing": Role(
        ("chest_of_drawers", "cabinet", "shelving"),
        (option("chest_of_drawers", "storage"), option("cabinet", "storage")),
        1.02,
    ),
    "work": Role(
        ("table", "counter"),
        (option("table", "work", band="middle"),),
        1.06,
        ("desk", "working", "computer", "books", "work surface"),
        ("work",),
    ),
    "serving": Role(
        ("counter", "cabinet", "chest_of_drawers"),
        (option("cabinet", "storage"), option("counter", "preparation")),
        1.01,
    ),
    "preparation": Role(
        ("counter", "table"),
        (option("counter", "preparation"),),
        1.03,
        ("counter", "countertop", "kitchen island", "cooktop", "stove"),
        ("preparation",),
    ),
    "linen_storage": Role(
        ("cabinet", "shelving", "chest_of_drawers"),
        (option("cabinet", "storage"), option("shelving", "storage")),
        0.98,
    ),
    "wash_station": Role(
        ("sink",), (option("sink", "washing"),), 0.99, ("sink", "washbasin", "vanity"), ("washing",)
    ),
    "drying_station": Role(
        ("towel", "cabinet", "shelving"),
        (option("cabinet", "storage", (("towel", "on_top"),)),),
        0.98,
        ("towel", "towels", "washbasin", "bath", "bathtub", "sauna", "shower"),
    ),
    "entry_surface": Role(
        ("table", "cabinet", "shelving"), (option("cabinet", "entry"), option("table", "entry")), 0.87
    ),
    "entry_seat": Role(
        ("stool", "seating", "chair"),
        (option("stool", "entry"), option("seating")),
        0.87,
        ("shoes", "shoe rack", "coat rack", "bench", "foyer", "mudroom"),
    ),
    "exhibit": Role(
        ("picture", "board_panel", "shelving"),
        (option("picture", "display"), option("board_panel", "display")),
        0.98,
        ("painting", "artwork", "picture", "frame", "exhibit", "display panel", "medallions", "sculpture"),
    ),
    "exhibit_rest": Role(("chair", "seating", "stool"), (option("seating"), option("stool")), 0.85),
    "greenery": Role(
        ("plant",),
        (option("plant", band="outer"),),
        0.75,
        ("potted plant", "plant in a pot", "houseplant", "planter", "potted greenery"),
    ),
    "low_surface": Role(("table", "stool"), (option("table", band="middle"), option("stool")), 0.83),
}


PROFILES = {
    "living": (
        ("living", "lounge", "conversation", "sitting room"),
        ("seating", "display", "storage"),
        ("sofa", "seating", "chair", "table", "fireplace"),
        (
            "conversation",
            "quiet_reading",
            "secondary_seat",
            "object_surface",
            "domestic_storage",
            "exhibit",
            "greenery",
        ),
    ),
    "bedroom": (
        ("bedroom", "sleeping", "guest room"),
        ("sleeping", "storage"),
        ("bed", "chest_of_drawers"),
        ("dressing", "quiet_reading", "secondary_seat", "object_surface"),
    ),
    "study": (
        ("office", "study", "reading nook", "reading room", "workplace"),
        ("books", "work_surface", "seating"),
        ("chair", "table", "shelving"),
        ("work", "quiet_reading", "domestic_storage", "secondary_seat"),
    ),
    "kitchen": (
        ("kitchen", "cooking", "preparation"),
        ("cooking", "work_surface"),
        ("counter", "appliances"),
        ("preparation", "domestic_storage", "serving"),
    ),
    "dining": (
        ("dining", "banquet", "breakfast room"),
        ("dining", "seating"),
        ("table", "chair"),
        ("serving", "domestic_storage", "secondary_seat", "exhibit"),
    ),
    "bath": (
        ("bathroom", "washroom", "bathing"),
        ("washing", "drying"),
        ("sink", "bathtub", "shower", "toilet", "towel"),
        ("linen_storage", "wash_station", "drying_station"),
    ),
    "sauna": (("sauna",), ("seating", "drying"), ("seating", "towel"), ("secondary_seat", "drying_station")),
    "exhibit": (
        ("display", "gallery", "chapel", "exhibit", "museum"),
        ("display", "seating", "storage"),
        ("picture", "board_panel", "chair", "seating"),
        ("exhibit", "exhibit_rest", "domestic_storage"),
    ),
    "entry": (
        ("entry", "entryway", "foyer", "mudroom"),
        ("opening", "storage", "seating"),
        ("door", "cabinet", "stool"),
        ("entry_surface", "entry_seat", "greenery"),
    ),
    "exercise": (
        ("gym", "exercise", "fitness"),
        ("exercise",),
        ("gym_equipment",),
        ("domestic_storage", "exhibit_rest"),
    ),
    "storage": (
        ("storage", "closet", "wardrobe"),
        ("storage",),
        ("cabinet", "shelving", "chest_of_drawers"),
        ("domestic_storage", "low_surface"),
    ),
    "nook": (
        ("attic nook", "alcove", "window nook"),
        ("seating",),
        ("chair", "seating"),
        ("low_surface", "secondary_seat"),
    ),
}


ROLE_CONFLICTS = (
    {"domestic_storage", "dressing", "linen_storage", "drying_station", "entry_surface", "serving"},
    {"secondary_seat", "exhibit_rest", "entry_seat", "conversation", "quiet_reading"},
    {"object_surface", "low_surface", "entry_surface", "preparation"},
)


def evidence_profiles(engine):
    f = engine.room
    if f["cue_quality"] == "architectural_only" or program_relations.has(
        f["scene_use"], NO_LOCAL_FURNISHINGS
    ):
        return {}
    local = engine.current_visual["cues"]
    observed = {
        box.key: box.category
        for box in engine.fixed[: engine.prior_fixed]
        if box.key not in engine.topo["remote_object_ids"]
    }
    result = {}
    for name, (titles, kinds, labels, _) in PROFILES.items():
        if not program_relations.has(f["scene_use"], titles):
            continue
        visual = [
            cue["id"]
            for cue in local
            if cue["kind"] in kinds
            and (
                name != "exercise"
                or (
                    cue["scope"] == "camera_level"
                    and program_relations.has(
                        cue["description"],
                        (
                            "exercise machine",
                            "weights",
                            "treadmill",
                            "gym equipment",
                            "exercise bike",
                            "rower",
                        ),
                    )
                )
            )
        ]
        objects = [key for key, label in observed.items() if label in labels]
        if visual or objects:
            result[name] = dict(visual_cue_ids=visual, observed_ids=objects)
    return result


class Geometry:
    """Use the original engine's camera and occupancy with a separate regional search policy."""

    def __init__(self, engine, policy):
        self.engine = engine
        self.policy = policy
        self.intents = {
            name: ("clear" if rule["mode"] == "blocked" else "furnished") for name, rule in policy.items()
        }
        self.transit = [
            (boxes_ops.bearing(visible_fit.heading(engine, name)), 0.86, 0.94 * engine.radius)
            for name, rule in policy.items()
            if rule["mode"] == "route_edges"
        ]
        self.floor = engine.calibration["camera_y_floor_proxy_m"]

    def __getattr__(self, attr):
        return getattr(self.engine, attr)

    def eligible(self, box, fixed):
        region = placement.region(box, self.bounds)
        if region is None:
            return False
        rule = self.policy[region]["mode"]
        radius = math.hypot(box.center[0], box.center[2])
        if rule == "route_edges" and (box.category not in CAN_USE_EDGE or radius < 0.68 * self.radius):
            return False
        if not core_layout.eligible(self, box, fixed):
            return False
        return not any(intersects(box, peer) for peer in fixed)


def intersects(a, b, tolerance=0.025):
    return all((a.size[k] + b.size[k]) / 2 - abs(a.center[k] - b.center[k]) > tolerance for k in (0, 1, 2))


def footprint_gap(a, b):
    return math.hypot(
        *(max(0.0, abs(a.center[k] - b.center[k]) - (a.size[k] + b.size[k]) / 2) for k in (0, 2))
    )


def support_cues(engine, signals):
    return [
        cue["id"]
        for cue in engine.current_visual["cues"]
        if program_relations.has(cue["description"], signals)
    ]


def uncovered_roles(engine, profiles):
    table = {}
    for profile, source in profiles.items():
        for name in PROFILES[profile][3]:
            role = ROLES[name]
            specific = support_cues(engine, role.cues)
            if role.cues and not specific:
                continue
            if profile == "exhibit" and name == "domestic_storage" and not support_cues(engine, STORAGE_CUES):
                continue
            if role.motifs and any(row.group["motif"] in role.motifs for row in engine.placed):
                continue
            if name == "wash_station" and (
                engine.local_counts["sink"]
                or any(box.category == "sink" for group in engine.placed for box in group.boxes)
            ):
                continue
            if name == "conversation" and engine.local_counts["sofa"] and engine.local_counts["table"]:
                continue
            table.setdefault(name, dict(profile=profile, profile_evidence=source, visual_cue_ids=specific))
    return table


def role_overlap(anchor, bank, role, foreign):
    return any(
        peer.key not in foreign
        and peer.category in role.labels
        and abs(peer.center[1] - anchor.center[1]) < 1.05
        and footprint_gap(anchor, peer) < 0.82
        for peer in bank
    )


def room_variants(engine, name, profile):
    shelf_supported = bool(support_cues(engine, SHELF_CUES)) or bool(engine.local_counts["shelving"])
    panel_supported = bool(support_cues(engine, PANEL_CUES)) or bool(engine.local_counts["board_panel"])
    for variant in ROLES[name].variants:
        category = variant[0]
        if category == "board_panel" and not panel_supported:
            continue
        if (
            category == "shelving"
            and profile in ("living", "kitchen", "dining", "exhibit")
            and not shelf_supported
        ):
            continue
        if profile == "sauna" and name == "secondary_seat" and category != "seating":
            continue
        yield variant


def candidates_for_role(geometry, name, evidence):
    role = ROLES[name]
    candidates = []
    for region, rule in geometry.policy.items():
        mode = rule["mode"]
        if mode == "blocked" or (
            mode == "route_edges" and name in {"conversation", "quiet_reading", "work", "wash_station"}
        ):
            continue
        claims = geometry.room["direction_activities"][region]
        declared = any(
            (item["role"] in ("reading", "working") and name in ("quiet_reading", "work"))
            or (item["role"] == "storage" and name in ("domestic_storage", "dressing", "linen_storage"))
            or (item["role"] == "serving" and name == "serving")
            for item in claims
        )
        prefer = {"furnished": 0.0, "uncertain": 0.10, "route_edges": 0.21}[mode] - (
            0.12 if declared else 0.0
        )
        directions = dict(geometry.room["directions"])
        directions[region] = dict(directions[region], intent="furnished")
        branch = dict(directions=directions)
        for i, (category, motif, parts, band) in enumerate(
            room_variants(geometry, name, evidence["profile"])
        ):
            if core_layout.nonlocal_category(geometry, category):
                continue
            raw = dict(
                anchor=category,
                motif=motif,
                companions=[dict(category=c, relation=r) for c, r in parts],
                range=band,
                reason=f"Complementary {name.replace('_', ' ')} in the {evidence['profile']} area.",
            )
            group = activity_program.content(
                dict(directions={region: [raw]}), branch, prefix=f"global_{name}_{i}"
            )["sectors"][region][0]
            group.update(activity=name)
            for member in group["companions"]:
                if member["origin"] == "model":
                    member["origin"] = "global_role_companion"
            poses = core_layout.placement_options(geometry, region, group, prefer)
            for pose in poses:
                anchor = pose.placement.boxes[0]
                if parts and any(
                    index not in pose.placement.indices
                    for index, part in enumerate(group["companions"])
                    if part["origin"] == "global_role_companion"
                ):
                    continue
                if name in ("low_surface", "object_surface") and anchor.category == "table":
                    # These surfaces are side tables. Preserve floor contact when using the smaller template.
                    anchor.size = boxes_ops.shape("table", "beside")
                    anchor.center[1] = geometry.floor + anchor.size[1] / 2
                    if not geometry.eligible(anchor, geometry.fixed):
                        continue
                if role_overlap(anchor, geometry.fixed, role, geometry.topo["remote_object_ids"]):
                    continue
                candidates.append(pose)
    return sorted(candidates, key=lambda pose: pose.cost)


def opposite_clearance(pose, boxes):
    if pose.access is not None and any(configurations.footprint_near(pose.access, box) for box in boxes):
        return False
    return not any(intersects(box, peer) for box in pose.placement.boxes for peer in boxes)


def compatible(name, pose, picks):
    for other, placed in picks:
        if not opposite_clearance(pose, placed.placement.boxes) or not opposite_clearance(
            placed, pose.placement.boxes
        ):
            return False
        anchor, peer = pose.placement.boxes[0], placed.placement.boxes[0]
        if (
            peer.category in ROLES[name].labels or any({name, other} <= family for family in ROLE_CONFLICTS)
        ) and footprint_gap(anchor, peer) < 1.05:
            return False
    return True


def hidden_count(engine):
    return Counter(placement.region(box, engine.bounds) for group in engine.placed for box in group.boxes)


def marginal_value(geometry, name, evidence, pose, occupancy, labels):
    boxes = pose.placement.boxes
    anchor = boxes[0]
    region = pose.placement.sector
    mode = geometry.policy[region]["mode"]
    used = occupancy[region]
    sector_area = (
        math.radians(geometry.bounds[region][1] - geometry.bounds[region][0]) * geometry.radius**2 / 2
    )
    area_share = sum(box.size[0] * box.size[2] for box in boxes) / sector_area
    angular_coverage = 0.33 / (1 + used) if mode != "route_edges" else 0.18 / (1 + used)
    type_cost = min(0.32, 0.095 * labels[anchor.category])
    density_cost = 0.053 * used + 0.43 * area_share
    evidence_value = 0.12 if evidence["visual_cue_ids"] else 0.0
    return (
        ROLES[name].value + evidence_value + angular_coverage - (0.62 + pose.cost + type_cost + density_cost)
    )
