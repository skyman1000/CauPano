"""Select open groups and complementary room groups against the same panorama geometry."""

from collections import Counter

import caupano.state.open_layout as open_layout
import caupano.state.open_plan as open_plan
import caupano.state.placement as placement
import caupano.state.program_relations as program_relations
import caupano.state.regional_profiles as regional_profiles

SEAT_TYPES = {"chair", "sofa", "seating", "stool"}


OPEN_PROMPT = (
    open_plan.PROMPT
    + """
An off-camera direction is unknown. Assign circulation only where an original cue and the opening's bearing
support it. If a route occupies part of an area, keep its approach clear and consider activities off to the side.
For a usable direction consider both a principal activity and any independent use or detail supported by the RGB.
Use the evidence IDs to distinguish the purposes. Several uses may share a region and a sparse region is valid.
The result should describe a coherent surrounding space, including areas away from the visible foreground.
"""
)


def same_role(a, b):
    return a == b or (a in SEAT_TYPES and b in SEAT_TYPES)


def already_served(pose, occupied):
    anchor = pose.placement.boxes[0]
    return any(
        same_role(anchor.category, peer.category)
        and abs(anchor.center[1] - peer.center[1]) < 0.95
        and regional_profiles.footprint_gap(anchor, peer) < 0.75
        for peer in occupied
    )


def regional_plan(engine, plan):
    assessments = {}
    for region in open_plan.REGIONS:
        assessment = plan["assessments"].get(
            region, dict(intent="uncertain", reason="No accepted regional assessment.")
        )
        support = engine.regional_policy[region]["route_support_ids"]
        if assessment["intent"] == "circulation" and not support:
            assessment = dict(
                assessment,
                intent="uncertain",
                prior_intent="circulation",
                interpretation="unlocated_route_hypothesis",
            )
        assessments[region] = assessment
    return dict(plan, assessments=assessments)


def overlaps_image(a, b):
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    smallest = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return width * height > 0.5 * smallest


def remaining_stair_support(engine, occupied):
    observed = {
        box.key
        for box in engine.fixed[: engine.prior_fixed]
        if box.category == "stairs" and box.key not in engine.topo["remote_object_ids"]
    }
    unmatched = []
    for cue in engine.current_visual["cues"]:
        if not (
            cue["kind"] == "stairs"
            or (
                cue["kind"] in {"opening", "walkway"}
                and program_relations.has(cue["description"], ("stairs", "stairway", "staircase"))
            )
        ):
            continue
        footprint = cue["image_xyxy"]
        if observed.intersection(cue["overlaps_observed_2d"]) or any(
            overlaps_image(footprint, image_box) for image_box in unmatched
        ):
            continue
        unmatched.append(footprint)
    # A cue already used to represent a stair should not create a second passage elsewhere.
    return max(0, len(observed) + len(unmatched) - sum(box.category == "stairs" for box in occupied))


def stair_count(pose):
    return sum(box.category == "stairs" for box in pose.placement.boxes)


def free_gain(geometry, pose, evidence, counts, labels):
    boxes = pose.placement.boxes
    novelty = len({box.category for box in boxes if not labels[box.category]})
    support = min(3, len(evidence["cue_ids"]) + len(evidence["observed_ids"]))
    return (
        open_layout.open_value(geometry, pose, evidence, counts, labels)
        + 0.14
        + 0.11 * min(2, novelty)
        + 0.028 * support
    )


def select(geometry, requests, stair_support):
    inventory = Counter(box.category for box in geometry.fixed)
    initial = regional_profiles.hidden_count(geometry)
    frontier = [(0.0, [], initial, inventory)]
    for key, evidence, candidates in requests:
        pool = list(frontier)
        for score, picks, counts, labels in frontier:
            existing_stairs = sum(stair_count(chosen) for _, chosen in picks)
            for pose in candidates:
                if stair_count(pose) + existing_stairs > stair_support:
                    continue
                if not open_layout.compatible(key, pose, picks):
                    continue
                open_group = key not in regional_profiles.ROLES
                if open_group:
                    if already_served(pose, [item.placement.boxes[0] for _, item in picks]):
                        continue
                    gain = free_gain(geometry, pose, evidence, counts, labels)
                else:
                    if already_served(
                        pose,
                        [
                            item.placement.boxes[0]
                            for name, item in picks
                            if name not in regional_profiles.ROLES
                        ],
                    ):
                        continue
                    gain = regional_profiles.marginal_value(geometry, key, evidence, pose, counts, labels)
                if gain > 0:
                    boxes = pose.placement.boxes
                    pool.append(
                        (
                            score + gain,
                            picks + [(key, pose)],
                            counts + Counter(placement.region(box, geometry.bounds) for box in boxes),
                            labels + Counter(box.category for box in boxes),
                        )
                    )
        frontier = sorted(pool, key=lambda row: row[0], reverse=True)[: regional_profiles.BEAM_WIDTH]
    return dict(frontier[0][1])


def complete(engine, plan):
    plan = regional_plan(engine, plan)
    profiles = regional_profiles.evidence_profiles(engine)
    geometry = regional_profiles.Geometry(engine, engine.regional_policy)
    geometry.transit = engine.transit
    geometry.intents = engine.intents
    occupied = [box for box in engine.fixed if box.key not in engine.topo["remote_object_ids"]]
    stair_support = remaining_stair_support(engine, occupied)
    open_rows = [
        (
            key,
            evidence,
            [
                pose
                for pose in options
                if not already_served(pose, occupied) and stair_count(pose) <= stair_support
            ],
        )
        for key, evidence, options in open_plan.requests(engine, plan)
    ]
    priors = open_layout.fallback_requests(geometry, profiles)
    requests = open_rows + priors
    picks = select(geometry, requests, stair_support)
    outcomes = []
    for index, (key, evidence, candidates) in enumerate(requests):
        open_group = key not in regional_profiles.ROLES
        outcome = dict(
            role=evidence["activity"] if open_group else key,
            source="local_rgb_activity_proposal" if open_group else "fixed_prior",
            evidence=evidence,
            feasible_by_region=dict(Counter(p.placement.sector for p in candidates)),
            status="no_joint_improvement" if candidates else "no_compatible_distinct_pose",
        )
        pose = picks.get(key)
        if pose is not None:
            group = pose.placement
            engine.placed.append(group)
            engine.fixed.extend(group.boxes)
            engine.proposed[group.sector] += 1
            if pose.access is not None:
                engine.reservations.append(pose.access)
            outcome.update(
                status="placed",
                region=group.sector,
                group=group.group["key"],
                option=index,
                categories=[box.category for box in group.boxes],
                scale=pose.scale,
            )
        outcomes.append(outcome)
    return dict(
        profiles=profiles,
        resolution=outcomes,
        assessments=plan["assessments"],
        region_policy=engine.regional_policy,
        opening_evidence=engine.openings,
        independent_stair_support_remaining=stair_support,
    )
