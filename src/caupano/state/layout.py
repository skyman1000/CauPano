"""Mutable 3D layout with frozen observations and opening-aware placement."""

import math
import re
from collections import Counter
from copy import deepcopy

from caupano.observation import taxonomy
from caupano.state import (
    activity_program,
    core_layout,
    coverage,
    open_layout,
    regional_profiles,
)
from caupano.state import boxes as boxes_ops
from caupano.state import placement as placement_ops
from caupano.state import topology as topology_ops


class Layout:
    def __init__(self, observed, f, primary, hfov, image_size, visual, topo, *, planning=False):
        plan = dict(primary, sectors={sector: [] for sector in primary["sectors"]})
        room = f
        f = coverage.legacy_layout_f(room)
        self.fixed, self.calibration = boxes_ops.calibrated_context(observed, f["scale"])
        self.bounds = activity_program.sector_bounds(hfov)
        self.intents = {key: f["directions"][key]["intent"] for key in activity_program.SECTORS}
        tx = math.tan(math.radians(hfov) / 2)
        self.tangent = (tx, tx * image_size[1] / image_size[0])
        self.radius = self.calibration["placement_search_radius_m"]
        self.placed = []
        self.sites = []
        self.proposed = Counter()
        self.incomplete_core = []
        self.local, refused = boxes_ops.local_omissions(
            plan, observed, self.fixed, self.calibration, hfov, image_size
        )
        self.rejected = refused + plan["rejected"]
        self.normalized = list(plan["normalized"])
        self.f = f
        labels = taxonomy.vocabulary()["categories"]
        self.observed_counts = Counter(
            labels.get(str(row["category_id"]["value"]), "unknown") for row in observed["objects"]
        )
        self.room = room
        self.visual = visual
        self.topo = topo
        self.reservations = []
        self.prior_fixed = len(observed["objects"])
        remote = set(topo["remote_object_ids"])
        self.local_counts = Counter(
            box.category for box in self.fixed[: self.prior_fixed] if box.key not in remote
        )
        if remote:
            local_observed = dict(
                observed, objects=[row for row in observed["objects"] if row["track_id"] not in remote]
            )
            _, self.calibration = boxes_ops.calibrated_context(local_observed, room["scale"])
            self.radius = self.calibration["placement_search_radius_m"]
        self.current_visual = dict(
            visual, cues=[cue for cue in visual["cues"] if not topology_ops.has_remote(cue)]
        )
        self.served_fixtures = core_layout.locally_served(self, self.current_visual)
        self.reaches = core_layout.soft_envelope(self, remote)
        self.openings = open_layout.route_evidence(self)
        self.regional_policy = {}
        for region, (lo, hi) in self.bounds.items():
            support = [
                row["id"]
                for row in self.openings
                if open_layout.azimuth_gap((lo + hi) / 2, row["bearing_deg"])
                <= (hi - lo + row["bearings_deg"][1] - row["bearings_deg"][0]) / 2 + 9.0
            ]
            intent = self.intents[region]
            # Protect only the opening approach. Unknown off-view space retains alternative poses.
            if intent == "passage":
                self.intents[region] = "uncertain"
            mode = "blocked" if intent == "clear" else self.intents[region]
            self.regional_policy[region] = dict(
                mode=mode,
                prior_intent=intent,
                reason=room["directions"][region]["reason"],
                route_support_ids=support,
            )
        self.transit = [
            (boxes_ops.bearing(row["bearing_deg"]), 0.86, row["reach_m"])
            for row in self.openings
            if row["reach_m"] is not None
        ]
        if planning:
            for region, rule in self.regional_policy.items():
                if rule["mode"] == "blocked":
                    rule["mode"] = self.intents[region] = "uncertain"

    def eligible(self, box, fixed):
        return core_layout.eligible(self, box, fixed) and not any(
            regional_profiles.intersects(box, peer) for peer in fixed
        )

    def site_options(self):
        self.sites = []
        result = []
        floor = self.calibration["camera_y_floor_proxy_m"]
        for row in self.placed:
            use = " ".join((self.f["scene_use"], row.group["activity"])).lower()
            bath = bool(re.search(r"\b(bathroom|washroom|grooming|vanity)\b", use))
            sleeping = bool(re.search(r"\b(bedroom|sleeping)\b", use))
            for host in row.boxes:
                height = float(host.center[1] + host.half[1] - floor)
                choices = list(placement_ops.support_options(host, row))
                if self.f["cue_quality"] == "architectural_only" and "plant" in choices:
                    choices.remove("plant")
                if (
                    height <= 1.35
                    and host.category in {"counter", "table", "cabinet", "chest_of_drawers"}
                    and bath
                ):
                    choices.append("towel")
                if height <= 1.35 and host.category in {"chest_of_drawers", "bed"} and sleeping:
                    choices.append("clothes")
                options = tuple(
                    label
                    for label in dict.fromkeys(choices)
                    if not any(box.category == label for box in row.boxes)
                    and any(
                        placement_ops.feasible(
                            box, self.fixed, self.bounds, self.intents, self.tangent, self.radius
                        )
                        for box in placement_ops.top_positions(host, label)
                    )
                )
                if not options:
                    continue
                result.append(
                    dict(
                        site=len(self.sites),
                        host=host.category,
                        group=row.group["key"],
                        region=placement_ops.region(host, self.bounds),
                        allowed_categories=list(options),
                        center_m=host.center.tolist(),
                        surface_xz_m=host.size[[0, 2]].tolist(),
                        host_height_m_above_floor_proxy=round(height, 2),
                    )
                )
                self.sites.append(placement_ops.Site(row.group["key"], host, options))
        return result

    def attach(self, choices):
        selected = set()
        groups = {row.group["key"]: row for row in self.placed}
        for choice in choices:
            index, category = choice["site"], choice["category"]
            if not 0 <= index < len(self.sites) or category not in self.sites[index].options:
                self.rejected.append(
                    dict(site=index, category=category, reason="unsupported_site_or_category")
                )
                continue
            site = self.sites[index]
            item = (site.group_key, category)
            if item in selected:
                self.rejected.append(
                    dict(site=index, category=category, reason="same_supported_role_in_group")
                )
                continue
            placement = groups[site.group_key]
            number = len(placement.group["companions"])
            for box in placement_ops.top_positions(site.host, category):
                if placement_ops.feasible(
                    box, self.fixed, self.bounds, self.intents, self.tangent, self.radius
                ):
                    box.key = f"{site.group_key}_{number}"
                    placement.group["companions"].append(
                        dict(
                            category=category,
                            relation="on_top",
                            origin="surface_enrichment",
                            core=False,
                            support_key=site.host.key,
                            reason=choice["reason"],
                        )
                    )
                    placement.boxes.append(box)
                    placement.indices.append(number)
                    self.fixed.append(box)
                    selected.add(item)
                    break
            else:
                self.rejected.append(dict(site=index, category=category, reason="no_safe_support_footprint"))

    def diagnostics(self):
        coverage = {}
        for sector in activity_program.SECTORS:
            groups = [row for row in self.placed if row.sector == sector]
            coverage[sector] = dict(
                intent=self.intents[sector],
                angular_interval_deg=self.bounds[sector],
                proposed_groups=self.proposed[sector],
                placed_groups=[x.group["key"] for x in groups],
                placed=sum(len(row.boxes) for row in groups),
            )
        descriptions = Counter(
            part["origin"]
            for row in self.placed
            for i in row.indices
            for part in [row.group["companions"][i]]
        )
        return dict(
            calibration=deepcopy(self.calibration),
            coverage=coverage,
            rejected=deepcopy(self.rejected),
            normalization=deepcopy(self.normalized),
            companion_origins=dict(descriptions),
            unsatisfied_furnished_regions=[
                key for key, val in coverage.items() if val["intent"] == "furnished" and not val["placed"]
            ],
            uncertain_unplaced_regions=[
                key for key, val in coverage.items() if val["intent"] == "uncertain" and not val["placed"]
            ],
            incomplete_core_groups=self.incomplete_core.copy(),
            observed_floor_verified=False,
            omitted_objects_are_estimates=True,
        )
