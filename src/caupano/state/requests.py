"""Predict one panorama state with activity-grounded opportunities and joint placement."""

import caupano.state.activity_program as activity_program
import caupano.state.query as query

ask = query.ask


def primary(value, f):
    plan = activity_program.content(value, f)
    for groups in plan["sectors"].values():
        for group in groups:
            parts = group["companions"]
            for part in list(parts):
                if part["category"] == "tv_monitor" and part["relation"] != "on_top":
                    parts.remove(part)
                    plan["rejected"].append(
                        dict(
                            group=group["key"],
                            category="tv_monitor",
                            reason="tv_monitor_requires_supported_placement",
                        )
                    )
    return plan
