"""One functional 360-degree object world from original RGB and frozen local observation."""

from pathlib import Path

EXPORTS = ("G_full.json", "objects_aabb.json", "final_audit.json", "scm_trace.json")


OBSERVATION = Path("qwen/observer3d/G_obs.json")
