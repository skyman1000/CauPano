"""One functional 360-degree object world from original RGB and frozen local observation."""

from pathlib import Path

from caupano.state import compat, schema

EXPORTS = ("G_full.json", "objects_aabb.json", "final_audit.json", "scm_trace.json")


SCENE_CONFIG = "scene.json"

OBSERVATION = Path("qwen/observer3d/G_obs.json")


def read_scene_config(observation):
    path = observation / SCENE_CONFIG
    return schema.read(path if path.is_file() else observation / compat.SCENE_CONFIG)
