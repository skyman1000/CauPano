import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from caupano.observation.graph import graph
from caupano.observation.taxonomy import vocabulary
from caupano.observation.workflow import complete_world, observe_2d, prepare
from caupano.state import schema
from caupano.state.complete import METHOD
from caupano.state.open_plan import REGIONS


def group(activity, anchor, region):
    return {
        "activity": activity,
        "anchor": anchor,
        "companions": [],
        "placements": [{"region": region, "range": "outer", "bearing": "middle"}],
        "evidence_ids": ["v00"],
        "reason": "The configuration supports the visible work surface.",
    }


class SceneBackend:
    def __init__(self):
        self.stages = []

    def ask(self, image, prompt, path, **kwargs):
        stage = path.parent.parent.name
        self.stages.append(stage)
        if stage == "local_scoped_visual_evidence":
            return {
                "cues": [
                    {
                        "kind": "work_surface",
                        "description": "Visible work surfaces and equipment.",
                        "bbox_2d": [200, 100, 500, 400],
                        "scope": "camera_level",
                        "scope_reason": "It is inside the camera room.",
                    }
                ]
            }
        if stage == "functional_world_program":
            return {
                "scene_use": "music rehearsal and equipment service room",
                "visual_basis": ["Music stands and cables."],
                "assumptions": ["Work surfaces may extend beyond view."],
                "scale": "standard",
                "directions": {
                    region: {
                        "use": "equipment work",
                        "intent": "furnished",
                        "reason": "Compatible with the room",
                    }
                    for region in REGIONS
                },
                "cue_quality": "informative",
                "direction_activities": {region: [] for region in REGIONS},
            }
        if stage == "early_open_360_plan":
            rows = {
                region: {"intent": "uncertain", "reason": "Incomplete view", "groups": []}
                for region in REGIONS
            }
            rows["rear"] = {
                "intent": "compatible_use",
                "reason": "Equipment work",
                "groups": [group("checking gear", "table", "rear")],
            }
            return {"regions": rows}
        if stage == "fallback_primary_groups":
            return {"directions": {region: [] for region in REGIONS}}
        if stage not in {"open_expansion_right", "open_expansion_rear", "open_expansion_left"}:
            raise AssertionError(f"Unexpected request: {stage}")
        assert image.getpixel((0, 0)) == (12, 33, 54)
        assert "EXISTING_GROUPS" in prompt and "LOCAL_EVIDENCE" in prompt
        if stage == "open_expansion_left":
            return {"groups": [group("equipment calibration", "chair", "left")], "details": []}
        if stage == "open_expansion_right":
            return {"groups": [group("staging spare gear", "shelving", "right")], "details": []}
        detail = {
            "host": "global_open_rear_00",
            "category": "lighting",
            "evidence_ids": ["v00"],
            "reason": "Separate light for the equipment work surface.",
        }
        return {"groups": [], "details": [detail, detail]}


class WorldWorkflowTests(unittest.TestCase):
    def test_world_completion_and_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            rgb = parent / "input.png"
            Image.new("RGB", (120, 100), (12, 33, 54)).save(rgb)
            original = graph("room", "validation", "observed", [], vocabulary()["category_mapping_sha256"])
            original["scene_gt_used"] = False
            observed = parent / "observed.json"
            schema.write(observed, original)
            scene = parent / "scene"
            prepare(scene, rgb, 90, observed=observed)
            backend = SceneBackend()
            with patch("caupano.state.backend.LocalJSON", return_value=backend):
                result = complete_world(scene, model=parent / "model")
                self.assertEqual(complete_world(scene, model=parent / "model"), result)
                self.assertEqual(len(backend.stages), 7)
                with self.assertRaisesRegex(ValueError, "inputs changed"):
                    complete_world(scene, model=parent / "other")
            audit = schema.read(scene / "completion/world_01/final_audit.json")
            self.assertEqual(result["expansion_objects"], 3)
            self.assertEqual(set(result["actual_offscreen_centers_by_region"]), {"right", "rear", "left"})
            self.assertEqual(
                audit["regional_expansion"]["rejected_details"][0]["reason"], "surface_already_served"
            )
            self.assertTrue(
                any(
                    relation["kind"] == "on_top" and relation["b"] == "hidden_000"
                    for relation in audit["authored_layout_relations"]
                )
            )
            original_world = scene / "completion/world_01"
            state = schema.read(original_world / "G_full.json")
            self.assertEqual(state["completion_model_variant"], METHOD)
            self.assertEqual(state["schema_version"], schema.SCHEMA)
            replay = parent / "replay"
            prepare(replay, rgb, 90, observed=observed)
            trace = original_world / "scm_trace.json"
            self.assertEqual(complete_world(replay, trace=trace), result)
            for artifact in original_world.glob("*.json"):
                self.assertEqual(
                    artifact.read_bytes(), (replay / "completion/world_01" / artifact.name).read_bytes()
                )

            changed = schema.read(trace)
            changed["accepted_model_responses"]["regional_expansion"]["left"]["groups"] = []
            tampered = parent / "tampered.json"
            schema.write(tampered, changed)
            invalid = parent / "invalid"
            prepare(invalid, rgb, 90, observed=observed)
            with self.assertRaisesRegex(ValueError, "Trace answer changed"):
                complete_world(invalid, trace=tampered)

    def test_optional_request_failure_is_replayed(self):
        class Backend(SceneBackend):
            def ask(self, image, prompt, path, **kwargs):
                if path.parent.parent.name == "open_expansion_left":
                    raise ValueError("No valid proposals")
                return super().ask(image, prompt, path, **kwargs)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = root / "input.png"
            Image.new("RGB", (120, 100), (12, 33, 54)).save(image)
            observed = root / "observed.json"
            original = graph("room", "validation", "observed", [], vocabulary()["category_mapping_sha256"])
            schema.write(observed, dict(original, scene_gt_used=False))
            scene, replay = root / "scene", root / "replay"
            prepare(scene, image, 90, observed=observed)
            prepare(replay, image, 90, observed=observed)
            with patch("caupano.state.backend.LocalJSON", return_value=Backend()):
                result = complete_world(scene, model=root / "model")
            self.assertEqual(result["regional_answers"]["left"], "unavailable")
            self.assertEqual(
                complete_world(replay, trace=scene / "completion/world_01/scm_trace.json"), result
            )

    def test_incomplete_inventory_recovers_from_original_rgb(self):
        class Provider:
            def ask(self, rgb, prompt, path, **kwargs):
                if path.name.startswith("chunk_"):
                    return {"objects": [], "done": False, "evidence_description": "A chair is in view."}
                self_rgb = rgb.getpixel((0, 0))
                assert self_rgb == (12, 33, 54)
                return {
                    "objects": [
                        dict(name="chair", category="chair", bbox_1000=[100, 200, 500, 600], on_floor=True)
                    ],
                    "evidence_description": "A chair is in view.",
                }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "input.png"
            Image.new("RGB", (64, 64), (12, 33, 54)).save(image)
            scene = root / "scene"
            prepare(scene, image, 90)
            with patch("caupano.observation.provider.MatchedLocalJSON", return_value=Provider()):
                observe_2d(scene, root / "model")
            obs = scene / "observation"
            result = schema.read(obs / "qwen/observer2d/summary.json")
            self.assertEqual(result["recovery"], "fresh_rgb_inventory_review")
            self.assertEqual(result["objects"], 1)
            archived = obs / "attempts/observer2d/attempt_0001/output/summary.json"
            self.assertEqual(schema.read(archived)["status"], "failed")

    def test_camera_binding_rejects_changed_pixels(self):
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            image = parent / "rgb.png"
            Image.new("RGB", (32, 24)).save(image)
            scene = parent / "scene"
            prepare(scene, image, 90)
            Image.new("RGB", (32, 24), "red").save(scene / "observation/input.png")
            with self.assertRaisesRegex(ValueError, "image changed"):
                complete_world(scene, model=parent / "model")


if __name__ == "__main__":
    unittest.main()
