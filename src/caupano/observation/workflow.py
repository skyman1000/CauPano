"""Prepare local RGB, ground visible instances, estimate boxes and complete the world."""

import argparse
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from caupano.observation.taxonomy import vocabulary
from caupano.state import atomic, context, schema


def prepare(root, image, hfov, scene_id=None, observed=None, seed=3407):
    root = Path(root).resolve()
    state = validate_observed(schema.read(observed)) if observed else None
    scene_id = scene_id or (state["id"] if state is not None else Path(image).stem)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", scene_id):
        raise ValueError("Provide an ID containing only letters, digits, hyphens or underscores")
    if state is not None and state["id"] != scene_id:
        raise ValueError("Scene ID differs from the supplied observation")
    if not math.isfinite(hfov) or not 0 < hfov < 180:
        raise ValueError("Horizontal FOV must be between 0 and 180 degrees")
    if not 0 <= seed < 2**32:
        raise ValueError("Seed must be in [0, 2**32)")
    if root.exists():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=root.parent) as directory:
        stage = Path(directory) / "scene"
        obs = stage / "observation"
        obs.mkdir(parents=True)
        with Image.open(image) as value:
            rgb = value.convert("RGB")
        rgb.save(obs / "input.png")
        atomic.atomic_write(
            obs / "experiment.json",
            dict(
                id=scene_id,
                hfov=hfov,
                image_size=list(rgb.size),
                seed=seed,
                rgb_sha256=schema.sha(obs / "input.png"),
            ),
        )
        if state is not None:
            dest = obs / context.OBSERVATION
            dest.parent.mkdir(parents=True)
            atomic.atomic_write(dest, state)
        stage.rename(root)


def validate_observed(value):
    state = schema.validate_graph(value)
    if (
        state["scope"] != "observed"
        or state.get("stage") != "prediction"
        or state.get("scene_gt_used") is not False
    ):
        raise ValueError("G_obs must contain image-derived observations")
    if state["vocabulary_sha256"] != vocabulary()["category_mapping_sha256"]:
        raise ValueError("Observation vocabulary differs from the bundled category mapping")
    for item in state["objects"]:
        if item["local_evidence"] != "visible" or not all(
            item[field]["valid"]
            for field in (
                "center_local_m",
                "size_aabb_local_m",
                "bbox2d_visible_xyxy_norm",
            )
        ):
            raise ValueError("Each observed object needs a visible 2D box and finite 3D geometry")
    return state


def observation_config(scene):
    obs = scene / "observation"
    config = schema.read(obs / "experiment.json")
    if config["rgb_sha256"] != schema.sha(obs / "input.png"):
        raise ValueError("The prepared RGB image changed")
    return obs, config


def completed_observation(obs, phase):
    output = obs / "qwen" / phase
    marker = output / "summary.json"
    if marker.is_file() and schema.read(marker)["status"] == "completed":
        graph = output / ("G_2d.json" if phase == "observer2d" else "G_obs.json")
        schema.validate_graph(schema.read(graph))
        return True
    return False


def archive_attempt(obs, phase):
    output = obs / "qwen" / phase
    if not output.exists():
        return None
    attempts = obs / "attempts" / phase
    attempts.mkdir(parents=True, exist_ok=True)
    index = 1
    while (attempts / f"attempt_{index:04}").exists():
        index += 1
    archive = attempts / f"attempt_{index:04}"
    archive.mkdir()
    output.rename(archive / "output")
    return archive


def observe_2d(scene, model, repair_inventory=False):
    from caupano.observation.inventory import observe_chunked
    from caupano.observation.provider import MatchedLocalJSON
    from caupano.observation.recovery import recover, review_observation
    from caupano.observation.seeds import SeededProvider, stage_seed

    with atomic.run_lock(scene):
        obs, config = observation_config(scene)
        marker = obs / "observer2d_inputs.json"
        recipe = dict(model=str(Path(model).resolve()), seed=config["seed"])
        if marker.is_file() and schema.read(marker) != recipe:
            raise ValueError("The 2D observer inputs changed. Prepare a new scene directory.")
        if (obs / context.OBSERVATION).is_file() or completed_observation(obs, "observer2d"):
            return
        atomic.atomic_write(marker, recipe)
        output = obs / "qwen/observer2d"
        archive = archive_attempt(obs, "observer2d")
        summary = archive / "output/summary.json" if archive else None
        provider = MatchedLocalJSON(model)
        if summary is None or not summary.is_file():
            try:
                seeded = SeededProvider(provider, stage_seed(config["seed"], "shared_observer"))
                observe_chunked(seeded, obs, backend="qwen", max_tokens=8192)
                return
            except ValueError:
                archive = archive_attempt(obs, "observer2d")
                summary = archive / "output/summary.json"
        previous = schema.read(summary)
        method = (
            "category_then_grounding"
            if repair_inventory or previous.get("recovery")
            else "fresh_rgb_inventory_review"
        )
        seed = stage_seed(config["seed"], f"rgb_inventory_review:{config['id']}:{archive.name}")
        try:
            if method == "category_then_grounding":
                recover(provider.engine, output, archive, seed)
            else:
                review_observation(provider, output, archive, seed)
        except Exception as error:
            if output.is_dir():
                atomic.atomic_write(
                    output / "summary.json",
                    dict(
                        status="failed",
                        recovery=method,
                        error=f"{type(error).__name__}: {error}",
                        original_attempt=str(archive),
                    ),
                )
            raise


def observe_3d(scene, repo, checkpoint):
    import os

    from caupano.observation.wilddet import run

    os.environ.setdefault("SAM3_COMPILE", "0")
    with atomic.run_lock(scene):
        obs, _ = observation_config(scene)
        state_path = obs / context.OBSERVATION
        source = obs / "qwen/observer2d/G_2d.json"
        if state_path.is_file():
            schema.validate_graph(schema.read(state_path))
            summary = state_path.parent / "summary.json"
            if not source.exists() and not summary.exists():
                return  # Explicitly provided frozen observation.
            if completed_observation(obs, "observer3d"):
                config = schema.read(state_path.parent / "config.json")
                if config["source_sha256"] != schema.sha(source):
                    raise ValueError("The 2D observation changed after 3D estimation")
                if config["checkpoint_sha256"] != schema.sha(checkpoint):
                    raise ValueError("The committed 3D observation uses a different checkpoint")
                return
        if not completed_observation(obs, "observer2d"):
            raise ValueError("Run observe-2d first")
        archive_attempt(obs, "observer3d")
        run(obs, "qwen", repo.resolve(), checkpoint.resolve())


def complete_world(scene, model=None, trace=None):
    from caupano.state.backend import LocalJSON
    from caupano.state.complete import execute, saved
    from caupano.state.integrity import digest

    with atomic.run_lock(scene):
        obs, config = observation_config(scene)
        original = validate_observed(schema.read(obs / context.OBSERVATION))
        if original["id"] != config["id"]:
            raise ValueError("Observation and scene IDs differ")
        binding = dict(rgb_sha256=config["rgb_sha256"], observed_sha256=digest(original))
        recipe = dict(
            binding=binding,
            model=str(Path(model).resolve()) if model else None,
            seed=config["seed"],
            trace_sha256=schema.sha(trace) if trace else None,
        )
        marker = scene / "completion_inputs.json"
        if marker.exists() and schema.read(marker) != recipe:
            raise ValueError("Completion inputs changed. Prepare a new scene directory.")
        result = saved(scene)
        if result is None:
            answers = None
            if trace is not None:
                record = schema.read(trace)
                if record["original_evidence"] != binding:
                    raise ValueError("Trace RGB or observations do not match this scene")
                answers = record["accepted_model_responses"]
                if not {"V", "F", "C0", "free_plan"} <= answers.keys():
                    raise ValueError("Replay requires V, F, C0 and the open plan")
            atomic.atomic_write(marker, recipe)
            result = execute(
                scene, LocalJSON(model) if model else None, config["seed"], answers, trace is not None
            )
        return result


def parse_hfov(value):
    try:
        return int(value)
    except ValueError:
        return float(value)


def main(action):
    parser = argparse.ArgumentParser(prog=f"caupano {action}", description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    if action in ("prepare-scene", "check-scene"):
        parser.add_argument("--image", type=Path, required=True)
        parser.add_argument("--hfov", type=parse_hfov, required=True)
        parser.add_argument("--id")
        parser.add_argument("--observed", type=Path)
        parser.add_argument("--seed", type=int, default=3407)
        args = parser.parse_args()
        if action == "prepare-scene":
            prepare(args.scene, args.image, args.hfov, args.id, args.observed, args.seed)
        else:
            obs, config = observation_config(args.scene)
            with Image.open(args.image) as source, Image.open(obs / "input.png") as frozen:
                original = source.convert("RGB")
                if (
                    original.size != frozen.size
                    or original.tobytes() != frozen.tobytes()
                    or args.hfov != config["hfov"]
                ):
                    raise ValueError("The provided RGB or FOV differs from the prepared scene")
    elif action == "observe-2d":
        parser.add_argument("--model", type=Path, required=True, help="Local Qwen3-VL snapshot")
        parser.add_argument(
            "--repair-inventory",
            action="store_true",
            help="Use category-level grounding after a failed inventory",
        )
        args = parser.parse_args()
        observe_2d(args.scene.resolve(), args.model, args.repair_inventory)
    elif action == "observe-3d":
        parser.add_argument("--wilddet-repo", type=Path, required=True)
        parser.add_argument("--wilddet-checkpoint", type=Path, required=True)
        args = parser.parse_args()
        observe_3d(args.scene.resolve(), args.wilddet_repo, args.wilddet_checkpoint)
    else:
        inputs = parser.add_mutually_exclusive_group(required=True)
        inputs.add_argument("--model", type=Path, help="Local Qwen3-VL snapshot")
        inputs.add_argument("--trace", type=Path, help="Replay stored semantic inputs for CPU verification")
        args = parser.parse_args()
        print(complete_world(args.scene.resolve(), args.model, args.trace))
