"""CPU data compiler; no image hashes, observation flags or target-image inputs."""

import csv
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import caupano.control.records as control_records
import caupano.matterport.build as build
from caupano.io import RESOURCES, check_ids, model_snapshot
from caupano.panorama.data import DEFAULT_PROMPT

VERSION = "native_full_gt_fixed_region_lora_v1"


GENERIC = {
    "object",
    "objects",
    "misc",
    "miscellaneous",
    "miscellaneous object",
    "unknown",
    "unlabeled",
    "unlabelled",
    "other",
    "others",
    "none",
    "void",
    "unclassified",
    "decoration",
    "decorations",
    "furniture",
    "stuff",
    "thing",
    "things",
}


def normalize(name):
    return " ".join(str(name).lower().replace("_", " ").split())


def concrete(name):
    name = normalize(name)
    return bool(name) and name not in GENERIC and not any(c in name for c in ("/", ";", "|"))


def source_names(raw_root, house, mapping):
    path = raw_root / house / "house_segmentations.zip"
    with ZipFile(path) as z:
        members = [n for n in z.namelist() if n.endswith("/" + house + ".house") or n == house + ".house"]
        if len(members) != 1:
            raise ValueError("Ambiguous house metadata: " + house)
        lines = z.read(members[0]).decode().splitlines()
    categories = {}
    objects = {}
    for line in lines:
        p = line.split()
        if p and p[0] == "C":
            categories[int(p[1])] = int(p[2])
    for line in lines:
        p = line.split()
        if p and p[0] == "O":
            category = int(p[3])
            objects[str(int(p[1]) + 1)] = mapping[categories[category]] if category >= 0 else None
    return objects


def compile_objects(row, metadata, coarse):
    objects = []
    excluded = []
    for obj in row["objects"]:
        raw = metadata[obj["instance_id"]]
        if raw is not None and int(raw["mpcat40index"]) != obj["category_id"]:
            raise ValueError("Source class mismatch: " + row["id"] + "/" + obj["instance_id"])
        candidates = [] if raw is None else [raw["raw_category"], raw["category"]]
        candidates.append(coarse[str(obj["category_id"])])
        name = next((normalize(n) for n in candidates if concrete(n)), None)
        reason = None
        if name is None:
            reason = "generic_or_ambiguous_name"
        elif not (obj["center_valid"] and obj["size_valid"]):
            reason = "invalid_geometry"
        center = np.asarray(obj["center_local_m"], dtype=float)
        size = np.asarray(obj["size_aabb_local_m"], dtype=float)
        if reason is None and (
            center.shape != (3,)
            or size.shape != (3,)
            or not np.isfinite([center, size]).all()
            or (size <= 0).any()
        ):
            raise ValueError("Malformed valid geometry: " + row["id"])
        item = dict(
            id=obj["instance_id"],
            name=name,
            category_id=obj["category_id"],
            raw_category=raw["raw_category"] if raw else None,
            center_local_m=obj["center_local_m"],
            size_aabb_local_m=obj["size_aabb_local_m"],
        )
        if reason:
            excluded.append(dict(**item, reason=reason))
        else:
            objects.append(item)
    return objects, excluded


def prepare(pack, source, raw_root, base_checkpoint, model, category_mapping):
    """Compile camera AABBs and immutable source pointers into a training pack."""
    pack, source, raw_root = (Path(p).resolve() for p in (pack, source, raw_root))
    if pack == source or pack.is_relative_to(source):
        raise ValueError("Use a separate directory for the Control data pack")
    panorama = Path(base_checkpoint).resolve()
    if not all((panorama / name).is_file() for name in ("COMPLETE.json", "adapter_resume.safetensors")):
        raise ValueError("A completed Panorama checkpoint is required")
    pano_config = build.read(panorama / "pano_config.json")
    snapshot = model_snapshot(model, local_files_only=True)
    instruction = DEFAULT_PROMPT.read_text().strip()
    if pano_config["prompt"] != instruction:
        raise ValueError("Control training requires a Panorama checkpoint trained with the fixed instruction")
    with Path(category_mapping).open(newline="") as f:
        mapping = {int(r["index"]): r for r in csv.DictReader(f, delimiter="\t")}
    if (source / "PLAN.json").is_file():
        source_plan, records = control_records.load_pack(source)
        if (source_plan["base_snapshot"], source_plan["height"], source_plan["prompt"]) != (
            snapshot,
            pano_config["height"],
            instruction,
        ):
            raise ValueError(
                "The source cache uses a different Edit-2511 snapshot, resolution or instruction"
            )
        names = source_plan["names"]
    else:
        records, names = control_records.dataset(source)
    if not records or any(not Path(row["object_region_supervision"]["path"]).is_file() for row in records):
        raise ValueError("Missing polished instance supervision")
    houses = {h: source_names(raw_root, h, mapping) for h in sorted({r["scene_id"] for r in records})}
    rows = []
    for row in records:
        objects, excluded = compile_objects(row, houses[row["scene_id"]], names)
        sid = row["id"]
        rows.append(
            {
                **row,
                "control_objects": objects,
                "excluded_objects": excluded,
                "prompt": instruction,
                "native_cache": str(pack / "entities" / f"{sid}.safetensors"),
                "condition_cache": row.get("condition_cache", str(pack / "reference" / f"{sid}.safetensors")),
                "posterior_cache": row.get("posterior_cache", str(pack / "posterior" / f"{sid}.safetensors")),
            }
        )
    config = dict(
        version=VERSION,
        source=str(source),
        base_snapshot=snapshot,
        base_checkpoint=str(panorama),
        height=pano_config["height"],
        padding_columns=pano_config["padding_columns"],
        instruction=instruction,
        prompt_policy="fixed expansion instruction only; no per-image scene caption",
        Local="single face2",
        state="all concrete valid GT objects; no observation filter or Local clipping",
        target="aligned polished ERP",
        region_weight=0.25,
        projection_supersample=4,
        train=sum(r["split"] == "train" for r in rows),
        val=sum(r["split"] == "val" for r in rows),
        hashes_computed=False,
    )
    pack.mkdir(parents=True, exist_ok=True)
    if (pack / "PLAN.json").exists() and build.read(pack / "PLAN.json") != config:
        raise ValueError("Use a new pack for a changed protocol")
    manifest = pack / "samples.jsonl"
    if manifest.exists() and build.read_rows(manifest) != rows:
        raise ValueError("Prepared source changed")
    control_records.write_rows(manifest, rows)
    build.atomic_json(pack / "PLAN.json", config)
    summary = dict(
        train=config["train"],
        val=config["val"],
        input_objects=sum(len(r["objects"]) for r in rows),
        conditioned_objects=sum(len(r["control_objects"]) for r in rows),
        generic_exclusions=sum(
            o["reason"] == "generic_or_ambiguous_name" for r in rows for o in r["excluded_objects"]
        ),
        invalid_geometry_exclusions=sum(
            o["reason"] == "invalid_geometry" for r in rows for o in r["excluded_objects"]
        ),
        empty_condition_samples=sum(not r["control_objects"] for r in rows),
        scene_captions_read=0,
        unique_global_prompts=len({r["prompt"] for r in rows}),
        filtered_RGB_pixels=0,
        observations_required=False,
        hashes_computed=False,
        GPU=False,
    )
    build.atomic_json(pack / "PREPARED.json", summary)
    print(summary, flush=True)
    return config, rows


def inputs(pack):
    plan = build.read(pack / "PLAN.json")
    rows = build.read_rows(pack / "samples.jsonl")
    check_ids(rows)
    counts = {"train": 0, "val": 0}
    for row in rows:
        if row["split"] not in counts or row["prompt"] != plan["instruction"]:
            raise ValueError(f"Unexpected split or instruction for sample {row['id']}")
        counts[row["split"]] += 1
    if (
        plan["version"] != VERSION
        or not counts["train"]
        or any(counts[split] != plan[split] for split in counts)
    ):
        raise ValueError("Control training pack and sample manifest disagree")
    return plan, rows


def selected(rows, smoke=False):
    train = [r for r in rows if r["split"] == "train"]
    if not smoke:
        return train
    return list(
        {r["id"]: r for r in (train[0], max(train, key=lambda r: len(r["control_objects"])))}.values()
    )


def cache_meta(row, plan):
    return dict(
        version=VERSION,
        id=row["id"],
        source=control_records.identity(row),
        prompt=row["prompt"],
        objects=row["control_objects"],
        base_snapshot=plan["base_snapshot"],
    )


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="Completed polished GT bundle or existing object pack"
    )
    parser.add_argument("--raw-root", type=Path, required=True, help="Matterport3D v1/scans")
    parser.add_argument("--panorama", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--category-mapping", type=Path, default=RESOURCES / "category_mapping.tsv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.output, args.source, args.raw_root, args.panorama, args.model, args.category_mapping)
