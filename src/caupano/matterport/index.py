"""Index local Matterport3D Polished Arrow rows by panorama UUID and building."""

import argparse
import re
from pathlib import Path

from caupano.io import atomic_json, read_jsonl, sha256, write_jsonl
from caupano.state.schema import read


def house_map(caption_root):
    """Read building membership from the Matterport3D stitched metadata filenames."""
    mapping = {}
    for path in sorted(Path(caption_root).glob("*/blip3_stitched/*.txt")):
        view, house = path.stem, path.parents[1].name
        if view in mapping and mapping[view] != house:
            raise ValueError(f"Ambiguous panorama/house mapping: {view}")
        mapping[view] = house
    if not mapping:
        raise ValueError("Expected <building>/blip3_stitched/<panorama>.txt files")
    return mapping


def index(arrow_dir, caption_root, output):
    import pyarrow as pa
    import pyarrow.compute as pc

    arrow_dir = Path(arrow_dir).resolve()
    info_path = arrow_dir / "dataset_info.json"
    info = read(info_path)
    if info.get("dataset_name") != "matterport3_d_polished" or set(info["features"]) != {"image", "caption"}:
        raise ValueError("Provide the prepared Matterport3D Polished Arrow cache")
    expected = info["splits"]["train"]
    files = sorted(arrow_dir.glob("*-train-*.arrow"))
    shard_lengths = expected.get("shard_lengths")
    if not files or (shard_lengths and len(shard_lengths) != len(files)):
        raise ValueError("Missing Arrow training shards")
    houses = house_map(caption_root)
    records, seen = [], set()
    for shard, path in enumerate(files):
        stat = path.stat()
        pointer = dict(arrow_file=str(path), size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
        count = 0
        with pa.memory_map(str(path), "r") as source, pa.ipc.open_stream(source) as reader:
            for batch_index, batch in enumerate(reader):
                images = batch.column("image")
                data = images.field("bytes")
                if (
                    images.null_count
                    or data.null_count
                    or (len(data) and pc.min(pc.binary_length(data)).as_py() <= 0)
                ):
                    raise ValueError(f"Missing encoded image: {path}")
                for row_index, original in enumerate(images.field("path").to_pylist()):
                    match = re.fullmatch(r"([0-9a-f]{32})_clean_big_dc\.png", Path(original or "").name)
                    if not match or match[1] in seen:
                        raise ValueError(f"Unexpected or duplicate panorama identity: {original}")
                    view = match[1]
                    seen.add(view)
                    if view not in houses:
                        raise ValueError(f"Missing building for panorama {view}")
                    house = houses[view]
                    records.append(
                        dict(
                            id=f"{house}_{view}",
                            scene_id=house,
                            source_view_id=view,
                            split="train",
                            image=dict(pointer, batch_index=batch_index, row_index=row_index),
                        )
                    )
                    count += 1
        if shard_lengths and count != shard_lengths[shard]:
            raise ValueError(f"Unexpected shard size: {path}")
    if not records or len(records) != expected["num_examples"]:
        raise ValueError("Incomplete panorama index")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and read_jsonl(output) != records:
        raise ValueError("Existing index differs. Choose a new output file.")
    if not output.exists():
        write_jsonl(output, records)
    atomic_json(
        output.with_suffix(".provenance.json"),
        dict(
            rows=len(records),
            dataset_info_sha256=sha256(info_path),
            manifest_sha256=sha256(output),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrow-dir", type=Path, required=True)
    parser.add_argument(
        "--caption-root", type=Path, required=True, help="Stitched metadata root for building identity"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    index(args.arrow_dir, args.caption_root, args.output)
