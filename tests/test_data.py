import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import pyarrow as pa
from caupano.io import RESOURCES, read_jsonl
from caupano.matterport.index import index
from caupano.panorama.data import local_image, target_image
from PIL import Image


class DataPreparationTests(unittest.TestCase):
    def test_arrow_index_and_building_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shards = root / "arrow"
            shards.mkdir()
            stitched = root / "stitched"
            raw = root / "raw"
            destination = root / "split"
            png = io.BytesIO()
            Image.new("RGB", (16, 8), "green").save(png, format="PNG")
            jpeg = io.BytesIO()
            Image.new("RGB", (1024, 1024), "green").save(jpeg, format="JPEG")
            images = []
            for number, split in enumerate(("train", "val", "test")):
                house = (RESOURCES / f"scenes_{split}.txt").read_text().split()[0]
                view = f"{number:032x}"
                metadata = stitched / house / "blip3_stitched"
                metadata.mkdir(parents=True)
                (metadata / f"{view}.txt").write_text("scene caption")
                folder = raw / "v1/scans" / house
                folder.mkdir(parents=True)
                with zipfile.ZipFile(folder / "matterport_skybox_images.zip", "w") as archive:
                    for face in range(6):
                        member = f"{house}/matterport_skybox_images/{view}_skybox{face}_sami.jpg"
                        archive.writestr(member, jpeg.getvalue())
                images.append(dict(bytes=png.getvalue(), path=f"{view}_clean_big_dc.png"))

            batch = pa.record_batch([pa.array(images), pa.array(["unused"] * 3)], names=["image", "caption"])
            with pa.OSFile(str(shards / "polished-train-00000.arrow"), "wb") as target:
                with pa.ipc.new_stream(target, batch.schema) as writer:
                    writer.write_batch(batch)
            (shards / "dataset_info.json").write_text(
                json.dumps(
                    dict(
                        dataset_name="matterport3_d_polished",
                        features={"image": {}, "caption": {}},
                        splits={"train": {"num_examples": 3, "shard_lengths": [3]}},
                    )
                )
            )
            manifest = root / "index.jsonl"
            index(shards, stitched, manifest)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "caupano",
                    "split-data",
                    "--manifest",
                    str(manifest),
                    "--raw-root",
                    str(raw),
                    "--output",
                    str(destination),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            for split in ("train", "val", "test"):
                (row,) = read_jsonl(destination / f"{split}.available.jsonl")
                self.assertEqual(row["split"], split)
                self.assertEqual(row["local_condition"]["face_index"], 2)
                self.assertEqual(local_image(row).size, (1024, 1024))
                self.assertEqual(target_image(row).size, (16, 8))
