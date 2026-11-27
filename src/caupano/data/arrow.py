"""Index existing Hugging Face Arrow images without exporting or copying images.

No model imports. The index contains captions, identities and Arrow row pointers."""


class ArrowImages:
    """Read one image without retaining every visited shard in each worker.

    Memory maps share file-backed pages; they are not full dataset copies.
    Closing each reader bounds retained mappings, not total job/page-cache RAM.
    """

    def open(self, pointer):
        import io

        import pyarrow as pa
        from PIL import Image

        with pa.memory_map(pointer["arrow_file"], "r") as source:
            with pa.ipc.open_stream(source) as reader:
                for index, batch in enumerate(reader):
                    if index == pointer["batch_index"]:
                        images = batch.column(batch.schema.get_field_index("image"))
                        # Copy the selected encoded image before closing its map.
                        encoded = images[pointer["row_index"]].as_py()["bytes"]
                        break
                else:
                    raise IndexError(f"Arrow batch not found: {pointer['batch_index']}")
        return Image.open(io.BytesIO(encoded))
