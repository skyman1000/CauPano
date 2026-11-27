"""Read region-local MP3D mesh/face labels; no global object IDs are inferred."""

import io

import numpy as np


def read_region_ply(data):
    """Read a binary PLY containing triangle faces and their segment labels."""
    stream = io.BytesIO(data)
    header = []
    while True:
        line = stream.readline().decode("ascii").strip()
        if not line:
            raise ValueError("Unexpected end of PLY header")
        header.append(line)
        if line == "end_header":
            break
    if header[:2] != ["ply", "format binary_little_endian 1.0"]:
        raise ValueError("Expected binary_little_endian PLY")
    vi = next(i for i, line in enumerate(header) if line.startswith("element vertex "))
    fi = next(i for i, line in enumerate(header) if line.startswith("element face "))
    nv, nf = int(header[vi].split()[-1]), int(header[fi].split()[-1])
    vertex_properties = [f"property float {p}" for p in ("x", "y", "z", "nx", "ny", "nz", "tx", "ty")]
    vertex_properties += [f"property uchar {p}" for p in ("red", "green", "blue")]
    face_properties = [
        "property list uchar int vertex_indices",
        "property int material_id",
        "property int segment_id",
        "property int category_id",
    ]
    if header[vi + 1 : fi] != vertex_properties or header[fi + 1 : -1] != face_properties:
        raise ValueError("Uninspected PLY schema: retain source and inspect before extending reader")
    vertex_dtype = np.dtype([("values", "<f4", (8,)), ("rgb", "u1", (3,))])
    face_dtype = np.dtype(
        [
            ("count", "u1"),
            ("vertices", "<i4", (3,)),
            ("material_id", "<i4"),
            ("segment_id", "<i4"),
            ("category_id", "<i4"),
        ]
    )
    vertices = np.frombuffer(data, dtype=vertex_dtype, count=nv, offset=stream.tell())
    offset = stream.tell() + nv * vertex_dtype.itemsize
    faces = np.frombuffer(data, dtype=face_dtype, count=nf, offset=offset)
    if len(data) != offset + nf * face_dtype.itemsize or not np.all(faces["count"] == 3):
        raise ValueError("Expected exactly the declared number of triangular faces")
    return dict(
        vertices_world=vertices["values"][:, :3].copy(),
        triangles=faces["vertices"].copy(),
        face_segment_local=faces["material_id"].copy(),
        face_instance_local=faces["segment_id"].copy(),
        face_category_mapping_id=faces["category_id"].copy(),
    )
