"""Export perspective observation cameras from MP3D ZIPs without extracting images.

Retain source conventions. These are NOT canonical panorama camera poses.
Only Python's standard library is required."""

from pathlib import Path


def member_index(archive):
    """Use basenames for lookup, but retain exact ZIP names (including //)."""
    return {Path(name).name: name for name in archive.namelist() if not name.endswith("/")}


def matrix(values, width):
    values = [float(value) for value in values]
    return [values[i : i + width] for i in range(0, len(values), width)]


def parse_conf(text):
    header, observations = {}, []
    intrinsics = None
    for line_number, line in enumerate(text.splitlines(), 1):
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        command, values = parts[0], parts[1:]
        if command == "intrinsics_matrix":
            intrinsics = matrix(values, 3)
        elif command == "scan":
            if intrinsics is None:
                raise ValueError(f"No intrinsics before scan at line {line_number}")
            observations.append(
                dict(
                    depth=values[0],
                    color=values[1],
                    intrinsics=intrinsics,
                    camera_to_world=matrix(values[2:], 4),
                    source_line=line_number,
                )
            )
        elif command in ("dataset", "n_images", "depth_directory", "color_directory"):
            header[command] = values[0]
        else:
            raise ValueError(f"Unknown conf command at line {line_number}: {command}")
    if len(observations) != int(header["n_images"]):
        raise ValueError("Conf observation count differs from n_images")
    return header, observations
