"""Scoped-reference v6: one local RGB + frozen observations -> one SCM world.

Local Qwen is loaded ONLY by generate. prepare/check/status/report are CPU-only.
Existing modules/results remain untouched. No panorama Adapter is invoked."""

from contextlib import contextmanager
from pathlib import Path

import caupano.state.schema as schema


def atomic_write(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    schema.write(tmp, value)
    tmp.replace(path)


def make_context(scene):
    obsdir = scene / "observation"
    observed = schema.validate_graph(schema.read(obsdir / "qwen/observer3d/G_obs.json"))
    config = schema.read(obsdir / "experiment.json")
    observed_packet = [
        dict(
            id=o["track_id"],
            name=o.get("description") or o.get("raw_category"),
            raw_category=o.get("raw_category"),
            category_id=o["category_id"]["value"],
            center_m=o["center_local_m"]["value"],
            size_aabb_m=o["size_aabb_local_m"]["value"],
            bbox_xyxy_norm=o["bbox2d_visible_xyxy_norm"]["value"],
            epistemic_status="image_observed_identity_with_estimated_3D_not_GT",
        )
        for o in observed["objects"]
    ]
    context = dict(
        observed=observed_packet,
        rgb_sha256=schema.sha(obsdir / "input.png"),
        hfov=config["hfov"],
        image_size=config["image_size"],
        frame=observed["frame"],
        gravity_verified=False,
        floor_verified=False,
        room_boundary_known=False,
        scope="local_subset_not_complete_inventory",
        support_geometry="only_AABB_proxies_available",
    )
    return observed, context


@contextmanager
def run_lock(root):
    import fcntl

    with (root / ".generate.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
