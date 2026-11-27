"""Qwen's same-image 2D inventory -> pretrained WildDet3D -> Adapter boxes.

No scene GT, training, mesh reconstruction, floor alignment or downloads.
Heavy dependencies are imported only for preflight/inference, not conversion."""

import importlib
import itertools
import math
import sys

import numpy as np
from PIL import ImageDraw

LINGBOT = "robbyant/lingbot-depth-postrain-dc-vitl14"


def intrinsics(width, height, hfov):
    """Original RGB pixel intrinsics; official preprocess handles resize/pad."""
    if not math.isfinite(hfov) or not 1 <= hfov <= 160:
        raise ValueError("Require perspective horizontal FOV in [1,160] degrees")
    focal = width / (2 * math.tan(math.radians(hfov) / 2))
    return np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=np.float32)


def camera_aabb(center_opencv, corners_opencv):
    """Actual rotated corners -> full camera-axis AABB, preserving metres.

    Native x-right/y-down/z-forward -> project x-right/y-image-up/z-forward.
    Corner decoding is delegated to vis4d, exactly as upstream visualization;
    never assume the native three dimension slots are xyz lengths.
    """
    center = np.asarray(center_opencv, dtype=float)
    corners = np.asarray(corners_opencv, dtype=float)
    if (
        center.shape != (3,)
        or corners.shape != (8, 3)
        or not np.isfinite(center).all()
        or not np.isfinite(corners).all()
    ):
        raise ValueError("Need a finite camera center and eight finite corners")
    if center[2] <= 0 or not np.allclose(corners.mean(0), center, rtol=1e-4, atol=1e-4):
        raise ValueError("Native box has invalid forward depth or inconsistent center/corners")
    corners = corners * [1, -1, 1]
    lo, hi = corners.min(0), corners.max(0)
    if np.any(hi <= lo):
        raise ValueError("Degenerate 3D box")
    return ((lo + hi) / 2).tolist(), (hi - lo).tolist()


def preflight(repo, checkpoint):
    """Imports and local cache checks only; no model construction or CUDA work."""
    for relative in (
        "wilddet3d/inference.py",
        "third_party/sam3/sam3/model_builder.py",
        "third_party/lingbot_depth/mdm/model/v2.py",
    ):
        if not (repo / relative).is_file():
            raise ValueError(f"Missing {repo / relative}; clone official repo with submodules first")
    if not checkpoint.is_file():
        raise ValueError(f"Missing local checkpoint: {checkpoint}")
    sys.path.insert(0, str(repo.resolve()))
    modules = {name: importlib.import_module(name) for name in ("torch", "vis4d", "wilddet3d")}
    ops = importlib.import_module("vis4d_cuda_ops")
    if not hasattr(ops, "ms_deform_attn_forward"):
        raise ValueError("vis4d CUDA extension is incomplete; follow upstream installation")
    from huggingface_hub import hf_hub_download

    # Upstream skip_pretrained=True still reads model_config from this file.
    cached = hf_hub_download(LINGBOT, "model.pt", local_files_only=True)
    from vis4d.data.const import AxisMode
    from vis4d.op.box.box3d import boxes3d_to_corners

    # Small CPU execution also verifies the installed native box convention.
    native = modules["torch"].tensor([[0.0, 0.0, 3.0, 2.0, 4.0, 6.0, 1.0, 0.0, 0.0, 0.0]])
    decoded = boxes3d_to_corners(native, AxisMode.OPENCV).numpy()[0]
    center, size = camera_aabb([0, 0, 3], decoded)
    if not np.allclose(size, [4, 6, 2]):
        raise ValueError("Installed vis4d box convention differs from verified v1.0.0")
    return dict(
        torch=modules["torch"].__version__,
        lingbot_config_checkpoint=cached,
        source_repo=str(repo.resolve()),
        checkpoint=str(checkpoint.resolve()),
        cpu_corner_contract_verified=True,
        gpu_inference_executed=False,
    )


def prompt_pixels(obj, image_size):
    return (np.asarray(obj["bbox2d_visible_xyxy_norm"]["value"]) * [*image_size, *image_size]).tolist()


def bbox_iou(a, b):
    a, b = np.array(a), np.array(b)
    inter = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    union = np.maximum(0, a[2:] - a[:2]).prod() + np.maximum(0, b[2:] - b[:2]).prod() - inter
    return float(inter / union) if union > 0 else 0.0


def projection_preview(image, state, K, path):
    """Project exported camera AABBs, without changing them or fitting 2D boxes."""
    canvas = image.copy()
    canvas.thumbnail((1024, 1024))
    draw = ImageDraw.Draw(canvas)
    scales = np.array([canvas.width / image.width, canvas.height / image.height])
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=3)))
    for obj in state["objects"]:
        center, size = np.array(obj["center_local_m"]["value"]), np.array(obj["size_aabb_local_m"]["value"])
        points = (center + signs * size / 2) * [1, -1, 1]
        # Only draw complete forward-facing boxes; never project through z=0.
        if np.any(points[:, 2] <= 0.01):
            continue
        homogeneous = points @ K.T
        uv = homogeneous[:, :2] / homogeneous[:, 2:] * scales
        for i, j in itertools.combinations(range(8), 2):
            if np.count_nonzero(signs[i] != signs[j]) == 1:
                draw.line([tuple(uv[i]), tuple(uv[j])], fill="lime", width=2)
        target = prompt_pixels(obj, image.size) * np.tile(scales, 2)
        draw.rectangle(target.tolist(), outline="red", width=2)
        draw.text(tuple(target[:2]), obj["track_id"], fill="red")
    canvas.save(path)
