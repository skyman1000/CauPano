#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if (( $# != 3 )); then
    echo 'Usage: infer.sh LOCAL_RGB HORIZONTAL_FOV SCENE_DIR' >&2
    exit 2
fi
: "${CAUPANO_VL_MODEL:?Set the Qwen3-VL-8B-Instruct snapshot directory}"
: "${CAUPANO_WILDDET_REPO:?Set the official WildDet3D checkout directory}"
: "${CAUPANO_WILDDET_CHECKPOINT:?Set the WildDet3D weights file}"
: "${CAUPANO_EDIT_MODEL:?Set the Qwen-Image-Edit-2511 snapshot directory}"
: "${CAUPANO_PANORAMA:?Set the Panorama checkpoint directory}"
: "${CAUPANO_CONTROL:?Set the Control checkpoint directory}"
vl_python=${CAUPANO_VL_PYTHON:-python}
wilddet_python=${CAUPANO_WILDDET_PYTHON:-python}
edit_python=${CAUPANO_PYTHON:-python}
image=$1
hfov=$2
scene=$3
if [[ ! -d "$scene" ]]; then
    "$vl_python" -m caupano prepare-scene --scene "$scene" --image "$image" --hfov "$hfov"
else
    "$vl_python" -m caupano check-scene --scene "$scene" --image "$image" --hfov "$hfov"
fi
"$vl_python" -m caupano observe-2d --scene "$scene" --model "$CAUPANO_VL_MODEL"
"$wilddet_python" -m caupano observe-3d --scene "$scene" \
    --wilddet-repo "$CAUPANO_WILDDET_REPO" --wilddet-checkpoint "$CAUPANO_WILDDET_CHECKPOINT"
"$vl_python" -m caupano complete-world --scene "$scene" --model "$CAUPANO_VL_MODEL"
exec "$edit_python" -m caupano generate --image "$scene/observation/input.png" \
    --seed-mode per-id --state "$scene/completion/world_01/G_full.json" --output "$scene/render" \
    --model "$CAUPANO_EDIT_MODEL" --panorama "$CAUPANO_PANORAMA" --control "$CAUPANO_CONTROL"
