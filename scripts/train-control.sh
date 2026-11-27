#!/usr/bin/env bash
set -euo pipefail
if (( $# < 2 )); then
    echo 'Usage: train-control.sh PACK OUTPUT [CONTROL TRAINING OPTIONS]' >&2
    exit 2
fi
pack=$1
output=$2
shift 2
mkdir -p -- "$output"
exec flock -n "$output/.train.lock" "${CAUPANO_PYTHON:-python}" -u \
    -m torch.distributed.run --standalone --nproc_per_node="${CAUPANO_GPUS:-2}" \
    -m caupano.control.train --pack "$pack" --output "$output" "$@"
