#!/usr/bin/env bash
set -eo pipefail
source "$RUNNER_TEMP/tacl/activate-tacl.sh"
export PYTHONPATH="$GITHUB_WORKSPACE/modern/reproduction:$GITHUB_WORKSPACE/modern/reproduction/diagnostics:$PYTHONPATH"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
if [[ "$1" == "host-gate" ]]; then
    shift
    exec python environment/distributed_linear_b/host_gate.py "$@"
fi
exec python environment/distributed_linear_b/pilot.py "$@"
