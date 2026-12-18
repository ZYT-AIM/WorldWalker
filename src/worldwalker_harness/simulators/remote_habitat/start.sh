#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
RUNTIME=${WORLDWALKER_RUNTIME:-/opt/worldwalker/runtime}
VENV=${WORLDWALKER_NAV_VENV:-$RUNTIME/navigation-venv}
VLN_DATA=${WORLDWALKER_VLN_DATA:-${WORLDWALKER_DATA_ROOT:-/opt/worldwalker}/assets/data}
export LD_LIBRARY_PATH="$VENV/lib:${LD_LIBRARY_PATH:-}"
export EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 MESA_LOADER_DRIVER_OVERRIDE=llvmpipe HABITAT_SIM_GPU_DEVICE_ID=-1
export LP_NUM_THREADS="${VLN_RENDER_THREADS_PER_WORKER:-4}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS=1
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet PYTHONPATH="$REPO/src:${PYTHONPATH:-}" PYTHONDONTWRITEBYTECODE=1
exec "$VENV/bin/python" -u -m worldwalker_harness.simulators.remote_habitat.server --scenes-root "$VLN_DATA/scene_datasets/mp3d" "$@"
