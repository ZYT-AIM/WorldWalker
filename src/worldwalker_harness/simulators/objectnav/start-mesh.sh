#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
RUNTIME=${WORLDWALKER_RUNTIME:-/opt/worldwalker/runtime}
VENV=${WORLDWALKER_NAV_VENV:-$RUNTIME/navigation-venv}
export LD_LIBRARY_PATH="$VENV/lib:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES= OBJECTNAV_MESH_ONLY=1
export EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 MESA_LOADER_DRIVER_OVERRIDE=llvmpipe
export HABITAT_SIM_GPU_DEVICE_ID=-1 LP_NUM_THREADS=${VLN_RENDER_THREADS_PER_WORKER:-2}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
: "${OBJECTNAV_MANIFEST:?Set the locked mesh manifest}"
if [[ "${1:-}" == --check ]]; then
  "$VENV/bin/python" -c 'import habitat_sim, os; from worldwalker_harness.simulators.objectnav.render import Renderer; r=Renderer(os.environ["OBJECTNAV_MANIFEST"]); print("CPU ObjectNav mesh imports/catalog OK", len(r.rows))'
  exit 0
fi
exec "$VENV/bin/python" -u -m worldwalker_harness.simulators.objectnav.render \
  --manifest "$OBJECTNAV_MANIFEST" --port "${OBJECTNAV_PORT:-7041}" \
  --cache-size "${OBJECTNAV_SCENE_CACHE_SIZE:-20}" --workers "${OBJECTNAV_RENDER_WORKERS:-16}"
