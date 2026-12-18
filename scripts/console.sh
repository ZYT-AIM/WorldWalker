#!/usr/bin/env bash
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${1:-${DEMO_HTTP_PORT:-5000}}"
RUNTIME="${WORLDWALKER_RUNTIME:-/opt/worldwalker/runtime}"
VENV="${WORLDWALKER_NAV_VENV:-$RUNTIME/navigation-venv}"
export PATH="$VENV/bin:$PATH"
export LD_LIBRARY_PATH="$VENV/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
export EGL_PLATFORM=surfaceless
export LIBGL_ALWAYS_SOFTWARE=1
export MESA_LOADER_DRIVER_OVERRIDE=llvmpipe
export HABITAT_SIM_GPU_DEVICE_ID=-1
export MAGNUM_LOG=quiet
export HABITAT_SIM_LOG=quiet
export WORLDWALKER_VLLM_IMAGE_FORMAT="${WORLDWALKER_VLLM_IMAGE_FORMAT:-JPG}"
export WORLDWALKER_VLLM_IMAGE_QUALITY="${WORLDWALKER_VLLM_IMAGE_QUALITY:-90}"
export WORLDWALKER_VLLM_MODEL_NAME="${WORLDWALKER_VLLM_MODEL_NAME:-Qwen3.6-35B}"
export WORLDWALKER_VLLM_SERVER_URLS="${WORLDWALKER_VLLM_SERVER_URLS:-http://127.0.0.1:28900}"
exec "$VENV/bin/python" -m worldwalker_harness.console.app \
  --backend "${DEMO_BACKEND:-all}" --port "$PORT" "${@:2}"
