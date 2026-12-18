#!/usr/bin/env bash
set -euo pipefail
dry_run=0
if [[ "${1:-}" == --dry-run ]]; then dry_run=1; shift; fi
REPO=$(cd "${HERE}/../.." && pwd)
model_root="${WORLDWALKER_MODEL_ROOT:-${REPO}/../../models}"
model_path="${VLN_SGLANG_MODEL_PATH:-${model_root}/${MODEL_DIRECTORY}}"
served_model="${VLN_SGLANG_SERVED_MODEL:-${MODEL_ID}}"
tp="${VLN_SGLANG_TP_SIZE:-${DEFAULT_TP}}"
dp="${VLN_SGLANG_DP_SIZE:-1}"
port="${VLN_SGLANG_PORT:-${DEFAULT_PORT}}"
[[ "$tp" =~ ^[1-9][0-9]*$ && "$dp" =~ ^[1-9][0-9]*$ && "$port" =~ ^[1-9][0-9]*$ ]] || {
    echo 'TP, DP and port must be positive integers' >&2; exit 2;
}
template=
if [[ -n "${DEFAULT_TEMPLATE}" ]]; then template="${HERE}/${DEFAULT_TEMPLATE}"; fi
template="${VLN_SGLANG_CHAT_TEMPLATE-${template}}"
cmd=("${VLN_SGLANG_PYTHON:-python3}" -u -m sglang.launch_server
    --model-path "$model_path" --served-model-name "$served_model"
    --host "${VLN_SGLANG_HOST:-0.0.0.0}" --port "$port" --tp-size "$tp" --dp-size "$dp"
    --context-length "${VLN_SGLANG_CONTEXT_LENGTH:-262144}"
    --mem-fraction-static "${VLN_SGLANG_MEM_FRACTION:-0.8}"
    --reasoning-parser qwen3 --tool-call-parser qwen3_coder
    --enable-metrics --enable-cache-report)
if [[ -n "$template" ]]; then cmd+=(--chat-template "$template"); fi
if [[ "$MODEL_ID" == qwen3.5-122b-a10b && "$served_model" == WorldWalker-122B-A10B ]]; then
    cmd+=(--image-processor-backend=pil)
fi
cmd+=("$@")
if (( dry_run )); then printf '%q ' "${cmd[@]}"; printf '\n'; exit 0; fi
[[ -d "$model_path" ]] || { echo "Model directory does not exist: $model_path" >&2; exit 2; }
export NO_PROXY="localhost,127.0.0.1,0.0.0.0,::1${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY" PYTHONDONTWRITEBYTECODE=1
cache_dir="${VLN_SGLANG_LOCAL_CACHE:-${TMPDIR:-/tmp}/worldwalker-sglang-${MODEL_ID}-${port}}"
for key in TMPDIR XDG_CACHE_HOME HF_HOME TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR CUDA_CACHE_PATH PYTORCH_KERNEL_CACHE_PATH TORCH_EXTENSIONS_DIR FLASHINFER_WORKSPACE_BASE SGLANG_CACHE_DIR; do
    lower=$(printf '%s' "$key" | tr '[:upper:]' '[:lower:]')
    export "$key=$cache_dir/$lower"
    mkdir -p "$cache_dir/$lower"
done
if [[ -n "${VLN_TRITON_CACHE_DIR:-}" ]]; then export TRITON_CACHE_DIR="$VLN_TRITON_CACHE_DIR"; mkdir -p "$TRITON_CACHE_DIR"; fi
if [[ -n "${VLN_TORCHINDUCTOR_CACHE_DIR:-}" ]]; then export TORCHINDUCTOR_CACHE_DIR="$VLN_TORCHINDUCTOR_CACHE_DIR"; mkdir -p "$TORCHINDUCTOR_CACHE_DIR"; fi
exec "${cmd[@]}"
