#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODEL_ID=qwen3.6-35b-a3b
MODEL_DIRECTORY=Qwen3.6-35B-A3B
DEFAULT_TP=8
DEFAULT_PORT=5002
DEFAULT_TEMPLATE=""
source "${HERE}/../sglang_common.sh" "$@"
