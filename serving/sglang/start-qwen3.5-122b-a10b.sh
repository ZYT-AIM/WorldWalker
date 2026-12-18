#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODEL_ID=qwen3.5-122b-a10b
MODEL_DIRECTORY=Qwen3.5-122B-A10B
DEFAULT_TP=8
DEFAULT_PORT=5001
DEFAULT_TEMPLATE="templates/qwen3.5-122b-preserve-thinking.jinja"
source "${HERE}/../sglang_common.sh" "$@"
