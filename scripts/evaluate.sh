#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
exec python3 -m worldwalker_harness.evaluation.runner "$@"
