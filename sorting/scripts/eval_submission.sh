#!/usr/bin/env bash
# One-click evaluation wrapper for LeRobot PI05 checkpoints.
# Usage: bash scripts/eval_submission.sh --model-path /path/to/checkpoint [--infer-params infer_params.yaml]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${EVAL_SUBMISSION_PYTHON:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
    if command -v python3 >/dev/null 2>&1; then
        PYTHON_BIN="$(command -v python3)"
    else
        PYTHON_BIN="$(command -v python)"
    fi
fi

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/eval_submission.py" "$@"
