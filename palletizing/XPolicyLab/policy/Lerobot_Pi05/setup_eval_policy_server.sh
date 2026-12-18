#!/bin/bash
set -euo pipefail

bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
action_type=$5
seed=$6
policy_gpu_id=$7
policy_env=${8:-auto}
policy_server_port=$9
policy_server_host=${10:-"localhost"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"

policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"
action_dim=$(bash "${UTILS_DIR}/get_action_dim.sh" "${BENCH_ROOT}" "${env_cfg_type}")

# Probe for a Python with torch + the stock lerobot PI05 pipeline. Unlike the
# induction reference this does NOT require transformers==4.53.2 or the bundled
# siglip patches: Pi05Core uses lerobot 0.7.1 from_pretrained + processors as-is.
resolve_lerobot_python() {
    local candidates=()
    local conda_base=""
    if command -v conda >/dev/null 2>&1; then
        conda_base="$(conda info --base 2>/dev/null || true)"
    fi
    if [[ -z "${conda_base}" && -n "${CONDA_PREFIX:-}" ]]; then
        conda_base="${CONDA_PREFIX%/envs/*}"
    fi

    if [[ -n "${LEROBOT_PI05_PYTHON:-}" ]]; then
        candidates+=("${LEROBOT_PI05_PYTHON}")
    fi
    if [[ -n "${policy_env}" && "${policy_env}" != "auto" && "${policy_env}" != "uv" && "${policy_env}" != "lerobot" ]]; then
        if [[ -d "${policy_env}" ]]; then
            candidates+=("${policy_env}/bin/python" "${policy_env}/.venv/bin/python")
        elif [[ -x "${policy_env}" ]]; then
            candidates+=("${policy_env}")
        elif [[ -n "${conda_base}" ]]; then
            candidates+=("${conda_base}/envs/${policy_env}/bin/python")
            candidates+=("${HOME}/.conda/envs/${policy_env}/bin/python")
        fi
    fi
    if [[ -n "${LEROBOT_PI05_VENV:-}" ]]; then
        candidates+=("${LEROBOT_PI05_VENV}/bin/python" "${LEROBOT_PI05_VENV}/.venv/bin/python")
    fi
    candidates+=("${SCRIPT_DIR}/.venv/bin/python")
    while IFS= read -r candidate; do
        candidates+=("${candidate}")
    done < <(find "${XPL_ROOT}/policy" -maxdepth 7 -path "*/.venv/bin/python" -type f 2>/dev/null | sort | head -40)
    if [[ -n "${conda_base}" ]]; then
        for candidate in "${conda_base}"/envs/*/bin/python "${HOME}"/.conda/envs/*/bin/python; do
            [[ -x "${candidate}" ]] && candidates+=("${candidate}")
        done
    fi
    if command -v python3 >/dev/null 2>&1; then candidates+=("$(command -v python3)"); fi
    if command -v python >/dev/null 2>&1; then candidates+=("$(command -v python)"); fi

    local py
    for py in "${candidates[@]}"; do
        if [[ -n "${py}" && -x "${py}" ]]; then
            if "${py}" -c '
import re
import sys
import torch
import lerobot
from lerobot.policies.factory import make_pre_post_processors  # noqa: F401
from lerobot.policies.pi05.configuration_pi05 import PI05Config  # noqa: F401
from lerobot.policies.pi05.modeling_pi05 import PI05Policy  # noqa: F401
match = re.match(r"^(\d+)\.(\d+)\.(\d+)", lerobot.__version__)
if not match or tuple(int(x) for x in match.groups()) < (0, 7, 1):
    sys.exit(1)
' >/dev/null 2>&1; then
                echo "${py}"
                return 0
            fi
        fi
    done
    return 1
}

if ! PYTHON_BIN="$(resolve_lerobot_python)"; then
    echo "[SERVER][ERROR] No Python environment with torch + lerobot PI05 found." >&2
    echo "[SERVER][ERROR] Set LEROBOT_PI05_PYTHON=/path/to/python (or LEROBOT_PI05_VENV=/path/to/venv)." >&2
    echo "[SERVER][ERROR] The environment must provide PyTorch for your GPU (CUDA or ROCm) and lerobot>=0.7.1 (PI05Policy + make_pre_post_processors). No transformers patch is required." >&2
    exit 1
fi

echo "[SERVER] python=${PYTHON_BIN}"
"${PYTHON_BIN}" - <<'PY'
import torch
print(f"[SERVER] torch={torch.__version__} cuda_available={torch.cuda.is_available()} "
      f"cuda_version={torch.version.cuda} hip_version={getattr(torch.version, 'hip', None)}")
PY

echo "[SERVER] policy=${policy_name}, task=${task_name}, port=${policy_server_port}, action_dim=${action_dim}"
echo "[SERVER] gpu=${policy_gpu_id} device=${LEROBOT_PI05_DEVICE:-auto} dtype=${LEROBOT_PI05_DTYPE:-auto}"

OVERRIDES=(
    "port=${policy_server_port}"
    "host=${policy_server_host}"
    "bench_name=${bench_name}"
    "task_name=${task_name}"
    "ckpt_name=${ckpt_name}"
    "env_cfg_type=${env_cfg_type}"
    "seed=${seed}"
    "policy_name=${policy_name}"
    "action_type=${action_type}"
    "action_dim=${action_dim}"
    "protocol=legacy_tcp"
)

append_env_override() {
    local key=$1
    local env_name=$2
    local value="${!env_name:-}"
    if [[ -n "${value}" ]]; then
        OVERRIDES+=("${key}=${value}")
    fi
}

if [[ -n "${LEROBOT_PI05_MODEL_PATH:-}" ]]; then
    OVERRIDES+=("model_path=${LEROBOT_PI05_MODEL_PATH}")
fi
append_env_override "dtype" "LEROBOT_PI05_DTYPE"
append_env_override "action_chunk_steps" "LEROBOT_PI05_ACTION_CHUNK_STEPS"
append_env_override "norm_stats" "LEROBOT_PI05_NORM_STATS"
append_env_override "tokenizer_path" "LEROBOT_PI05_TOKENIZER_PATH"
append_env_override "device" "LEROBOT_PI05_DEVICE"
append_env_override "cameras" "LEROBOT_PI05_CAMERAS"

GPU_ENV=()
if [[ -n "${policy_gpu_id}" && "${policy_gpu_id}" != "auto" && "${policy_gpu_id}" != "none" && "${policy_gpu_id}" != "-1" ]]; then
    # CUDA_VISIBLE_DEVICES is honored by NVIDIA CUDA and modern ROCm builds;
    # HIP_VISIBLE_DEVICES covers ROCm stacks that only read the HIP variable.
    GPU_ENV=("CUDA_VISIBLE_DEVICES=${policy_gpu_id}" "HIP_VISIBLE_DEVICES=${policy_gpu_id}")
fi
# HSA_OVERRIDE_GFX_VERSION (e.g. 11.0.0 for gfx1100 / Radeon Pro 7900) is passed
# through from the caller's environment if set; it is never defaulted here.
if [[ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
    GPU_ENV+=("HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION}")
fi

exec env \
    ${GPU_ENV[@]+"${GPU_ENV[@]}"} \
    PYTHONUNBUFFERED=1 \
    PYTHONWARNINGS=ignore::UserWarning \
    PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}:${PYTHONPATH:-}" \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    "${PYTHON_BIN}" "${XPL_ROOT}/setup_policy_server.py" \
        --config_path "${yaml_file}" \
        --overrides "${OVERRIDES[@]}"