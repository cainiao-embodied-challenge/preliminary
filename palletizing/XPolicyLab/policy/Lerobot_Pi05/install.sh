#!/bin/bash
set -euo pipefail

# Eval-only adapter. The policy side runs in the lerobot-py312 conda env, which
# must already provide:
#   - PyTorch for your GPU (NVIDIA CUDA, or AMD ROCm via torch.cuda-on-HIP)
#   - lerobot >= 0.7.1 (PI05Policy, PI05Config, make_pre_post_processors)
#   - transformers 5.x (stock; NO 4.53.2 pin and NO siglip/transformers patch)
#   - numpy, pyyaml, opencv-python (cv2)
# The sim client runs in RoboTwin_py310 (sapien 3.0.0b1). Transport is legacy_tcp
# (stdlib socket + json/base64 + numpy); websockets/msgpack are NOT required.
#
# Install XPolicyLab itself so `XPolicyLab.policy.Lerobot_Pi05.model` and
# `client_server.tcp` resolve in the policy env (the server also sets PYTHONPATH).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

python -m pip install -e "${XPL_ROOT}"