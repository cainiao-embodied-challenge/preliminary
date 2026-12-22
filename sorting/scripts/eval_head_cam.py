from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import sapien
import yaml

ROBOTWIN_ROOT = Path(__file__).resolve().parents[1]
ROBOT_CONFIG = ROBOTWIN_ROOT / "assets" / "embodiments" / "aloha-agilex" / "config.yml"

DEFAULT_EVAL_HEAD_CAM = "stockwide"
SCENE_PRESET_VALUES = {"scene", "default", "off", "none", "0", "false"}


def resolve_eval_head_preset() -> str:
    raw = os.environ.get("EVAL_HEAD_CAM")
    if raw is None or not raw.strip():
        return DEFAULT_EVAL_HEAD_CAM
    preset = raw.strip()
    if preset.lower() in SCENE_PRESET_VALUES:
        return ""
    return preset


def set_unified_head(env, preset: str) -> None:
    cam = env.cameras.static_camera_list[env.cameras.head_camera_id]
    bias = env.table_z_bias
    if preset in ("stock", "stockwide"):
        with open(ROBOT_CONFIG, "r", encoding="utf-8") as f:
            rc = yaml.load(f, Loader=yaml.FullLoader)
        hc = [c for c in rc["static_camera_list"] if c["name"] == "head_camera"][0]
        cam.set_fovy(np.deg2rad(37 if preset == "stock" else 70), True)
        pos = np.array(hc["position"]) + np.array([0, 0, bias])
        forward = np.array(hc["forward"], dtype=float)
        left = np.array(hc["left"], dtype=float)
    elif preset == "crate":
        cam.set_fovy(np.deg2rad(48), True)
        pos = np.array([0.0, -0.55, 2.05 + bias])
        forward = np.array([0.0, 0.39, -1.31])
        left = np.array([-1.0, 0.0, 0.0])
    else:
        cam.set_fovy(np.deg2rad(55), True)
        pos = np.array([-0.66, -0.98, 1.70 + bias])
        forward = np.array([0.10, -0.24, 0.88 + bias]) - pos
        left = np.array([-forward[1], forward[0], 0.0])
    forward = forward / np.linalg.norm(forward)
    left = left / np.linalg.norm(left)
    mat = np.eye(4)
    mat[:3, :3] = np.stack([forward, left, np.cross(forward, left)], axis=1)
    mat[:3, 3] = pos
    cam.entity.set_pose(sapien.Pose(mat))


def wrap_setup_demo_with_eval_head(task_env, args=None) -> None:
    preset = resolve_eval_head_preset()
    if not preset:
        return
    orig_setup_demo = task_env.setup_demo

    def setup_demo(**kwargs):
        orig_setup_demo(**kwargs)
        set_unified_head(task_env, preset)

    task_env.setup_demo = setup_demo
