"""Lerobot_Pi05 adapter for palletizing_v3 (single-arm UR5 suction, 7-dim).

Wraps the verified ``policies.pallet_v3_pi05_core.Pi05Core`` (stock lerobot 0.7.1
``PI05Policy.from_pretrained`` + ``make_pre_post_processors``). The 10 Hz <-> 60 Hz
rhythm gate lives on the env client (``scripts/eval_policy_pallet.py``); this side
is one request = one chunk of ``n_exec`` absolute joint + binary-vacuum rows.

Eval-only. Transport is legacy_tcp because lerobot-py312 lacks websockets/msgpack.
No transformers patching and no aloha robot_type: the core builds the training-time
tensors itself. Images arrive already decoded to RGB by the policy server, so this
adapter never swaps channels (XPolicyLab AGENTS.md).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import (
    get_action_dim,
    get_robot_action_dim_info,
    pack_robot_state,
)
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root

from policies.pallet_v3_pi05_core import Pi05Core

# model.py lives at XPolicyLab/policy/Lerobot_Pi05/model.py; parents[2] is the
# XPolicyLab checkout. Imports of XPolicyLab.* / policies.* resolve through the
# PYTHONPATH the server script sets (BENCH_ROOT:XPL_ROOT), like demo_policy.
XPL_ROOT = Path(__file__).resolve().parents[2]


def _has_model_weights(directory: Path) -> bool:
    return (directory / "config.json").is_file() and (directory / "model.safetensors").is_file()


def resolve_lerobot_model_dir(raw_path: str) -> Path:
    """Drill a LeRobot run dir down to the pretrained_model checkpoint dir."""
    path = Path(str(raw_path)).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"LeRobot checkpoint path does not exist: {path}")
    path = path.resolve()
    if path.is_file():
        path = path.parent
    if _has_model_weights(path):
        return path
    pretrained = path / "pretrained_model"
    if _has_model_weights(pretrained):
        return pretrained
    model_dirs: list[Path] = []
    for candidate in path.rglob("config.json"):
        directory = candidate.parent
        if directory == path:
            continue
        if _has_model_weights(directory):
            model_dirs.append(directory)
    if not model_dirs:
        raise FileNotFoundError(
            f"No LeRobot model checkpoint (config.json + model.safetensors) found under: {path}"
        )

    def _sort_key(directory: Path) -> tuple[int, int, str]:
        step = -1
        for part in directory.parts:
            match = re.search(r"(\d+)", part)
            if match and part not in {"pretrained_model"}:
                step = max(step, int(match.group(1)))
        named_last = 1 if any(part in {"last", "best", "final"} for part in directory.parts) else 0
        return (named_last, step, str(directory))

    return max(model_dirs, key=_sort_key)


def _feature_type(feature: Any) -> str:
    feature_type = getattr(feature, "type", None)
    if feature_type is None and isinstance(feature, dict):
        feature_type = feature.get("type")
    if feature_type is None:
        return ""
    return str(getattr(feature_type, "value", feature_type)).upper()


def _resolve_device(requested: Any) -> torch.device:
    """cuda-on-HIP: torch.cuda.is_available() covers both CUDA and ROCm builds."""
    raw = str(requested or "").strip().lower()
    if raw in ("", "auto", "null", "none"):
        raw = os.environ.get("LEROBOT_PI05_DEVICE", "").strip().lower()
    if raw in ("", "auto", "null", "none"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if raw.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device '{raw}' but torch.cuda.is_available() is False")
    return torch.device(raw)


def _clean_cameras(value: Any) -> list[str]:
    if isinstance(value, str):
        items = [item.strip() for item in value.split(",") if item.strip()]
    elif isinstance(value, (list, tuple)):
        items = [str(item).strip() for item in value if str(item).strip()]
    else:
        items = []
    # Accept both the wire name (cam_head) and the core name (head).
    return [item[4:] if item.startswith("cam_") else item for item in items]


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict[str, Any]):
        self.model_cfg = model_cfg
        self.action_type = model_cfg["action_type"]
        self.env_cfg_type = model_cfg["env_cfg_type"]
        self.task_name = model_cfg.get("task_name")
        if self.action_type != "joint":
            raise ValueError(f"Lerobot_Pi05 palletizing adapter supports action_type=joint only, got {self.action_type!r}")

        self.robot_action_dim_info = get_robot_action_dim_info(self.env_cfg_type)
        self.action_dim = get_action_dim(self.env_cfg_type)  # 7 for single_ur5_suction

        # The checkpoint's QUANTILES postprocessor is authoritative for action
        # unnormalization; an external norm_stats override would silently diverge.
        norm_stats = model_cfg.get("norm_stats") or os.environ.get("LEROBOT_PI05_NORM_STATS")
        if norm_stats and str(norm_stats).strip().lower() not in ("", "none", "null"):
            raise ValueError(
                "norm_stats override is rejected: the checkpoint QUANTILES postprocessor is authoritative"
            )

        checkpoints_dir = XPL_ROOT / "checkpoints"
        root = resolve_checkpoint_root(
            model_cfg, checkpoints_dir, policy_dir=Path(__file__).resolve().parent, must_exist=False
        )
        model_dir = resolve_lerobot_model_dir(str(root))
        cfg_json = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        if cfg_json.get("type") != "pi05":
            raise ValueError(f"Checkpoint config type is {cfg_json.get('type')!r}, expected 'pi05': {model_dir}")

        device = _resolve_device(model_cfg.get("device"))
        dtype = model_cfg.get("dtype") or os.environ.get("LEROBOT_PI05_DTYPE")
        if str(dtype).strip().lower() in ("", "auto", "none", "null"):
            dtype = None

        # n_exec: action_chunk_steps rows returned per inference. 0 => checkpoint
        # n_action_steps; clamp to 1..chunk_size (Pi05Core re-validates).
        chunk_size = int(cfg_json.get("chunk_size", 50))
        n_action_steps = int(cfg_json.get("n_action_steps", 10))
        requested = model_cfg.get("action_chunk_steps")
        if requested is None:
            requested = os.environ.get("LEROBOT_PI05_ACTION_CHUNK_STEPS", 0)
        requested = int(requested)
        n_exec = n_action_steps if requested <= 0 else requested
        n_exec = max(1, min(n_exec, chunk_size))

        cameras = self._resolve_cameras(cfg_json, model_cfg)
        if not cameras:
            raise ValueError(f"No VISUAL input features found in checkpoint config: {model_dir}")

        self.core = Pi05Core(
            checkpoint=str(model_dir), device=str(device), n_exec=n_exec,
            cameras=cameras, dtype=dtype,
        )
        self.model = self.core
        self._observation: tuple[dict, list] | None = None
        self._case_meta: dict[str, Any] = {}
        print(
            f"[Lerobot_Pi05] model_dir={model_dir} device={device} dtype={self.core.info()['dtype']} "
            f"n_exec={n_exec} chunk_size={chunk_size} cameras={list(cameras)} action_dim={self.action_dim}",
            flush=True,
        )

    def _resolve_cameras(self, cfg_json: dict, model_cfg: dict) -> tuple[str, ...]:
        visual = [
            key for key, feature in cfg_json.get("input_features", {}).items()
            if _feature_type(feature) == "VISUAL"
        ]
        # LeRobot pi05 pads unused image slots with placeholder empty_camera_*
        # features; the preprocessor fills them internally, so they are not real
        # cameras and the verified Pi05Core never feeds them explicitly.
        derived = tuple(
            name for name in (key.split("observation.images.")[-1] for key in visual)
            if not name.startswith("empty_camera")
        )
        explicit = _clean_cameras(model_cfg.get("cameras") or os.environ.get("LEROBOT_PI05_CAMERAS"))
        if explicit:
            missing = [name for name in explicit if name not in derived]
            if missing:
                raise ValueError(f"Requested cameras {missing} not in checkpoint VISUAL features {derived}")
            return tuple(explicit)
        return derived

    def prepare_case(self, case_meta: dict[str, Any] | None = None) -> None:
        meta = dict(case_meta or {})
        self._case_meta = meta
        if "qlimits" not in meta:
            raise ValueError("prepare_case requires qlimits (6,2) from the env client")
        self.core.configure({
            "seed": int(meta.get("seed", 0)),
            "qlimits": meta["qlimits"],
            "variant": meta.get("variant"),
            "instruction": meta.get("instruction", ""),
        })
        print(
            f"[Lerobot_Pi05] prepare_case task={meta.get('task_name', self.task_name)} "
            f"variant={meta.get('variant')} seed={meta.get('seed')} "
            f"instruction={meta.get('instruction', '')!r}",
            flush=True,
        )

    def reset(self) -> None:
        self._observation = None
        self.core.reset()

    def update_obs(self, obs: dict[str, Any]) -> None:
        state = pack_robot_state(
            obs, self.action_type, self.robot_action_dim_info, source_type="obs"
        ).astype(np.float32)
        vision = obs.get("vision", {}) or {}
        images = []
        for name in self.core.cameras:
            camera = vision.get(f"cam_{name}")
            if camera is None:
                camera = vision.get(name)
            if camera is None:
                raise KeyError(f"Observation missing camera 'cam_{name}' (have {list(vision)})")
            color = camera.get("color") if isinstance(camera, dict) else camera
            if color is None:
                raise KeyError(f"Camera 'cam_{name}' has no color field")
            # Server-decoded RGB; decoded arrays can be read-only views, so copy.
            images.append(np.array(color, copy=True))
        header = {
            "qpos": state[:6],
            "vacuum": state[6:7],
            "instruction": obs.get("instruction") or "",
        }
        self._observation = (header, images)

    def update_obs_batch(self, obs_list: list[dict[str, Any]]) -> None:
        if not obs_list:
            raise ValueError("update_obs_batch received an empty observation list")
        self.update_obs(obs_list[0])

    def get_action(self, **kwargs: Any) -> list[dict[str, np.ndarray]]:
        if self._observation is None:
            raise AssertionError("update_obs must precede get_action")
        header, images = self._observation
        restored = self.core.infer(header, images)  # (n_exec, 7), legalized
        return [
            {
                "arm_joint_state": np.asarray(row[:6], dtype=np.float32),
                "ee_joint_state": np.asarray(row[6:7], dtype=np.float32),
            }
            for row in restored
        ]

    def get_action_batch(self, env_idx_list: list[int] | None = None, **kwargs: Any):
        return [self.get_action(**kwargs)]

    def on_trial_end(self, trial_metadata: dict[str, Any] | None = None) -> None:
        metadata = dict(trial_metadata or {})
        print(
            f"[Lerobot_Pi05] trial_end task={metadata.get('task_name', self.task_name)} "
            f"seed={metadata.get('seed')} success={metadata.get('success')} "
            f"stats={self.core.stats()}",
            flush=True,
        )

    def trial_end(self, trial_metadata: dict[str, Any] | None = None) -> None:
        self.on_trial_end(trial_metadata)

    def stats(self) -> dict[str, Any]:
        return self.core.stats()

    def info(self) -> dict[str, Any]:
        return self.core.info()