#!/usr/bin/env python
# coding: utf-8
"""LeRobot 0.7.x PI05 policy adapter for RoboTwin XPolicyLab evaluation.

Uses the stock LeRobot PI05 path (``PI05Policy.from_pretrained`` +
``make_pre_post_processors``) on PyTorch/ROCm or CUDA.  No transformers source
patching and no manual state-dict key rewriting are involved.
"""
from __future__ import annotations

import os
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import (
    get_robot_action_dim_info,
    pack_robot_state,
)


_DTYPES = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp32": torch.float32,
    "float32": torch.float32,
    "float": torch.float32,
}
_FALLBACK_CAMERAS = ["cam_head", "cam_left_wrist", "cam_right_wrist", "cam_third_view"]


def _is_auto(value: Any) -> bool:
    return value is None or str(value).strip().lower() in ("", "auto", "null", "none")


def _normalize_dtype(value: str) -> torch.dtype:
    lowered = value.strip().lower()
    if lowered not in _DTYPES:
        raise ValueError(f"Unsupported dtype '{value}'. Use bfloat16 (bf16) or float32 (fp32).")
    return _DTYPES[lowered]


def _has_model_weights(directory: Path) -> bool:
    return (directory / "config.json").is_file() and (directory / "model.safetensors").is_file()


def resolve_lerobot_model_dir(raw_path: str) -> Path:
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

    # LeRobot training output layout:
    #   <output>/checkpoints/<step>/pretrained_model/{config.json, model.safetensors, ...}
    #   <output>/checkpoints/last/pretrained_model/...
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
        parts = directory.parts
        step = -1
        for part in parts:
            match = re.search(r"(\d+)", part)
            if match and part not in {"pretrained_model"}:
                step = max(step, int(match.group(1)))
        named_last = 1 if any(part in {"last", "best", "final"} for part in parts) else 0
        return (named_last, step, str(directory))

    return max(model_dirs, key=_sort_key)


def _feature_type(feature: Any) -> str:
    feature_type = getattr(feature, "type", None)
    if feature_type is None and isinstance(feature, dict):
        feature_type = feature.get("type")
    if feature_type is None:
        return ""
    return str(getattr(feature_type, "value", feature_type)).upper()


def _camera_for_key(key: str) -> str | None:
    lowered = key.lower()
    if "third" in lowered or "overview" in lowered:
        return "cam_third_view"
    if "left" in lowered:
        return "cam_left_wrist"
    if "right" in lowered:
        return "cam_right_wrist"
    if any(token in lowered for token in ("base", "head", "high", "top", "front", "main")):
        return "cam_head"
    return None


def _clean_cameras(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        items = [item.strip() for item in value.split(",") if item.strip()]
    elif isinstance(value, (list, tuple)):
        items = [str(item).strip() for item in value if str(item).strip()]
    else:
        items = []
    return [item if item.startswith("cam_") else f"cam_{item}" for item in items]


def _rotations_to_rgb(image: Any) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.stack([array, array, array], axis=-1)
    if array.ndim == 3 and array.shape[0] == 3 and array.shape[-1] != 3:
        array = np.transpose(array, (1, 2, 0))
    if array.ndim == 3 and array.shape[-1] == 4:
        array = array[..., :3]
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"Expected an RGB image, got shape {array.shape}")
    if array.dtype != np.uint8:
        array = np.clip(array, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(array)


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict[str, Any]):
        super().__init__()
        self.model_cfg = dict(model_cfg)
        self.task_name = self.model_cfg.get("task_name")
        self.env_cfg_type = self.model_cfg.get("env_cfg_type")
        self.action_type = str(self.model_cfg.get("action_type", "joint"))
        self.action_dim = int(self.model_cfg.get("action_dim") or 14)
        self.robot_action_dim_info = (
            get_robot_action_dim_info(self.env_cfg_type)
            if self.env_cfg_type not in (None, "", "null")
            else None
        )
        self._base_seed = int(self.model_cfg.get("seed") or 0)
        self._case_meta: dict[str, Any] = {}
        self._observation: dict[str, Any] | None = None
        self._observation_batch: list[dict[str, Any]] | None = None
        self._latest_env_idx = 0
        self._episode_printed = False
        requested_chunk = self.model_cfg.get("action_chunk_steps")
        if _is_auto(requested_chunk):
            requested_chunk = os.environ.get("LEROBOT_PI05_ACTION_CHUNK_STEPS")
        self._action_chunk_steps = int(requested_chunk or 0)

        model_path = (
            self.model_cfg.get("model_path")
            or os.environ.get("LEROBOT_PI05_MODEL_PATH")
        )
        if not model_path:
            raise ValueError(
                "model_path is required. Pass --overrides model_path=/path/to/lerobot/checkpoint "
                "or set LEROBOT_PI05_MODEL_PATH."
            )
        self.model_dir = resolve_lerobot_model_dir(str(model_path))
        self.device = self._resolve_device(self.model_cfg.get("device"))
        self._load_policy()
        self._build_camera_mapping()
        self._seed_everything(self._base_seed)

    @staticmethod
    def _resolve_device(requested: Any) -> torch.device:
        raw = str(requested or "").strip().lower()
        if _is_auto(raw):
            raw = os.environ.get("LEROBOT_PI05_DEVICE", "").strip().lower()
        if _is_auto(raw):
            if torch.cuda.is_available():
                return torch.device("cuda")
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        if raw.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"Requested device '{raw}' but torch.cuda.is_available() is False")
        return torch.device(raw)

    def _config_action_dim(self) -> int:
        features = getattr(self.policy.config, "output_features", None) or {}
        feature = features.get("action") if isinstance(features, dict) else None
        shape = getattr(feature, "shape", None)
        if shape is None and isinstance(feature, dict):
            shape = feature.get("shape")
        if shape:
            return int(shape[-1])
        return self.action_dim

    def _load_policy(self) -> None:
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05.configuration_pi05 import PI05Config
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy

        norm_stats = self.model_cfg.get("norm_stats") or os.environ.get("LEROBOT_PI05_NORM_STATS")
        if not _is_auto(norm_stats):
            raise ValueError(
                "norm_stats override is rejected: the checkpoint's policy_postprocessor.json/"
                "safetensors is authoritative in LeRobot 0.7.x."
            )
        tokenizer_path = self.model_cfg.get("tokenizer_path") or os.environ.get(
            "LEROBOT_PI05_TOKENIZER_PATH"
        )
        if not _is_auto(tokenizer_path):
            print(
                f"[Lerobot_Pi05][WARN] tokenizer_path={tokenizer_path} is ignored; "
                "LeRobot 0.7.x loads the tokenizer bundled with the checkpoint",
                flush=True,
            )

        try:
            cfg = PI05Config.from_pretrained(str(self.model_dir), local_files_only=True)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load LeRobot PI05 config from {self.model_dir}: {exc}"
            ) from exc
        if not isinstance(cfg, PI05Config):
            raise RuntimeError(
                f"Checkpoint at {self.model_dir} is not a LeRobot PI05 checkpoint "
                f"(config type={getattr(cfg, 'type', None)!r})."
            )

        dtype_raw = self.model_cfg.get("dtype") or os.environ.get("LEROBOT_PI05_DTYPE")
        if not _is_auto(dtype_raw):
            cfg.dtype = _normalize_dtype(str(dtype_raw))
        cfg.device = str(self.device)

        try:
            policy = PI05Policy.from_pretrained(
                str(self.model_dir),
                config=cfg,
                local_files_only=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load stock LeRobot 0.7.x PI05 policy from {self.model_dir}: {exc}"
            ) from exc
        policy.to(self.device).eval()
        self.policy = policy
        self.model = policy

        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=self.policy.config,
            pretrained_path=str(self.model_dir),
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )

        self._policy_action_dim = self._config_action_dim()
        if self._policy_action_dim != self.action_dim:
            raise RuntimeError(
                f"Checkpoint action dim {self._policy_action_dim} does not match "
                f"evaluation action_dim {self.action_dim}."
            )
        if self._action_chunk_steps <= 0:
            self._action_chunk_steps = int(
                getattr(self.policy.config, "n_action_steps", 0)
                or getattr(self.policy.config, "chunk_size", 50)
                or 50
            )
        chunk_cap = int(getattr(self.policy.config, "chunk_size", 50) or 50)
        self._action_chunk_steps = max(1, min(self._action_chunk_steps, chunk_cap))

        print(
            f"[Lerobot_Pi05] loaded {self.model_dir} device={self.device} "
            f"dtype={self.policy.config.dtype} chunk_size={chunk_cap} "
            f"action_chunk_steps={self._action_chunk_steps} action_dim={self._policy_action_dim}",
            flush=True,
        )

    def _build_camera_mapping(self) -> None:
        rename_map: dict[str, str] = {}
        for step in self.preprocessor.steps:
            candidate = getattr(step, "rename_map", None)
            if isinstance(candidate, dict) and candidate:
                rename_map.update(candidate)
        reverse_rename = {target: source for source, target in rename_map.items()}

        visual_keys = [
            key
            for key, feature in self.policy.config.input_features.items()
            if _feature_type(feature) == "VISUAL"
        ]
        explicit_cameras = _clean_cameras(
            self.model_cfg.get("cameras") or os.environ.get("LEROBOT_PI05_CAMERAS")
        )

        self._image_map: list[tuple[str, str]] = []
        for index, target_key in enumerate(visual_keys):
            if "empty_camera" in target_key.lower():
                continue
            source_key = reverse_rename.get(target_key, target_key)
            camera = explicit_cameras[index] if index < len(explicit_cameras) else None
            if camera is None:
                camera = _camera_for_key(target_key) or _camera_for_key(source_key)
            if camera is None and index < len(_FALLBACK_CAMERAS):
                camera = _FALLBACK_CAMERAS[index]
            if camera is None:
                raise RuntimeError(
                    f"Cannot map visual feature '{target_key}' to a RoboTwin camera; "
                    "pass --cameras in the same order as checkpoint VISUAL features."
                )
            self._image_map.append((source_key, camera))

        if not self._image_map:
            raise RuntimeError(f"Checkpoint has no usable VISUAL input features: {self.model_dir}")
        print(
            f"[Lerobot_Pi05] camera mapping: {self._image_map}, "
            f"rename_map={rename_map or '{}'}",
            flush=True,
        )

    def _seed_everything(self, seed: int) -> None:
        seed = int(seed) & 0x7FFFFFFF
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def prepare_case(self, case_meta: dict[str, Any] | None = None) -> None:
        self._case_meta = dict(case_meta or {})
        episode_seed = int(self._case_meta.get("seed", 0)) + self._base_seed
        self._seed_everything(episode_seed)
        self._episode_printed = False
        print(
            f"[Lerobot_Pi05] prepare_case task={self._case_meta.get('task_name', self.task_name)} "
            f"seed={self._case_meta.get('seed')} episode_seed={episode_seed} "
            f"instruction={self._case_meta.get('instruction', '')!r}",
            flush=True,
        )

    def reset(self) -> None:
        self._observation = None
        self._observation_batch = None
        self._episode_printed = False
        self.policy.reset()

    def update_obs(self, obs: dict[str, Any]) -> None:
        self._observation = self._encode_obs(obs)
        self._observation_batch = None
        self._latest_env_idx = int(obs.get("env_idx", 0))
        self._current_env_idx = self._latest_env_idx

    def update_obs_batch(self, obs_list: list[dict[str, Any]]) -> None:
        if not obs_list:
            raise ValueError("update_obs_batch received an empty observation list")
        self._observation_batch = [self._encode_obs(obs) for obs in obs_list]
        self._latest_env_idx = int(obs_list[0].get("env_idx", 0))
        self._observation = self._observation_batch[0]

    def _encode_obs(self, obs: dict[str, Any]) -> dict[str, Any]:
        if self.robot_action_dim_info is None:
            raise ValueError(
                "env_cfg_type is required to pack the 14-dim LeRobot state "
                "(pass --overrides env_cfg_type=aloha_agilex)."
            )
        state = pack_robot_state(
            obs,
            self.action_type,
            self.robot_action_dim_info,
            source_type="obs",
        ).astype(np.float32)

        vision = obs.get("vision", {}) or {}
        images: dict[str, np.ndarray] = {}
        for source_key, camera in self._image_map:
            candidates = (camera, camera.removeprefix("cam_"), f"cam_{camera}")
            camera_obs = next((vision[name] for name in candidates if name in vision), None)
            if camera_obs is None:
                raise KeyError(
                    f"Observation missing camera '{camera}' required by '{source_key}' "
                    f"(available: {sorted(vision)})"
                )
            image = camera_obs.get("color") if isinstance(camera_obs, dict) else camera_obs
            if image is None:
                raise KeyError(f"Camera '{camera}' has no color field")
            images[source_key] = _rotations_to_rgb(image)

        instruction = obs.get("instruction") or self._case_meta.get("instruction") or ""
        return {
            "state": state,
            "images": images,
            "instruction": instruction,
        }

    def _predict(self, observation: dict[str, Any] | None = None) -> np.ndarray:
        observation = observation or self._observation
        if observation is None:
            raise AssertionError("update_obs or update_obs_batch first!")

        state = np.asarray(observation["state"], dtype=np.float32)
        if state.ndim != 1:
            raise RuntimeError(f"Expected a single 1-D state vector, got shape {state.shape}")
        raw_obs: dict[str, Any] = {
            "observation.state": torch.from_numpy(np.ascontiguousarray(state)),
            "task": str(observation.get("instruction") or ""),
        }
        for key, image in observation["images"].items():
            rgb = _rotations_to_rgb(image)
            # pi05 applies the [-1, 1] conversion internally, so [0, 1] float input is required.
            raw_obs[key] = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)

        with torch.inference_mode():
            batch = self.preprocessor(raw_obs)
            chunk = self.policy.predict_action_chunk(batch)
            if chunk.ndim != 3 or chunk.shape[0] != 1:
                raise RuntimeError(f"Unexpected action chunk shape from PI05: {tuple(chunk.shape)}")
            if chunk.shape[-1] != self._policy_action_dim:
                raise RuntimeError(
                    f"PI05 predicted action dim {chunk.shape[-1]} != expected {self._policy_action_dim}"
                )
            selected = chunk[:, : self._action_chunk_steps]
            restored = self.postprocessor(selected)[0].detach().to("cpu", dtype=torch.float32).numpy()

        action_array = np.ascontiguousarray(restored, dtype=np.float32)
        if action_array.ndim != 2 or action_array.shape[-1] != self._policy_action_dim:
            raise RuntimeError(f"Unexpected restored action shape: {action_array.shape}")
        if not np.isfinite(action_array).all():
            raise RuntimeError("PI05 produced non-finite actions")

        if not self._episode_printed:
            self._episode_printed = True
            print(
                f"[Lerobot_Pi05] first action chunk shape={tuple(action_array.shape)} "
                f"dim={action_array.shape[-1]} device={self.device} dtype={self.policy.config.dtype} "
                f"state_dim={int(state.shape[-1])} images={list(observation['images'].keys())}",
                flush=True,
            )
        return action_array

    def get_action(self, **kwargs: Any) -> list[np.ndarray]:
        chunk = self._predict()
        return [row for row in chunk]

    def get_action_batch(self, env_idx_list: list[int] | None = None, **kwargs: Any):
        if self._observation_batch is None:
            return [self.get_action(**kwargs)]
        return [[row for row in self._predict(observation)] for observation in self._observation_batch]

    def on_trial_end(self, trial_metadata: dict[str, Any] | None = None) -> None:
        metadata = dict(trial_metadata or {})
        print(
            f"[Lerobot_Pi05] trial_end task={metadata.get('task_name', self.task_name)} "
            f"seed={metadata.get('seed')} success={metadata.get('success')}",
            flush=True,
        )

    def trial_end(self, trial_metadata: dict[str, Any] | None = None) -> None:
        self.on_trial_end(trial_metadata)
