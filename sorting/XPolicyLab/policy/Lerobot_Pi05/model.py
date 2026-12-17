#!/usr/bin/env python
# coding: utf-8
"""LeRobot PI05 policy adapter for RoboTwin XPolicyLab evaluation.

Uses only LeRobot (PyTorch) for inference, so the same code runs on NVIDIA
(CUDA) and AMD (ROCm) as long as the active Python environment has a matching
PyTorch build plus lerobot >= 0.4.4 installed.
"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import (
    get_robot_action_dim_info,
    pack_robot_state,
)


_PALIGEMMA_REPO_ID = "google/paligemma-3b-pt-224"
_DEFAULT_TOKENIZER_DIR = "paligemma-3b-pt-224"


def _normalize_dtype_name(value: str) -> str:
    lowered = value.strip().lower()
    mapping = {
        "bf16": "bfloat16",
        "bfloat16": "bfloat16",
        "fp32": "float32",
        "float32": "float32",
        "float": "float32",
    }
    if lowered in mapping:
        return mapping[lowered]
    raise ValueError(f"Unsupported dtype '{value}'. Use bfloat16 (bf16) or float32 (fp32).")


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


def _to_torch_stat(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().to(dtype=torch.float32).cpu()
    if isinstance(value, np.ndarray):
        return torch.as_tensor(value, dtype=torch.float32)
    if isinstance(value, (list, tuple)):
        return torch.tensor(value, dtype=torch.float32)
    return value


def load_norm_stats(path: str | os.PathLike[str]) -> dict[str, dict[str, Any]]:
    stats_path = Path(str(path)).expanduser()
    if not stats_path.is_file():
        raise FileNotFoundError(f"norm_stats file not found: {stats_path}")
    raw = json.loads(stats_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("norm_stats"), dict):
        raw = raw["norm_stats"]
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid norm_stats format: {stats_path}")

    stats: dict[str, dict[str, Any]] = {}
    for feature, values in raw.items():
        if not isinstance(values, dict):
            continue
        stats[feature] = {name: _to_torch_stat(value) for name, value in values.items()}
    if "observation.state" not in stats and "state" in stats:
        stats["observation.state"] = stats["state"]
    return stats


def _feature_type(feature: Any) -> str:
    feature_type = getattr(feature, "type", None)
    if feature_type is None and isinstance(feature, dict):
        feature_type = feature.get("type")
    if feature_type is None:
        return ""
    return str(getattr(feature_type, "value", feature_type)).upper()


def _camera_for_key(key: str) -> str | None:
    lowered = key.lower()
    if "third" in lowered:
        return "cam_third_view"
    if "left" in lowered:
        return "cam_left_wrist"
    if "right" in lowered:
        return "cam_right_wrist"
    if any(token in lowered for token in ("base", "head", "high", "top", "front", "main")):
        return "cam_head"
    return None


def _step_key(step_entry: dict[str, Any]) -> str:
    if step_entry.get("registry_name"):
        return str(step_entry["registry_name"])
    class_path = str(step_entry.get("class", ""))
    return class_path.rsplit(".", 1)[-1]


def _rotations_to_rgb(image: Any) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.stack([array, array, array], axis=-1)
    if array.ndim == 3 and array.shape[0] == 3 and array.shape[-1] != 3:
        array = np.transpose(array, (1, 2, 0))
    if array.ndim == 3 and array.shape[-1] == 4:
        array = array[..., :3]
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
        self._latest_env_idx: int = 0
        self._episode_printed = False
        self._action_chunk_steps = int(self.model_cfg.get("action_chunk_steps") or 0)

        self._import_lerobot()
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
        self._load_processors()
        self._build_camera_mapping()
        self._seed_everything(self._base_seed)

    @staticmethod
    def _ensure_transformers_patches() -> None:
        import transformers

        def _patched() -> bool:
            try:
                from transformers.models.siglip import check

                return bool(check.check_whether_transformers_replace_is_installed_correctly())
            except Exception:
                return False

        if _patched():
            return

        patch_root = Path(__file__).resolve().parent / "transformers_replace"
        if not patch_root.is_dir():
            raise RuntimeError(
                "LeRobot PI05 requires the transformers_replace patches bundled with the "
                f"adapter, but {patch_root} is missing."
            )
        version = getattr(transformers, "__version__", "unknown")
        if version != "4.53.2":
            raise RuntimeError(
                "LeRobot PI05 requires transformers==4.53.2 with the openpi transformers_replace "
                f"patches; current environment has transformers=={version}. Install a matching "
                "policy Python environment (pip install 'transformers==4.53.2' 'lerobot>=0.4.4')."
            )
        target_root = Path(transformers.__file__).resolve().parent
        try:
            for src in sorted(patch_root.rglob("*.py")):
                rel = src.relative_to(patch_root)
                dst = target_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.is_file() or dst.read_bytes() != src.read_bytes():
                    shutil.copyfile(src, dst)
            import importlib

            importlib.invalidate_caches()
        except Exception as exc:
            raise RuntimeError(
                "Failed to install required transformers_replace patches into "
                f"{target_root}: {exc}. Run manually: cp -r {patch_root}/* {target_root}/"
            ) from exc
        if not _patched():
            raise RuntimeError(
                f"transformers_replace patches were copied into {target_root} but the version check "
                "still fails; ensure transformers==4.53.2 is the one being imported."
            )
        print(
            f"[Lerobot_Pi05] applied transformers_replace patches to {target_root}",
            flush=True,
        )

    @staticmethod
    def _import_lerobot() -> None:
        Model._ensure_transformers_patches()
        import lerobot.policies.pi05  # noqa: F401  (registers 'pi05' config)
        try:
            import lerobot.policies.pi05.modeling_pi05  # noqa: F401
        except Exception as exc:
            raise RuntimeError(
                "Failed to import lerobot PI05. Install lerobot >= 0.4.4 with "
                "transformers/safetensors in the policy Python environment."
            ) from exc

    @staticmethod
    def _resolve_device(requested: Any) -> torch.device:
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

    def _resolve_tokenizer_dir(self) -> Path | None:
        explicit = (
            self.model_cfg.get("tokenizer_path")
            or os.environ.get("LEROBOT_PI05_TOKENIZER_PATH")
            or os.environ.get("PALIGEMMA_TOKENIZER_PATH")
        )
        if explicit and str(explicit).strip() not in ("", "null", "none"):
            path = Path(str(explicit)).expanduser().resolve()
            if not (path / "tokenizer_config.json").is_file():
                raise FileNotFoundError(f"Tokenizer directory is invalid: {path}")
            return path

        candidates: list[Path] = []
        try:
            from huggingface_hub import try_to_load_from_cache

            cached = try_to_load_from_cache(_PALIGEMMA_REPO_ID, "tokenizer_config.json")
            if isinstance(cached, str) and Path(cached).is_file():
                candidates.append(Path(cached).parent)
        except Exception:
            pass

        hub_roots: list[Path] = []
        for env_name in ("HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE"):
            value = os.environ.get(env_name)
            if value:
                hub_roots.append(Path(value).expanduser())
        hf_home = os.environ.get("HF_HOME")
        if hf_home:
            hub_roots.append(Path(hf_home).expanduser() / "hub")
        hub_roots.append(Path.home() / ".cache" / "huggingface" / "hub")
        for root in hub_roots:
            repo_cache = root / "models--google--paligemma-3b-pt-224"
            snapshots = repo_cache / "snapshots"
            if snapshots.is_dir():
                for snapshot in sorted(snapshots.iterdir()):
                    if (snapshot / "tokenizer_config.json").is_file():
                        candidates.append(snapshot)

        model_file = Path(__file__).resolve()
        for ancestor in model_file.parents[:7]:
            candidates.append(ancestor / "app_source" / "data" / "models" / _DEFAULT_TOKENIZER_DIR)
            candidates.append(ancestor / "data" / "models" / _DEFAULT_TOKENIZER_DIR)
            candidates.append(ancestor / "models" / _DEFAULT_TOKENIZER_DIR)
            candidates.append(ancestor / "paligemma-3b-pt-224")

        for candidate in candidates:
            if (candidate / "tokenizer_config.json").is_file():
                return candidate.resolve()
        return None

    def _load_policy(self) -> None:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.pi05.configuration_pi05 import PI05Config
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        from safetensors.torch import load_file

        try:
            cfg = PreTrainedConfig.from_pretrained(str(self.model_dir), local_files_only=True)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load LeRobot PI05 config from {self.model_dir}: {exc}"
            ) from exc
        if not isinstance(cfg, PI05Config):
            raise RuntimeError(
                f"Checkpoint at {self.model_dir} is not a LeRobot PI05 checkpoint "
                f"(config type={getattr(cfg, 'type', None)!r})."
            )

        dtype_raw = self.model_cfg.get("dtype")
        dtype_str = str(dtype_raw or "auto").strip().lower()
        if dtype_str in ("", "auto", "null", "none"):
            cfg.dtype = "float32" if cfg.dtype not in ("bfloat16", "float32") else cfg.dtype
        else:
            cfg.dtype = _normalize_dtype_name(dtype_str)
        cfg.device = str(self.device)
        cfg.compile_model = False
        cfg.gradient_checkpointing = False

        print(
            f"[Lerobot_Pi05] loading policy from {self.model_dir} "
            f"(device={self.device}, dtype={cfg.dtype}, "
            f"chunk_size={cfg.chunk_size}, n_action_steps={cfg.n_action_steps})",
            flush=True,
        )
        policy = PI05Policy(cfg)
        state_path = self.model_dir / "model.safetensors"
        state_dict = load_file(str(state_path), device="cpu")
        remapped: dict[str, torch.Tensor] = {}
        try:
            fixed_state_dict = policy._fix_pytorch_state_dict_keys(state_dict, policy.config)
            for key, value in fixed_state_dict.items():
                new_key = key if key.startswith("model.") else f"model.{key}"
                remapped[new_key] = value
            del state_dict, fixed_state_dict
            embed_key = "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
            lm_head_key = "model.paligemma_with_expert.paligemma.lm_head.weight"
            if embed_key not in remapped and lm_head_key in remapped:
                remapped[embed_key] = remapped[lm_head_key]
            missing, unexpected = policy.load_state_dict(remapped, strict=True)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load PI05 weights from {state_path}: {exc}"
            ) from exc
        del remapped
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        policy.eval()
        self.policy = policy
        self.model = policy
        print(
            f"[Lerobot_Pi05] weights loaded: missing={len(missing)}, unexpected={len(unexpected)}, "
            f"output_dim={self._config_action_dim()}",
            flush=True,
        )

    def _config_action_dim(self) -> int:
        for feature in self.policy.config.output_features.values():
            shape = getattr(feature, "shape", None)
            if shape is not None:
                return int(shape[-1])
            if isinstance(feature, dict) and feature.get("shape"):
                return int(feature["shape"][-1])
        return self.action_dim

    def _load_processors(self) -> None:
        from lerobot.processor.converters import (
            batch_to_transition,
            policy_action_to_transition,
            transition_to_batch,
            transition_to_policy_action,
        )
        from lerobot.processor.pipeline import PolicyProcessorPipeline

        pre_path = self.model_dir / "policy_preprocessor.json"
        post_path = self.model_dir / "policy_postprocessor.json"
        norm_stats_override = self.model_cfg.get("norm_stats") or os.environ.get(
            "LEROBOT_PI05_NORM_STATS"
        )
        if isinstance(norm_stats_override, str) and norm_stats_override.strip() in ("", "null", "none"):
            norm_stats_override = None
        tokenizer_dir = self._resolve_tokenizer_dir()

        if pre_path.is_file() and post_path.is_file():
            pre_cfg = json.loads(pre_path.read_text(encoding="utf-8"))
            post_cfg = json.loads(post_path.read_text(encoding="utf-8"))
            pre_keys = {_step_key(step) for step in pre_cfg.get("steps", [])}
            post_keys = {_step_key(step) for step in post_cfg.get("steps", [])}

            pre_overrides: dict[str, Any] = {}
            post_overrides: dict[str, Any] = {}
            if "device_processor" in pre_keys:
                pre_overrides["device_processor"] = {"device": str(self.device)}
            if "tokenizer_processor" in pre_keys and tokenizer_dir is not None:
                pre_overrides["tokenizer_processor"] = {"tokenizer_name": str(tokenizer_dir)}
            if norm_stats_override:
                stats = load_norm_stats(norm_stats_override)
                if "normalizer_processor" in pre_keys:
                    pre_overrides["normalizer_processor"] = {"stats": stats}
                if "unnormalizer_processor" in post_keys:
                    post_overrides["unnormalizer_processor"] = {"stats": stats}

            self.preprocessor = PolicyProcessorPipeline.from_pretrained(
                str(self.model_dir),
                config_filename="policy_preprocessor.json",
                overrides=pre_overrides,
                to_transition=batch_to_transition,
                to_output=transition_to_batch,
                local_files_only=True,
            )
            self.postprocessor = PolicyProcessorPipeline.from_pretrained(
                str(self.model_dir),
                config_filename="policy_postprocessor.json",
                overrides=post_overrides,
                to_transition=policy_action_to_transition,
                to_output=transition_to_policy_action,
                local_files_only=True,
            )
            self._processor_source = "checkpoint processors"
            print(
                f"[Lerobot_Pi05] processors loaded from checkpoint "
                f"(tokenizer={'local:' + str(tokenizer_dir) if tokenizer_dir else 'checkpoint default'}, "
                f"norm_stats_override={bool(norm_stats_override)})",
                flush=True,
            )
        else:
            stats_path = norm_stats_override
            if stats_path is None:
                candidates = sorted(self.model_dir.glob("*norm*stats*.json"))
                candidates += [self.model_dir / "norm_stats.json"]
                for candidate in candidates:
                    if candidate.is_file():
                        stats_path = candidate
                        break
            if stats_path is None:
                raise FileNotFoundError(
                    f"Checkpoint {self.model_dir} has no policy_preprocessor.json/policy_postprocessor.json. "
                    "Save a standard LeRobot checkpoint or provide norm_stats via --norm_stats / "
                    "LEROBOT_PI05_NORM_STATS."
                )
            stats = load_norm_stats(stats_path)
            self.preprocessor, self.postprocessor = self._build_processors_from_stats(
                stats, tokenizer_dir
            )
            self._processor_source = f"norm_stats:{stats_path}"
            print(
                f"[Lerobot_Pi05] processors built from {stats_path} "
                f"(tokenizer={'local:' + str(tokenizer_dir) if tokenizer_dir else 'hub cache'})",
                flush=True,
            )

        rename_map: dict[str, str] = {}
        for step in self.preprocessor.steps:
            candidate = getattr(step, "rename_map", None)
            if isinstance(candidate, dict) and candidate:
                rename_map.update(candidate)
        self._rename_map = rename_map

        self._action_stat_dim = self._infer_action_stat_dim()
        if self._action_chunk_steps <= 0:
            self._action_chunk_steps = int(getattr(self.policy.config, "n_action_steps", 50) or 50)
        chunk_cap = int(getattr(self.policy.config, "chunk_size", 50) or 50)
        self._action_chunk_steps = max(1, min(self._action_chunk_steps, chunk_cap))

    def _build_processors_from_stats(self, stats: dict[str, dict[str, Any]], tokenizer_dir: Path | None):
        from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
        from lerobot.processor.batch_processor import AddBatchDimensionProcessorStep
        from lerobot.processor.converters import (
            batch_to_transition,
            policy_action_to_transition,
            transition_to_batch,
            transition_to_policy_action,
        )
        from lerobot.processor.device_processor import DeviceProcessorStep
        from lerobot.processor.normalize_processor import (
            NormalizerProcessorStep,
            UnnormalizerProcessorStep,
        )
        from lerobot.processor.pipeline import PolicyProcessorPipeline
        from lerobot.processor.rename_processor import RenameObservationsProcessorStep
        from lerobot.processor.tokenizer_processor import TokenizerProcessorStep
        from transformers import AutoTokenizer

        cfg = self.policy.config
        if tokenizer_dir is not None:
            tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
            tokenizer_step = TokenizerProcessorStep(
                tokenizer=tokenizer,
                max_length=cfg.tokenizer_max_length,
                padding_side="right",
                padding="max_length",
            )
        else:
            tokenizer_step = TokenizerProcessorStep(
                tokenizer_name=_PALIGEMMA_REPO_ID,
                max_length=cfg.tokenizer_max_length,
                padding_side="right",
                padding="max_length",
            )
        pre_steps = [
            RenameObservationsProcessorStep(rename_map={}),
            AddBatchDimensionProcessorStep(),
            NormalizerProcessorStep(
                features={**cfg.input_features, **cfg.output_features},
                norm_map=cfg.normalization_mapping,
                stats=stats,
            ),
            Pi05PrepareStateTokenizerProcessorStep(max_state_dim=cfg.max_state_dim),
            tokenizer_step,
            DeviceProcessorStep(device=str(self.device)),
        ]
        post_steps = [
            UnnormalizerProcessorStep(
                features=cfg.output_features,
                norm_map=cfg.normalization_mapping,
                stats=stats,
            ),
            DeviceProcessorStep(device="cpu"),
        ]
        pre = PolicyProcessorPipeline(
            steps=pre_steps,
            name="policy_preprocessor",
            to_transition=batch_to_transition,
            to_output=transition_to_batch,
        )
        post = PolicyProcessorPipeline(
            steps=post_steps,
            name="policy_postprocessor",
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        )
        return pre, post

    def _infer_action_stat_dim(self) -> int | None:
        for step in self.postprocessor.steps:
            tensor_stats = getattr(step, "_tensor_stats", None)
            if not isinstance(tensor_stats, dict):
                continue
            action_stats = tensor_stats.get("action")
            if not isinstance(action_stats, dict):
                continue
            for name in ("q01", "mean", "min", "max"):
                value = action_stats.get(name)
                if torch.is_tensor(value) and value.ndim > 0:
                    return int(value.shape[-1])
        return None

    def _build_camera_mapping(self) -> None:
        rename_map = self._rename_map
        reverse_rename = {target: source for source, target in rename_map.items()}
        visual_keys = [
            key
            for key, feature in self.policy.config.input_features.items()
            if _feature_type(feature) == "VISUAL"
        ]
        fallback_cameras = ["cam_head", "cam_left_wrist", "cam_right_wrist", "cam_third_view"]
        explicit_cameras = self.model_cfg.get("cameras") or os.environ.get("LEROBOT_PI05_CAMERAS")
        if isinstance(explicit_cameras, str):
            explicit_cameras = [
                item.strip() for item in explicit_cameras.split(",") if item.strip()
            ]
        elif isinstance(explicit_cameras, (list, tuple)):
            explicit_cameras = [str(item).strip() for item in explicit_cameras if str(item).strip()]
        else:
            explicit_cameras = []
        self._image_map: list[tuple[str, str]] = []
        for index, target_key in enumerate(visual_keys):
            source_key = reverse_rename.get(target_key, target_key)
            camera = None
            if index < len(explicit_cameras):
                camera = explicit_cameras[index]
            if camera is None:
                camera = _camera_for_key(target_key) or _camera_for_key(source_key)
            if camera is None and index < len(fallback_cameras):
                camera = fallback_cameras[index]
            if camera is None:
                print(
                    f"[Lerobot_Pi05][WARN] cannot map visual feature '{target_key}' to a RoboTwin camera; skipped",
                    flush=True,
                )
                continue
            self._image_map.append((source_key, camera))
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
            camera_obs = vision.get(camera)
            if camera_obs is None:
                continue
            image = camera_obs.get("color") if isinstance(camera_obs, dict) else camera_obs
            if image is None:
                continue
            images[source_key] = _rotations_to_rgb(image)
        return {
            "state": state,
            "images": images,
            "instruction": obs.get("instruction") or "",
        }

    def _predict(self, observation: dict[str, Any] | None = None) -> np.ndarray:
        observation = observation or self._observation
        if observation is None:
            raise AssertionError("update_obs or update_obs_batch first!")

        raw_obs: dict[str, Any] = {"observation.state": observation["state"]}
        for key, image in observation["images"].items():
            raw_obs[key] = image

        from lerobot.policies.utils import prepare_observation_for_inference

        batch = prepare_observation_for_inference(
            raw_obs,
            self.device,
            task=observation.get("instruction") or "",
            robot_type="aloha_agilex",
        )
        with torch.inference_mode():
            processed = self.preprocessor(batch)
            actions = self.policy.predict_action_chunk(processed)
            expected_dim = self._action_stat_dim or self.action_dim
            if actions.ndim != 3:
                raise RuntimeError(f"Unexpected action chunk shape from PI05: {tuple(actions.shape)}")
            if actions.shape[-1] > expected_dim:
                actions = actions[..., :expected_dim]
            elif actions.shape[-1] < expected_dim:
                raise RuntimeError(
                    f"PI05 predicted action dim {actions.shape[-1]} < expected {expected_dim}"
                )
            actions = self.postprocessor(actions)

        if torch.is_tensor(actions):
            action_array = actions.detach().to("cpu", dtype=torch.float32).numpy()
        else:
            action_array = np.asarray(actions, dtype=np.float32)
        if action_array.ndim == 3:
            if action_array.shape[0] != 1:
                raise RuntimeError(f"Unexpected batched action chunk shape: {action_array.shape}")
            action_array = action_array[0]
        elif action_array.ndim == 1:
            action_array = action_array.reshape(1, -1)
        action_array = np.ascontiguousarray(action_array[: self._action_chunk_steps], dtype=np.float32)

        if not self._episode_printed:
            self._episode_printed = True
            print(
                f"[Lerobot_Pi05] first action chunk shape={tuple(action_array.shape)} "
                f"dim={action_array.shape[-1]} device={self.device} dtype={self.policy.config.dtype} "
                f"state_dim={int(observation['state'].shape[-1])} "
                f"images={list(observation['images'].keys())}",
                flush=True,
            )
        return action_array

    def get_action(self, **kwargs: Any) -> list[np.ndarray]:
        chunk = self._predict()
        return [row for row in chunk]

    def get_action_batch(self, env_idx_list: list[int] | None = None, **kwargs: Any):
        if self._observation_batch is None:
            return [self.get_action(**kwargs)]
        results = []
        for observation in self._observation_batch:
            results.append([row for row in self._predict(observation)])
        return results

    def on_trial_end(self, trial_metadata: dict[str, Any] | None = None) -> None:
        metadata = dict(trial_metadata or {})
        print(
            f"[Lerobot_Pi05] trial_end task={metadata.get('task_name', self.task_name)} "
            f"seed={metadata.get('seed')} success={metadata.get('success')}",
            flush=True,
        )

    def trial_end(self, trial_metadata: dict[str, Any] | None = None) -> None:
        self.on_trial_end(trial_metadata)
