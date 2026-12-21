#!/usr/bin/env python3
"""One-click evaluation entry for a LeRobot PI05 checkpoint on palletizing_v3.

The entry runs 40 episodes over the four pallet variants (T1-T4):
  * fixed 20: 5 equidistant training seeds per variant, drawn from the ascending
    clean-eligible seed union recorded under seeds/<variant>_seed.txt
    (indices round(i*(n-1)/4) for i in 0..4, identical on every run), each gated
    by a scene-reproduction check (source fingerprint + count/stress/suction);
  * random 20: 5 fresh random seeds per variant generated at run time, excluding
    the training union + published data/palletizing_v3*/T*/seed.txt +
    mission/recollect_seeds/T*.txt, with scripted-expert validation
    (expert_check=true) so unsolvable layouts are skipped and replaced.

Inference uses the pure LeRobot (PyTorch) PI05 adapter
(XPolicyLab/policy/Lerobot_Pi05) wrapping policies.pallet_v3_pi05_core.Pi05Core,
and works on both NVIDIA CUDA and AMD ROCm (torch.cuda-on-HIP). Only the Python
standard library is required to launch this script; it auto-detects the simulator
conda env (RoboTwin_py310), a policy Python with torch + lerobot>=0.7.1 (stock
transformers 5.x, no patch), and available GPUs. Transport is legacy_tcp.

NEW CONTRACT: scores are NOT comparable to the legacy binary 0/102 contract.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

ALL_TASKS = ["T1", "T2", "T3", "T4"]
TASK_NAME = "palletizing_v3"
ENV_CFG_TYPE = "single_ur5_suction"
# task_config is kept as a label for summary compatibility; pallet variants share
# one env_cfg_type and the sacred env_cfg/palletizing_v3/tasks.yml.
TASK_TO_CONFIG = {task: ENV_CFG_TYPE for task in ALL_TASKS}
FIXED_PER_VARIANT = 5


def fixed_indices(n: int, want: int = FIXED_PER_VARIANT) -> list[int]:
    """Equidistant indices over an ascending union of n seeds (matches seeds/provenance.json)."""
    if n < want:
        raise ParamError(f"[ERROR] need at least {want} seeds to pick fixed episodes, got {n}")
    if want == 1:
        return [0]
    return [round(i * (n - 1) / (want - 1)) for i in range(want)]


DEFAULT_PROMPTS = {
    "T1": "从传送带格口逐箱取同规格纸箱，并稳定码放到目标托盘。",
    "T2": "S箱暂存缓冲A，M箱暂存缓冲B，L箱码到目标托盘；来料结束后先回收M再S，禁止大压小。",
    "T3": "从上往下逐箱拆除规则垛，并将纸箱交给传送带送出。",
    "T4": "从上往下逐箱拆除混合规格垛，保护剩余垛体并由传送带送出。",
}

# Fallback only; build_settings derives the actual cameras from the checkpoint's
# VISUAL input_features (head/wrist for 2-cam, +overview for 3-cam).
DEFAULT_CAMERAS = ["cam_head", "cam_wrist", "cam_overview"]
POLICY_NAME = "Lerobot_Pi05"

ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
RATE_RE = re.compile(r"Final\s+(?:batch\s+)?success\s+rate:\s*(\d+)\s*/\s*(\d+)")
EPISODE_RE = re.compile(
    r"\|\s*episode=(\d+)\s*\|\s*worker=(\d+)\s*\|\s*seed=(\d+)\s*\|\s*"
    r"success=(True|False)"
)

PROBE_POLICY_PY = r"""
import sys
import torch
import lerobot.policies.pi05  # noqa: F401
from lerobot.policies.factory import make_pre_post_processors  # noqa: F401
print(f"torch={torch.__version__} cuda={torch.cuda.is_available()} "
      f"cuda_version={getattr(torch.version, 'cuda', None)} "
      f"hip={getattr(torch.version, 'hip', None)}")
"""


class ParamError(SystemExit):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a LeRobot PI05 checkpoint on palletizing_v3 T1-T4 "
                    "(fixed 5 equidistant training seeds + fresh random 5 per variant).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  bash scripts/eval_submission.sh --model-path /path/to/checkpoint\n"
            "  bash scripts/eval_submission.sh --model-path /path/to/checkpoint \\\n"
            "      --infer-params templates/infer_params.yaml\n"
            "  bash scripts/eval_submission.sh --model-path /path/to/checkpoint \\\n"
            "      --dtype bf16 --action-chunk-steps 25 --gpus 0\n"
        ),
    )
    parser.add_argument("--root", type=Path, default=None,
                        help="RoboTwin root (default: parent of scripts/)")
    parser.add_argument("--model-path", default=None,
                        help="LeRobot PI05 checkpoint directory (config.json + model.safetensors, "
                             "or a directory containing pretrained_model/checkpoints)")
    parser.add_argument("--infer-params", type=Path, default=None,
                        help="YAML/JSON inference parameter file (optional; defaults are used)")
    parser.add_argument("--tasks", default="all",
                        help="Comma-separated variants T1-T4 or 'all' (default: all four)")
    parser.add_argument("--dtype", default=None,
                        help="Override inference dtype: auto|bf16|fp32")
    parser.add_argument("--action-chunk-steps", type=int, default=None,
                        help="Number of actions executed per predicted chunk (default: checkpoint n_action_steps)")
    parser.add_argument("--random-seed", type=int, default=None,
                        help="Seed for fresh random layout generation (default: generated fresh each run)")
    parser.add_argument("--inference-seed", type=int, default=None,
                        help="Base seed passed to the policy server (default: 0)")
    parser.add_argument("--norm-stats", type=Path, default=None,
                        help="REJECTED: the checkpoint QUANTILES postprocessor is authoritative")
    parser.add_argument("--tokenizer-path", type=Path, default=None,
                        help="Local PaliGemma tokenizer directory (offline)")
    parser.add_argument("--device", default=None,
                        help="Policy device override: auto|cuda|cuda:0|cpu|mps")
    parser.add_argument("--cameras", default=None,
                        help="Comma-separated cameras matching policy visual inputs "
                             "(default: derived from checkpoint VISUAL features; "
                             "fallback cam_head,cam_wrist,cam_overview)")
    parser.add_argument("--prompt", action="append", default=[], metavar="[TASK=]TEXT",
                        help="Instruction override; repeatable. Use TASK=TEXT for one scene.")
    parser.add_argument("--gpus", default=None,
                        help="Comma-separated GPU ids used for policy+sim (default: auto-detect)")
    parser.add_argument("--eval-env-conda-env", default=None,
                        help="Simulation conda env name (default: auto-detect)")
    parser.add_argument("--policy-env", default=None,
                        help="Policy Python env: venv dir, python binary, conda env name, or auto")
    parser.add_argument("--fixed-episodes", type=int, default=None,
                        help="Fixed episodes per scene, 0-5 (default: 5)")
    parser.add_argument("--random-episodes", type=int, default=None,
                        help="Random episodes per scene (default: 5)")
    parser.add_argument("--random-candidates", type=int, default=None,
                        help="Internal random candidate seeds per scene (default: 100)")
    parser.add_argument("--max-parallel", type=int, default=None,
                        help="Maximum parallel jobs (default: number of GPUs)")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Directory for logs and summary")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print planned jobs without running the simulator")
    parser.add_argument("--allow-busy-gpus", action="store_true",
                        help="Bypass the strict GPU-idle precheck (collection/eval require idle GPUs)")
    parser.add_argument("--max-ticks", type=int, default=None,
                        help="Override per-episode sim tick limit (default: env config max_ticks)")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Minimal YAML loader (fallback when PyYAML is unavailable)
# ---------------------------------------------------------------------------

def _strip_comment(line: str) -> str:
    quote: str | None = None
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if quote:
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "#":
            return line[:idx]
    return line


def _split_inline(text: str) -> list[str]:
    items: list[str] = []
    current: list[str] = []
    quote: str | None = None
    escaped = False
    depth = 0
    for ch in text:
        if escaped:
            current.append(ch)
            escaped = False
            continue
        if ch == "\\":
            current.append(ch)
            escaped = True
            continue
        if quote:
            current.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            current.append(ch)
        elif ch in "[{(":
            depth += 1
            current.append(ch)
        elif ch in "]})":
            depth -= 1
            current.append(ch)
        elif ch == "," and depth == 0:
            items.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    if current and "".join(current).strip():
        items.append("".join(current).strip())
    return items


def _parse_scalar(raw: str) -> Any:
    text = raw.strip()
    if text == "" or text.lower() in ("null", "~", "none"):
        return None
    if text.lower() in ("true", "yes", "on"):
        return True
    if text.lower() in ("false", "no", "off"):
        return False
    if len(text) >= 2 and text[0] == text[-1] == '"':
        try:
            return json.loads(text)
        except Exception:
            return text[1:-1]
    if len(text) >= 2 and text[0] == text[-1] == "'":
        return text[1:-1].replace("''", "'")
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item) for item in _split_inline(inner)]
    if text.startswith("{") and text.endswith("}"):
        inner = text[1:-1].strip()
        if not inner:
            return {}
        out: dict[str, Any] = {}
        for item in _split_inline(inner):
            key, sep, value = item.partition(":")
            if sep:
                out[key.strip().strip("'\"")] = _parse_scalar(value)
        return out
    try:
        if re.fullmatch(r"[-+]?\d+", text):
            return int(text)
        if re.fullmatch(r"[-+]?(\d+\.\d*|\.\d+|\d+)([eE][-+]?\d+)?", text):
            return float(text)
        return ast.literal_eval(text) if text.lower() in ("nan", "inf") else text
    except Exception:
        return text


def _simple_yaml_load(text: str) -> Any:
    lines: list[tuple[int, str]] = []
    for raw in text.splitlines():
        if "\t" in raw[: len(raw) - len(raw.lstrip())]:
            raw = raw.replace("\t", "  ")
        cleaned = _strip_comment(raw).rstrip()
        if cleaned.strip() == "":
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        lines.append((indent, cleaned.strip()))

    def parse_block(index: int, indent: int) -> tuple[Any, int]:
        if index >= len(lines):
            return {}, index
        if lines[index][1].startswith("- "):
            result_list: list[Any] = []
            while index < len(lines):
                cur_indent, content = lines[index]
                if cur_indent < indent or not content.startswith("-"):
                    break
                if cur_indent > indent:
                    raise ParamError(f"[ERROR] invalid YAML indentation near: {content}")
                item_text = content[1:].strip()
                index += 1
                if item_text == "":
                    if index < len(lines) and lines[index][0] > cur_indent:
                        value, index = parse_block(index, lines[index][0])
                    else:
                        value = None
                    result_list.append(value)
                    continue
                if ":" in item_text and not item_text.startswith(("'", '"', "[")):
                    key, _, rest = item_text.partition(":")
                    item_map: dict[str, Any] = {}
                    rest = rest.strip()
                    if rest:
                        item_map[key.strip()] = _parse_scalar(rest)
                    else:
                        if index < len(lines) and lines[index][0] > cur_indent:
                            val, index = parse_block(index, lines[index][0])
                            item_map[key.strip()] = val
                        else:
                            item_map[key.strip()] = None
                    if index < len(lines) and lines[index][0] > cur_indent and not lines[index][1].startswith("-"):
                        extra_indent = lines[index][0]
                        extra, index = parse_block(index, extra_indent)
                        if isinstance(extra, dict):
                            item_map.update(extra)
                    result_list.append(item_map)
                else:
                    result_list.append(_parse_scalar(item_text))
            return result_list, index

        result_map: dict[str, Any] = {}
        while index < len(lines):
            cur_indent, content = lines[index]
            if cur_indent < indent:
                break
            if cur_indent > indent:
                raise ParamError(f"[ERROR] invalid YAML indentation near: {content}")
            if content.startswith("-"):
                break
            key, sep, rest = content.partition(":")
            if not sep:
                raise ParamError(f"[ERROR] invalid YAML line: {content}")
            key = key.strip().strip("'\"")
            rest = rest.strip()
            index += 1
            if rest:
                result_map[key] = _parse_scalar(rest)
            elif index < len(lines) and lines[index][0] > cur_indent:
                value, index = parse_block(index, lines[index][0])
                result_map[key] = value
            else:
                result_map[key] = None
        return result_map, index

    parsed, final_index = parse_block(0, lines[0][0] if lines else 0)
    if final_index != len(lines):
        raise ParamError("[ERROR] could not parse the entire YAML file")
    return parsed


def load_params_file(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    if raw.lstrip().startswith(("{", "[")):
        return json.loads(raw)
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(raw)
    except ModuleNotFoundError:
        data = _simple_yaml_load(raw)
    except Exception as exc:
        raise ParamError(f"[ERROR] failed to parse {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ParamError(f"[ERROR] {path} must contain a mapping")
    return data


# ---------------------------------------------------------------------------
# Environment / model discovery
# ---------------------------------------------------------------------------

def resolve_root(raw_root: Path | None) -> Path:
    root = raw_root.expanduser().resolve() if raw_root else Path(__file__).resolve().parents[1]
    for required in (
        root / "scripts" / "eval_policy.sh",
        root / "scripts" / "eval_policy_pallet.py",
        root / "XPolicyLab" / "policy" / POLICY_NAME / "eval.sh",
        root / "seeds",
        root / "env_cfg" / "palletizing_v3" / "tasks.yml",
    ):
        if not required.exists():
            raise ParamError(f"[ERROR] invalid root {root}: missing {required}")
    return root


def parse_task_list(raw: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(ALL_TASKS)
    requested = {tok.strip() for tok in raw.replace(",", " ").split() if tok.strip()}
    unknown = sorted(requested - set(ALL_TASKS))
    if unknown:
        raise ParamError(f"[ERROR] unknown task(s): {', '.join(unknown)}; available: {', '.join(ALL_TASKS)}")
    ordered = [task for task in ALL_TASKS if task in requested]
    if not ordered:
        raise ParamError("[ERROR] --tasks is empty")
    return ordered


def _resolve_seed_file(root: Path, task: str) -> Path:
    direct = root / "seeds" / f"{task}_seed.txt"
    if direct.is_file():
        return direct
    raise ParamError(f"[ERROR] training seed union file not found for {task}: {direct}")


def read_seed_file(path: Path) -> list[int]:
    tokens = path.read_text(encoding="utf-8").replace(",", " ").split()
    try:
        seeds = [int(token) for token in tokens]
    except ValueError as exc:
        raise ParamError(f"[ERROR] non-integer seed in {path}") from exc
    if len(seeds) < FIXED_PER_VARIANT:
        raise ParamError(
            f"[ERROR] {path} has only {len(seeds)} seeds; need at least "
            f"{FIXED_PER_VARIANT} to pick equidistant fixed episodes"
        )
    return seeds


def collect_exclusion_union(root: Path) -> set[int]:
    """Random seeds must avoid training union + published deliveries + recollect lists."""
    union: set[int] = set()
    for task in ALL_TASKS:
        union.update(read_seed_file(_resolve_seed_file(root, task)))
    for path in sorted(root.glob("data/palletizing_v3*/T*/seed.txt")):
        try:
            union.update(int(tok) for tok in path.read_text(encoding="utf-8").replace(",", " ").split())
        except ValueError:
            continue
    for path in sorted(root.glob("mission/recollect_seeds/T*.txt")):
        try:
            union.update(int(tok) for tok in path.read_text(encoding="utf-8").replace(",", " ").split())
        except ValueError:
            continue
    return union


def derive_cameras(model_dir: Path) -> list[str]:
    """Derive cam_<name> from the checkpoint's real VISUAL input_features.

    LeRobot pi05 pads unused image slots with placeholder ``empty_camera_*``
    features; these are not real cameras and the preprocessor fills them
    internally, so they are excluded (the verified Pi05Core feeds head/wrist only).
    """
    try:
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except Exception:
        return list(DEFAULT_CAMERAS)
    visual = []
    for key, feature in (cfg.get("input_features") or {}).items():
        ftype = feature.get("type") if isinstance(feature, dict) else getattr(feature, "type", None)
        ftype = str(getattr(ftype, "value", ftype)).upper()
        if ftype != "VISUAL":
            continue
        name = key.split("observation.images.")[-1]
        if name.startswith("empty_camera"):
            continue
        visual.append("cam_" + name)
    return visual or list(DEFAULT_CAMERAS)


def checkpoint_sha256(model_dir: Path) -> str:
    """sha256 of model.safetensors (matches policies.pallet_v3_pi05_core.checkpoint_sha256)."""
    import hashlib
    path = model_dir / "model.safetensors"
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_provenance(root: Path) -> dict[str, Any]:
    path = root / "seeds" / "provenance.json"
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def detect_conda_base() -> Path | None:
    candidates: list[Path] = []
    if os.environ.get("CONDA_EXE"):
        candidates.append(Path(os.environ["CONDA_EXE"]).resolve().parent.parent)
    for cmd in ("conda", "mamba", "micromamba"):
        exe = shutil.which(cmd)
        if exe:
            candidates.append(Path(exe).resolve().parent.parent)
    if os.environ.get("CONDA_PREFIX"):
        prefix = Path(os.environ["CONDA_PREFIX"])
        candidates.append(prefix.parent.parent if prefix.parent.name == "envs" else prefix)
    candidates += [
        Path.home() / "miniconda3",
        Path.home() / "anaconda3",
        Path.home() / "miniforge3",
        Path("/opt/conda"),
        Path("/opt/miniconda3"),
    ]
    for candidate in candidates:
        if (candidate / "envs").is_dir() or (candidate / "bin" / "conda").is_file():
            return candidate
    return None


def list_conda_envs(conda_base: Path | None) -> dict[str, Path]:
    envs: dict[str, Path] = {}
    roots = []
    if conda_base is not None:
        roots.append(conda_base / "envs")
    roots.append(Path.home() / ".conda" / "envs")
    for root in roots:
        if root.is_dir():
            for entry in sorted(root.iterdir()):
                if (entry / "bin" / "python").is_file():
                    envs.setdefault(entry.name, entry)
    return envs


def run_probe(cmd: list[str], timeout: int = 30) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            env={**os.environ, "PYTHONNOUSERSITE": "0"},
        )
    except Exception as exc:
        return False, str(exc)
    return proc.returncode == 0, proc.stdout.strip()


def detect_eval_env(explicit: str | None, conda_base: Path | None) -> str:
    if explicit:
        return explicit
    envs = list_conda_envs(conda_base)
    preferred = ["RoboTwin_py310", "robotwin", "robotwin_latest", "robotwin_beta", "robotwin_3"]
    ordered_names = [name for name in preferred if name in envs]
    ordered_names += [name for name in envs if name not in ordered_names]
    for name in ordered_names:
        python = envs[name] / "bin" / "python"
        ok, _ = run_probe([str(python), "-c", "import sapien, yaml"], timeout=90)
        if ok:
            return name
    raise ParamError(
        "[ERROR] could not auto-detect the RoboTwin simulation conda env "
        "(needs sapien + pyyaml). Set --eval-env-conda-env or EVAL_ENV_CONDA_ENV."
    )


def _policy_python_candidates(
    root: Path,
    explicit_env: str | None,
    conda_base: Path | None,
) -> list[Path]:
    candidates: list[Path] = []

    def add(py: str | Path | None) -> None:
        if not py:
            return
        path = Path(str(py)).expanduser()
        if path.is_dir():
            for candidate in (path / "bin" / "python", path / ".venv" / "bin" / "python"):
                if candidate.is_file():
                    candidates.append(candidate)
        elif path.is_file():
            candidates.append(path)
        else:
            if conda_base is not None:
                alt = conda_base / "envs" / str(py) / "bin" / "python"
                if alt.is_file():
                    candidates.append(alt)
            alt2 = Path.home() / ".conda" / "envs" / str(py) / "bin" / "python"
            if alt2.is_file():
                candidates.append(alt2)

    for env_name in ("LEROBOT_PI05_PYTHON", "LEROBOT_PI05_PYTHON_BIN"):
        add(os.environ.get(env_name))
    add(os.environ.get("LEROBOT_PI05_VENV"))
    if explicit_env and explicit_env not in ("auto", "uv", "lerobot"):
        add(explicit_env)
    add(root / "XPolicyLab" / "policy" / POLICY_NAME / ".venv")
    policy_root = root / "XPolicyLab" / "policy"
    for pattern in (
        "*/openpi/.venv/bin/python",
        "*/.venv/bin/python",
        "*/*/.venv/bin/python",
    ):
        for entry in sorted(policy_root.glob(pattern)):
            candidates.append(entry)
    for name, env_path in list_conda_envs(conda_base).items():
        if any(tag in name.lower() for tag in ("lerobot", "pi05", "pi0", "fluxvla")):
            candidates.append(env_path / "bin" / "python")
    for _, env_path in list_conda_envs(conda_base).items():
        candidates.append(env_path / "bin" / "python")
    for exe in ("python3", "python"):
        found = shutil.which(exe)
        if found:
            candidates.append(Path(found))
    if sys.executable:
        candidates.append(Path(sys.executable))

    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        resolved = str(candidate)
        if resolved in seen:
            continue
        seen.add(resolved)
        if candidate.is_file():
            unique.append(candidate)
    return unique


def detect_policy_python(
    root: Path,
    explicit_env: str | None,
    conda_base: Path | None,
) -> tuple[str, str]:
    candidates = _policy_python_candidates(root, explicit_env, conda_base)
    for candidate in candidates:
        ok, output = run_probe([str(candidate), "-c", PROBE_POLICY_PY], timeout=240)
        if ok:
            return str(candidate), output.splitlines()[-1] if output else ""
    raise ParamError(
        "[ERROR] no Python environment with torch + lerobot (PI05-compatible) found.\n"
        "        Set LEROBOT_PI05_PYTHON=/path/to/python (or LEROBOT_PI05_VENV=/path/to/venv).\n"
        "        The environment needs PyTorch matching the GPU (CUDA or ROCm) and "
        "lerobot>=0.7.1 (PI05Policy + make_pre_post_processors); stock transformers 5.x, no patch."
    )


def parse_gpus(raw_gpus: Any) -> list[str]:
    if raw_gpus is None:
        return []
    if isinstance(raw_gpus, (list, tuple)):
        return [str(item).strip() for item in raw_gpus if str(item).strip()]
    return [tok.strip() for tok in str(raw_gpus).replace(",", " ").split() if tok.strip()]


def detect_gpus(explicit: Any) -> list[str]:
    gpus = parse_gpus(explicit)
    if gpus:
        return gpus
    for env_name in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        visible = os.environ.get(env_name)
        if visible is not None:
            parts = [tok.strip() for tok in visible.split(",") if tok.strip() and tok.strip() != "-1"]
            if parts:
                return parts
    exe = shutil.which("nvidia-smi")
    if exe:
        try:
            proc = subprocess.run([exe, "-L"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, timeout=10)
            count = sum(1 for line in proc.stdout.splitlines() if line.strip().startswith("GPU "))
            if count > 0:
                return [str(idx) for idx in range(count)]
        except Exception:
            pass
    kfd_nodes = Path("/sys/class/kfd/kfd/topology/nodes")
    if kfd_nodes.is_dir():
        locations = set()
        for node in sorted(kfd_nodes.iterdir()):
            try:
                props = {}
                for line in (node / "properties").read_text(encoding="utf-8").splitlines():
                    key, _, value = line.partition(" ")
                    props[key] = value.strip()
                if int(props.get("simd_count", "0")) <= 0:
                    continue
                locations.add(props.get("location_id", node.name))
            except Exception:
                continue
        if locations:
            return [str(idx) for idx in range(len(locations))]
    rocm = shutil.which("rocm-smi")
    if rocm:
        try:
            proc = subprocess.run([rocm, "--showid"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, timeout=10)
            ids = sorted({int(m.group(1)) for m in re.finditer(r"GPU\[(\d+)\]", proc.stdout)})
            if ids:
                return [str(idx) for idx in ids]
        except Exception:
            pass
    visible = os.environ.get("CUDA_VISIBLE_DEVICES") or os.environ.get("HIP_VISIBLE_DEVICES")
    if visible is not None:
        parts = [tok.strip() for tok in visible.split(",") if tok.strip() and tok.strip() != "-1"]
        if parts:
            return parts
    return ["0"]


def resolve_model_dir(raw_path: str) -> Path:
    path = Path(str(raw_path)).expanduser()
    if not path.exists():
        raise ParamError(f"[ERROR] model path does not exist: {path}")
    path = path.resolve()
    if path.is_file():
        path = path.parent

    def has_weights(directory: Path) -> bool:
        return (directory / "config.json").is_file() and (directory / "model.safetensors").is_file()

    if has_weights(path):
        resolved = path
    else:
        pretrained = path / "pretrained_model"
        if has_weights(pretrained):
            resolved = pretrained
        else:
            model_dirs: list[Path] = []
            for cfg_file in path.rglob("config.json"):
                directory = cfg_file.parent
                if directory != path and has_weights(directory):
                    model_dirs.append(directory)
            if not model_dirs:
                raise ParamError(
                    f"[ERROR] no LeRobot checkpoint (config.json + model.safetensors) found under: {path}"
                )

            def sort_key(directory: Path) -> tuple[int, int, str]:
                step = -1
                for part in directory.parts:
                    match = re.search(r"(\d+)", part)
                    if match and part != "pretrained_model":
                        step = max(step, int(match.group(1)))
                named = 1 if any(part in {"last", "best", "final"} for part in directory.parts) else 0
                return named, step, str(directory)

            resolved = max(model_dirs, key=sort_key)
    try:
        cfg = json.loads((resolved / "config.json").read_text(encoding="utf-8"))
    except Exception as exc:
        raise ParamError(f"[ERROR] failed to read {resolved / 'config.json'}: {exc}") from exc
    if str(cfg.get("type", "")).lower() != "pi05":
        raise ParamError(
            f"[ERROR] {resolved / 'config.json'} has type={cfg.get('type')!r}; "
            "expected a LeRobot PI05 checkpoint (type=pi05)."
        )
    return resolved


def normalize_dtype(value: Any) -> str:
    if value is None:
        return "auto"
    text = str(value).strip().lower()
    if text in ("", "auto", "null", "none"):
        return "auto"
    if text in ("bf16", "bfloat16"):
        return "bfloat16"
    if text in ("fp32", "float32", "float"):
        return "float32"
    raise ParamError(f"[ERROR] unsupported dtype {value!r}; use auto, bf16 or fp32")


def normalize_cameras(value: Any) -> list[str]:
    if value is None:
        return list(DEFAULT_CAMERAS)
    if isinstance(value, (list, tuple)):
        cameras = [str(item).strip() for item in value if str(item).strip()]
    else:
        cameras = [tok.strip() for tok in str(value).replace(",", " ").split() if tok.strip()]
    if not cameras:
        return list(DEFAULT_CAMERAS)
    return cameras


def rel_path(raw: Any, bases: list[Path]) -> Path | None:
    if raw in (None, "", "null", "none"):
        return None
    path = Path(str(raw)).expanduser()
    if path.is_absolute():
        return path.resolve()
    for base in bases:
        candidate = base / path
        if candidate.exists():
            return candidate.resolve()
    return (bases[0] / path).resolve()


def build_settings(args: argparse.Namespace, root: Path) -> dict[str, Any]:
    params: dict[str, Any] = {}
    params_dir = Path.cwd()
    if args.infer_params:
        params_path = args.infer_params.expanduser()
        if not params_path.is_file():
            raise ParamError(f"[ERROR] --infer-params file not found: {params_path}")
        params_path = params_path.resolve()
        params = load_params_file(params_path)
        params_dir = params_path.parent

    protocol = params.get("protocol") if isinstance(params.get("protocol"), dict) else {}
    runtime = params.get("runtime") if isinstance(params.get("runtime"), dict) else {}
    model_cfg = params.get("model") if isinstance(params.get("model"), dict) else {}
    entrypoint = params.get("entrypoint") if isinstance(params.get("entrypoint"), dict) else {}
    observation = params.get("observation") if isinstance(params.get("observation"), dict) else {}

    def pick(*keys: str, default: Any = None) -> Any:
        for key in keys:
            if key in params and params[key] is not None:
                return params[key]
            for section in (protocol, runtime, model_cfg, entrypoint, observation):
                if key in section and section[key] is not None:
                    return section[key]
        return default

    model_from_cli = bool(args.model_path)
    model_path_raw = args.model_path or pick("model_path", "model.path") or os.environ.get(
        "LEROBOT_PI05_MODEL_PATH"
    )
    if model_path_raw and not model_from_cli:
        resolved_model_path = rel_path(
            model_path_raw, [params_dir, params_dir.parent, Path.cwd()]
        )
        if resolved_model_path is not None:
            model_path_raw = str(resolved_model_path)
    if not model_path_raw:
        raise ParamError(
            "[ERROR] --model-path is required (or model_path in --infer-params)."
        )
    model_dir = resolve_model_dir(str(model_path_raw))

    action_type = str(pick("action_type", default="joint")).strip().lower()
    if action_type in ("qpos",):
        action_type = "joint"
    if action_type != "joint":
        raise ParamError(
            f"[ERROR] Lerobot_Pi05 palletizing evaluation supports action_type=joint "
            f"(7-dim single-arm ur5_suction: 6 joints + 1 binary vacuum), got {action_type!r}."
        )

    frequency = pick("frequency", default=10)
    try:
        frequency = int(frequency)
    except Exception as exc:
        raise ParamError(f"[ERROR] invalid frequency: {frequency!r}") from exc
    if frequency <= 0:
        raise ParamError("[ERROR] frequency must be > 0")

    dtype_raw = args.dtype if args.dtype is not None else pick("dtype", default="auto")
    dtype = normalize_dtype(dtype_raw)

    chunk_raw = (
        args.action_chunk_steps
        if args.action_chunk_steps is not None
        else pick("action_chunk_steps", "chunk_steps", "n_action_steps", default=0)
    )
    try:
        action_chunk_steps = int(chunk_raw or 0)
    except Exception as exc:
        raise ParamError(f"[ERROR] invalid action_chunk_steps: {chunk_raw!r}") from exc
    if action_chunk_steps < 0:
        raise ParamError("[ERROR] action_chunk_steps must be >= 1 (or 0 for checkpoint default)")

    norm_stats_raw = args.norm_stats if args.norm_stats is not None else pick("norm_stats")
    param_bases = [params_dir, params_dir.parent, Path.cwd()]
    if norm_stats_raw not in (None, "", "null", "none"):
        raise ParamError(
            "[ERROR] --norm-stats override is rejected: the checkpoint QUANTILES "
            "postprocessor is authoritative for action unnormalization."
        )
    norm_stats = None

    tokenizer_raw = args.tokenizer_path if args.tokenizer_path is not None else pick("tokenizer_path")
    tokenizer_path = rel_path(tokenizer_raw, param_bases)
    if tokenizer_path is not None and not tokenizer_path.is_dir():
        raise ParamError(f"[ERROR] tokenizer directory not found: {tokenizer_path}")

    cameras_raw = args.cameras if args.cameras is not None else pick("cameras", default=None)
    cameras = normalize_cameras(cameras_raw) if cameras_raw is not None else derive_cameras(model_dir)

    device = str(args.device if args.device is not None else pick("device", default="auto")).strip()

    inference_seed_raw = (
        args.inference_seed
        if args.inference_seed is not None
        else pick("inference_seed", "server_seed", "seed", default=0)
    )
    try:
        inference_seed = int(inference_seed_raw)
    except Exception as exc:
        raise ParamError(f"[ERROR] invalid inference seed: {inference_seed_raw!r}") from exc

    random_seed_arg = args.random_seed if args.random_seed is not None else pick(
        "random_seed", "random_run_seed", default=None
    )
    if random_seed_arg in (None, "", "null", "none", "auto"):
        random_run_seed = secrets.randbits(31)
    else:
        try:
            random_run_seed = int(random_seed_arg)
        except Exception as exc:
            raise ParamError(f"[ERROR] invalid random seed: {random_seed_arg!r}") from exc

    fixed_episodes = args.fixed_episodes if args.fixed_episodes is not None else pick(
        "fixed_episodes", default=5
    )
    random_episodes = args.random_episodes if args.random_episodes is not None else pick(
        "random_episodes", default=5
    )
    try:
        fixed_episodes = int(fixed_episodes)
        random_episodes = int(random_episodes)
    except Exception as exc:
        raise ParamError("[ERROR] fixed/random episodes must be integers") from exc
    if not 0 <= fixed_episodes <= 5:
        raise ParamError("[ERROR] fixed_episodes must be between 0 and 5")
    if random_episodes <= 0:
        if fixed_episodes == 0:
            raise ParamError("[ERROR] at least one of fixed/random episodes must be > 0")
        random_candidates = 0
    else:
        random_candidates = (
            args.random_candidates
            if args.random_candidates is not None
            else pick("random_candidates", default=max(random_episodes * 20, 100))
        )
        random_candidates = int(random_candidates)
        if random_candidates < random_episodes:
            raise ParamError("[ERROR] random_candidates must be >= random_episodes")

    prompts = dict(DEFAULT_PROMPTS)
    raw_prompts = pick("prompts", "instructions", default=None)
    if isinstance(raw_prompts, dict):
        for task, text in raw_prompts.items():
            if task not in TASK_TO_CONFIG:
                raise ParamError(f"[ERROR] unknown task in prompts: {task}")
            if not isinstance(text, str) or not text.strip():
                raise ParamError(f"[ERROR] empty prompt for {task}")
            prompts[task] = text.strip()
    elif isinstance(raw_prompts, str) and raw_prompts.strip():
        for task in ALL_TASKS:
            prompts[task] = raw_prompts.strip()
    global_override = pick("instruction_override", default=None)
    if isinstance(global_override, str) and global_override.strip():
        for task in ALL_TASKS:
            prompts[task] = global_override.strip()
    for raw in args.prompt:
        prefix, sep, rest = raw.partition("=")
        if sep and prefix in TASK_TO_CONFIG:
            if not rest.strip():
                raise ParamError(f"[ERROR] empty prompt override for {prefix}")
            prompts[prefix] = rest.strip()
        else:
            if not raw.strip():
                raise ParamError("[ERROR] empty --prompt")
            for task in ALL_TASKS:
                prompts[task] = raw.strip()

    gpus_raw = args.gpus if args.gpus is not None else pick("gpus", default=None)
    gpus = detect_gpus(gpus_raw)

    conda_base = detect_conda_base()
    eval_env_explicit = (
        args.eval_env_conda_env
        or pick("eval_env_conda_env", default=None)
        or os.environ.get("EVAL_ENV_CONDA_ENV")
    )
    policy_env_explicit = (
        args.policy_env
        or pick("policy_env", "policy_python", "policy_conda_env", default=None)
    )
    if args.dry_run:
        # Zero-GPU, fast preview: do not probe conda envs (cold torch/lerobot import
        # is slow on NAS). Real runs detect both below.
        eval_env = str(eval_env_explicit) if eval_env_explicit else "RoboTwin_py310"
        policy_python, policy_probe = "(dry-run: not probed)", ""
    else:
        eval_env = detect_eval_env(
            str(eval_env_explicit) if eval_env_explicit else None, conda_base
        )
        policy_python, policy_probe = detect_policy_python(
            root, str(policy_env_explicit) if policy_env_explicit else None, conda_base
        )

    try:
        from yaml import safe_load  # noqa: F401

        params_has_yaml = True
    except Exception:
        params_has_yaml = False

    settings = {
        "model_path_input": str(Path(str(model_path_raw)).expanduser()),
        "model_dir": model_dir,
        "action_type": action_type,
        "frequency": frequency,
        "dtype": dtype,
        "action_chunk_steps": action_chunk_steps,
        "norm_stats": norm_stats,
        "tokenizer_path": tokenizer_path,
        "cameras": cameras,
        "device": device,
        "inference_seed": inference_seed,
        "random_run_seed": random_run_seed,
        "fixed_episodes": fixed_episodes,
        "random_episodes": random_episodes,
        "random_candidates": random_candidates,
        "prompts": prompts,
        "gpus": gpus,
        "eval_env_conda_env": eval_env,
        "policy_python": policy_python,
        "policy_probe": policy_probe,
        "ckpt_label": re.sub(r"[^A-Za-z0-9_.-]+", "_", model_dir.parent.name or "lerobot_pi05"),
        "task_name": TASK_NAME,
        "env_cfg_type": ENV_CFG_TYPE,
        "checkpoint_sha256": None if args.dry_run else checkpoint_sha256(model_dir),
        "provenance": load_provenance(root),
        "rhythm": {
            "control_hz": 60, "camera_hz": 10, "stride": 6,
            "n_exec": action_chunk_steps or _ckpt_n_action_steps(model_dir),
        },
        "max_ticks": args.max_ticks,
    }
    return settings


def _ckpt_n_action_steps(model_dir: Path) -> int:
    try:
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        return int(cfg.get("n_action_steps", 10))
    except Exception:
        return 10


# ---------------------------------------------------------------------------
# Job construction and execution
# ---------------------------------------------------------------------------

def build_jobs(
    tasks: list[str],
    root: Path,
    settings: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, list[int]]]:
    fixed_by_task: dict[str, list[int]] = {}
    specs_by_task: dict[str, dict[str, Any]] = {}
    for task in ALL_TASKS:
        path = _resolve_seed_file(root, task)
        seeds = read_seed_file(path)
        indices = fixed_indices(len(seeds))
        fixed_by_task[task] = [seeds[idx] for idx in indices]
        spec_path = root / "seeds" / f"{task}_specs.json"
        if spec_path.is_file():
            try:
                specs_by_task[task] = json.loads(spec_path.read_text(encoding="utf-8"))
            except Exception:
                specs_by_task[task] = {}
        else:
            specs_by_task[task] = {}

    exclusion_union = collect_exclusion_union(root)
    rng = random.Random(int(settings["random_run_seed"]))
    used_random: set[int] = set()
    max_seed = 2**31 - 2
    random_pool_by_task: dict[str, list[int]] = {}
    if settings["random_episodes"] > 0:
        for task in tasks:
            pool: list[int] = []
            while len(pool) < settings["random_candidates"]:
                seed = rng.randrange(1, max_seed)
                if seed in exclusion_union or seed in used_random:
                    continue
                used_random.add(seed)
                pool.append(seed)
            random_pool_by_task[task] = pool

    jobs: list[dict[str, Any]] = []
    for task in tasks:
        if settings["fixed_episodes"] > 0:
            seeds = fixed_by_task[task][: settings["fixed_episodes"]]
            all_specs = specs_by_task.get(task, {})
            fixed_specs = {str(seed): all_specs[str(seed)] for seed in seeds if str(seed) in all_specs}
            missing = [seed for seed in seeds if str(seed) not in all_specs]
            if missing:
                raise ParamError(f"[ERROR] fixed seeds {missing} for {task} missing from seeds/{task}_specs.json")
            jobs.append(
                {
                    "task": task,
                    "variant": task,
                    "task_config": ENV_CFG_TYPE,
                    "split": "fixed",
                    "seeds": seeds,
                    "target": len(seeds),
                    "expert_check": False,
                    "prompt": settings["prompts"][task],
                    "fixed_specs": fixed_specs,
                }
            )
        if settings["random_episodes"] > 0:
            jobs.append(
                {
                    "task": task,
                    "variant": task,
                    "task_config": ENV_CFG_TYPE,
                    "split": "random",
                    "seeds": random_pool_by_task[task],
                    "target": settings["random_episodes"],
                    "expert_check": True,
                    "prompt": settings["prompts"][task],
                }
            )
    # Interleave splits so first wave covers fixed/random across GPUs when possible.
    jobs.sort(key=lambda job: ({"fixed": 0, "random": 1}[job["split"]], ALL_TASKS.index(job["task"])))
    return jobs, fixed_by_task


def write_args_file(path: Path, lines: list[str]) -> None:
    cleaned = [str(line).replace("\r", " ").replace("\n", " ") for line in lines]
    path.write_text("\n".join(cleaned) + "\n", encoding="utf-8")


def parse_scene_log(log_path: Path) -> dict[str, Any]:
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    clean = ANSI_RE.sub("", text)
    rates = RATE_RE.findall(clean)
    episodes_map: dict[int, dict[str, Any]] = {}
    for match in EPISODE_RE.finditer(clean):
        episode_id = int(match.group(1))
        episodes_map[episode_id] = {
            "episode_id": episode_id,
            "seed": int(match.group(3)),
            "success": match.group(4) == "True",
        }
    episodes = [episodes_map[key] for key in sorted(episodes_map)]
    rate = None
    if rates:
        success, completed = int(rates[-1][0]), int(rates[-1][1])
        rate = {
            "success": success,
            "completed": completed,
            "pass_rate": round(success / completed * 100, 1) if completed else 0.0,
        }
    return {"rate": rate, "episodes": episodes, "clean_text": clean}


def run_job(
    *,
    job: dict[str, Any],
    gpu: str,
    root: Path,
    output_dir: Path,
    settings: dict[str, Any],
    print_lock: threading.Lock,
) -> dict[str, Any]:
    task = job["task"]
    split = job["split"]
    scene_dir = output_dir / "scenes" / task / split
    scene_dir.mkdir(parents=True, exist_ok=True)
    args_file = scene_dir / "eval.args"
    log_path = scene_dir / "eval.log"

    seed_csv = ",".join(str(seed) for seed in job["seeds"])
    arg_lines = [
        "--variant", job["variant"],
        "--seed_list", seed_csv,
        "--test_num", str(job["target"]),
        "--eval_batch", "true",
        "--expert_check", "true" if job["expert_check"] else "false",
        "--frequency", str(settings["frequency"]),
        "--num_workers", "1",
        "--instruction_override", job["prompt"],
        "--save_dir", str(scene_dir),
    ]
    if job["split"] == "fixed":
        spec_file = scene_dir / "fixed_specs.json"
        spec_file.write_text(
            json.dumps(job["fixed_specs"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        arg_lines += ["--spec_file", str(spec_file)]
    if settings.get("max_ticks"):
        arg_lines += ["--max_ticks", str(int(settings["max_ticks"]))]
    write_args_file(args_file, arg_lines)

    policy_script = root / "XPolicyLab" / "policy" / POLICY_NAME / "eval.sh"
    command = [
        "bash", str(policy_script),
        "RoboTwin", TASK_NAME, settings["ckpt_label"], ENV_CFG_TYPE,
        settings["action_type"], str(settings["inference_seed"]),
        str(gpu), str(gpu), "auto", settings["eval_env_conda_env"],
    ]

    env = os.environ.copy()
    env["ROBOTWIN_EVAL_ARGS_FILE"] = str(args_file)
    env["PYTHONUNBUFFERED"] = "1"
    env["LEROBOT_PI05_MODEL_PATH"] = str(settings["model_dir"])
    env["LEROBOT_PI05_PYTHON"] = str(settings["policy_python"])
    env["LEROBOT_PI05_CAMERAS"] = ",".join(settings["cameras"])
    if settings["dtype"] != "auto":
        env["LEROBOT_PI05_DTYPE"] = settings["dtype"]
    else:
        env.pop("LEROBOT_PI05_DTYPE", None)
    if settings["action_chunk_steps"] > 0:
        env["LEROBOT_PI05_ACTION_CHUNK_STEPS"] = str(settings["action_chunk_steps"])
    else:
        env.pop("LEROBOT_PI05_ACTION_CHUNK_STEPS", None)
    if settings["norm_stats"] is not None:
        env["LEROBOT_PI05_NORM_STATS"] = str(settings["norm_stats"])
    else:
        env.pop("LEROBOT_PI05_NORM_STATS", None)
    if settings["tokenizer_path"] is not None:
        env["LEROBOT_PI05_TOKENIZER_PATH"] = str(settings["tokenizer_path"])
    else:
        env.pop("LEROBOT_PI05_TOKENIZER_PATH", None)
    if settings["device"] and settings["device"].lower() not in ("", "auto"):
        env["LEROBOT_PI05_DEVICE"] = settings["device"]
    else:
        env.pop("LEROBOT_PI05_DEVICE", None)

    result = {
        "task": task,
        "task_config": job["task_config"],
        "split": split,
        "prompt": job["prompt"],
        "expert_check": job["expert_check"],
        "target": job["target"],
        "status": "pending",
        "success": 0,
        "completed": 0,
        "pass_rate": 0.0,
        "episodes": [],
        "seeds_evaluated": [],
        "seeds": None,
        "log": str(log_path),
        "args_file": str(args_file),
        "command": command,
        "gpu": gpu,
    }

    start_msg = (
        f"[{datetime.now().strftime('%T')}] START {task}/{split} gpu={gpu} "
        f"target={job['target']} expert_check={job['expert_check']}"
    )
    with print_lock:
        print(start_msg, flush=True)

    returncode = 1
    with log_path.open("w", encoding="utf-8") as log_handle:
        try:
            proc = subprocess.Popen(
                command,
                cwd=str(root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except Exception as exc:
            log_handle.write(f"failed to start job: {exc}\n")
            result["status"] = "error"
            result["error"] = f"failed to start job: {exc}"
            with print_lock:
                print(f"[{datetime.now().strftime('%T')}] ERROR {task}/{split}: {exc}", flush=True)
            return result
        assert proc.stdout is not None
        for line in proc.stdout:
            log_handle.write(line)
            log_handle.flush()
            clean = ANSI_RE.sub("", line)
            match = EPISODE_RE.search(clean)
            if match:
                with print_lock:
                    rate = re.search(r"batch success:\s*(\d+)/(\d+)", clean)
                    extra = ""
                    if rate:
                        extra = f" ({rate.group(1)}/{rate.group(2)})"
                    print(
                        f"[{datetime.now().strftime('%T')}] {task}/{split} "
                        f"seed={match.group(3)} success={match.group(4)}{extra}",
                        flush=True,
                    )
        returncode = proc.wait()

    parsed = parse_scene_log(log_path)
    result["episodes"] = parsed["episodes"]
    result["seeds_evaluated"] = [episode["seed"] for episode in parsed["episodes"]]
    # 新计分：读 scene evaluation.json（eval_policy_pallet 写入的过程/任务/综合分均值）。
    eval_json = scene_dir / "evaluation.json"
    if eval_json.is_file():
        try:
            doc = json.loads(eval_json.read_text(encoding="utf-8"))
            for key in ("process_mean", "task_mean", "overall_mean", "progress_mean"):
                if doc.get(key) is not None:
                    result[key] = doc[key]
            by_task = doc.get("by_task", {})
            if task in by_task:
                result["failure_codes"] = by_task[task].get("failure_codes", {})
        except Exception as exc:  # noqa: BLE001
            result["score_parse_error"] = f"{type(exc).__name__}: {exc}"
    if parsed["rate"]:
        result["success"] = parsed["rate"]["success"]
        result["completed"] = parsed["rate"]["completed"]
        result["pass_rate"] = parsed["rate"]["pass_rate"]
    else:
        # Fall back to episode records when the final summary line is absent.
        if parsed["episodes"]:
            done = len(parsed["episodes"])
            succ = sum(1 for ep in parsed["episodes"] if ep["success"])
            result["completed"] = done
            result["success"] = succ
            result["pass_rate"] = round(succ / done * 100, 1) if done else 0.0

    if returncode != 0:
        result["status"] = "error"
        result["error"] = f"exit code {returncode}"
        tail = "\n".join(parsed["clean_text"].splitlines()[-25:])
        result["log_tail"] = tail
        with print_lock:
            print(
                f"[{datetime.now().strftime('%T')}] ERROR {task}/{split} rc={returncode} "
                f"(log: {log_path})",
                flush=True,
            )
    elif not parsed["rate"]:
        result["status"] = "error"
        result["error"] = "no success rate found in log"
        result["log_tail"] = "\n".join(parsed["clean_text"].splitlines()[-25:])
        with print_lock:
            print(f"[{datetime.now().strftime('%T')}] ERROR {task}/{split} no success rate", flush=True)
    elif result["completed"] < job["target"]:
        result["status"] = "incomplete"
        result["error"] = (
            f"completed {result['completed']}/{job['target']} episodes; random candidates exhausted"
        )
        with print_lock:
            print(
                f"[{datetime.now().strftime('%T')}] INCOMPLETE {task}/{split} "
                f"{result['success']}/{result['completed']} (target {job['target']})",
                flush=True,
            )
    else:
        result["status"] = "ok"
        with print_lock:
            print(
                f"[{datetime.now().strftime('%T')}] DONE {task}/{split} "
                f"{result['success']}/{result['completed']} = {result['pass_rate']}%",
                flush=True,
            )
    return result


def summarize(
    tasks: list[str],
    job_results: dict[tuple[str, str], dict[str, Any]],
    settings: dict[str, Any],
    output_dir: Path,
) -> tuple[dict[str, Any], str]:
    scenes_summary: list[dict[str, Any]] = []
    split_totals = {
        "fixed": {"success": 0, "completed": 0, "target": 0},
        "random": {"success": 0, "completed": 0, "target": 0},
    }
    for task in tasks:
        scene_entry: dict[str, Any] = {"task": task, "task_config": TASK_TO_CONFIG[task]}
        scene_success = 0
        scene_completed = 0
        scene_target = 0
        for split in ("fixed", "random"):
            job = job_results.get((task, split))
            if job is None:
                continue
            split_entry = {
                "status": job["status"],
                "success": job["success"],
                "completed": job["completed"],
                "target": job["target"],
                "pass_rate": job["pass_rate"],
                "seeds_evaluated": job["seeds_evaluated"],
                "episodes": job["episodes"],
                "log": job["log"],
                "process_mean": job.get("process_mean"),
                "task_mean": job.get("task_mean"),
                "overall_mean": job.get("overall_mean"),
            }
            if job.get("error"):
                split_entry["error"] = job["error"]
            scene_entry[split] = split_entry
            scene_success += job["success"]
            scene_completed += job["completed"]
            scene_target += job["target"]
            split_totals[split]["success"] += job["success"]
            split_totals[split]["completed"] += job["completed"]
            split_totals[split]["target"] += job["target"]
        def _scene_mean(key):
            vals = [scene_entry[s][key] for s in ("fixed", "random")
                    if s in scene_entry and scene_entry[s].get(key) is not None]
            return round(sum(vals) / len(vals), 6) if vals else None
        scene_entry["total"] = {
            "success": scene_success,
            "completed": scene_completed,
            "target": scene_target,
            "pass_rate": round(scene_success / scene_completed * 100, 1) if scene_completed else 0.0,
            "process_mean": _scene_mean("process_mean"),
            "task_mean": _scene_mean("task_mean"),
            "overall_mean": _scene_mean("overall_mean"),
        }
        scenes_summary.append(scene_entry)

    for split in ("fixed", "random"):
        completed = split_totals[split]["completed"]
        split_totals[split]["pass_rate"] = (
            round(split_totals[split]["success"] / completed * 100, 1) if completed else 0.0
        )
    total_success = sum(item["success"] for item in split_totals.values())
    total_completed = sum(item["completed"] for item in split_totals.values())
    total_target = sum(item["target"] for item in split_totals.values())
    total = {
        "success": total_success,
        "completed": total_completed,
        "target": total_target,
        "pass_rate": round(total_success / total_completed * 100, 1) if total_completed else 0.0,
    }
    # 等权聚合：任务间等权（各任务场景综合均值的均值）；过程/任务等权已含于 overall。
    def _tasks_mean(key):
        vals = [s["total"][key] for s in scenes_summary if s["total"].get(key) is not None]
        return round(sum(vals) / len(vals), 6) if vals else None
    process_mean = _tasks_mean("process_mean")
    task_mean = _tasks_mean("task_mean")
    overall_mean = _tasks_mean("overall_mean")

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model_path": str(settings["model_dir"]),
        "policy_name": POLICY_NAME,
        "action_type": settings["action_type"],
        "frequency": settings["frequency"],
        "dtype": settings["dtype"],
        "action_chunk_steps": settings["action_chunk_steps"] or "checkpoint_default",
        "cameras": settings["cameras"],
        "inference_seed": settings["inference_seed"],
        "fixed_seed_rule": (
            "5 equidistant training seeds per variant over the ascending clean-eligible "
            "union (indices round(i*(n-1)/4), i=0..4); scene-reproduction gated"
        ),
        "random_seed_rule": (
            "fresh random seeds generated per run, excluding training union + published "
            "data/palletizing_v3*/T*/seed.txt + mission/recollect_seeds/T*.txt; "
            "scripted-expert validated, unsolvable layouts skipped and refilled"
        ),
        "contract": {
            "banner": "NEW CONTRACT - not comparable to legacy binary 0/102",
            "task": TASK_NAME,
            "env_cfg_type": ENV_CFG_TYPE,
            "action_dim": 7,
            "source_fingerprint": settings.get("provenance", {}).get("source_fingerprint"),
            "training_data": settings.get("provenance", {}).get("training_data"),
            "cameras": settings["cameras"],
            "checkpoint_sha256": settings.get("checkpoint_sha256"),
            "dtype": settings["dtype"],
            "rhythm": settings.get("rhythm"),
            "scoring": "process_score (per-carton final-state) + task_score (completion/compliance/space); "
                       "no early-stop on recoverable faults; settle at max-time; equal weights "
                       "across tasks/scenes/process/task; legacy binary success retained as secondary",
        },
        "scenes": scenes_summary,
        "fixed": split_totals["fixed"],
        "random": split_totals["random"],
        "total": total,
        "process_mean": process_mean,
        "task_mean": task_mean,
        "overall_mean": overall_mean,
    }

    lines = [
        "=== NEW CONTRACT (palletizing_v3, 5 fixed + 5 random per variant) ===",
        "=== NOT comparable to the legacy binary 0/102 contract ===",
        f"model: {settings['model_dir']}",
        f"date: {summary['created_at']}",
        f"policy: {POLICY_NAME}  action_type={settings['action_type']}  "
        f"frequency={settings['frequency']}  dtype={settings['dtype']}  "
        f"chunk_steps={summary['action_chunk_steps']}",
        "",
        f"PRIMARY SCORE (equal-weight): overall={overall_mean}  process={process_mean}  task={task_mean}",
        "",
        f"{'variant':<10} {'fixed':>9} {'random':>9} {'binary':>12} {'process':>9} {'task':>9} {'overall':>9}",
    ]
    for scene in scenes_summary:
        fixed = scene.get("fixed")
        random_part = scene.get("random")
        fixed_txt = f"{fixed['success']}/{fixed['completed']}" if fixed else "-"
        random_txt = f"{random_part['success']}/{random_part['completed']}" if random_part else "-"
        total_part = scene["total"]
        def _fmt(v):
            return f"{v:.3f}" if isinstance(v, (int, float)) else "-"
        lines.append(
            f"{scene['task']:<10} {fixed_txt:>9} {random_txt:>9} "
            f"{total_part['success']}/{total_part['completed']} ({total_part['pass_rate']:.0f}%) "
            f"{_fmt(total_part.get('process_mean')):>9} {_fmt(total_part.get('task_mean')):>9} "
            f"{_fmt(total_part.get('overall_mean')):>9}"
        )
    lines += [
        "",
        f"FIXED  {split_totals['fixed']['success']}/{split_totals['fixed']['completed']} "
        f"= {split_totals['fixed']['pass_rate']:.1f}%",
        f"RANDOM {split_totals['random']['success']}/{split_totals['random']['completed']} "
        f"= {split_totals['random']['pass_rate']:.1f}%",
        f"TOTAL  {total['success']}/{total['completed']} = {total['pass_rate']:.1f}%  (legacy binary, secondary)",
        f"SCORE  overall={overall_mean}  process={process_mean}  task={task_mean}  (primary, equal-weight)",
        "",
        "--- contract ---",
        f"task={TASK_NAME}  env_cfg_type={ENV_CFG_TYPE}  action_dim=7 (6 joints + binary vacuum)",
        f"source_fingerprint={summary['contract']['source_fingerprint']}",
        f"training_data={summary['contract']['training_data']}",
        f"cameras={','.join(settings['cameras'])}",
        f"checkpoint_sha256={summary['contract']['checkpoint_sha256']}",
        f"rhythm={settings.get('rhythm')}",
        "scoring=process(per-carton final-state)+task(completion/compliance/space); no early-stop; "
        "settle at max-time; equal weights; env/assets frozen (1mm seal tolerance unchanged)",
    ]
    return summary, "\n".join(lines)


def require_idle_gpus(gpus: list[str], mem_idle_mib: int = 256) -> list[str]:
    """Strict GPU-idle precheck: util==0 and memory.used<=mem_idle_mib. Returns busy ids.

    Collection/eval require idle GPUs. nvidia-smi primary; rocm-smi fallback for AMD.
    If neither tool is present the check cannot run and is skipped (returns []).
    """
    busy: list[str] = []
    nvidia = shutil.which("nvidia-smi")
    rocm = shutil.which("rocm-smi")
    for gpu in gpus:
        if nvidia:
            try:
                proc = subprocess.run(
                    [nvidia, "-i", str(gpu),
                     "--query-gpu=utilization.gpu,memory.used",
                     "--format=csv,noheader,nounits"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=15,
                )
                fields = [tok.strip() for tok in proc.stdout.strip().split(",")]
                if len(fields) >= 2:
                    util = int(fields[0])
                    mem = int(fields[1])
                    if util != 0 or mem > mem_idle_mib:
                        busy.append(f"{gpu}(util={util}%,mem={mem}MiB)")
                    continue
            except Exception:
                pass
        if rocm:
            try:
                proc = subprocess.run(
                    [rocm, "-d", str(gpu), "--showuse", "--showmemuse", "--csv"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=15,
                )
                text = proc.stdout
                use = re.search(r"GPU use\s*\(%\)\s*,\s*(\d+)", text)
                mem = re.search(r"Memory used\s*\(%\)\s*,\s*(\d+)", text)
                util = int(use.group(1)) if use else 0
                mem_pct = int(mem.group(1)) if mem else 0
                if util != 0 or mem_pct > 1:
                    busy.append(f"{gpu}(rocm util={util}%,mem={mem_pct}%)")
                continue
            except Exception:
                pass
        # No tool available for this gpu: cannot verify, do not block.
    return busy


def main() -> int:
    args = parse_args()
    root = resolve_root(args.root)
    tasks = parse_task_list(args.tasks)
    settings = build_settings(args, root)
    jobs, _fixed_by_task = build_jobs(tasks, root, settings)

    if args.output_dir:
        output_dir = args.output_dir.expanduser().resolve()
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = root / "eval_result" / "eval_submission" / stamp
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72, flush=True)
    print(f"model_dir         : {settings['model_dir']}", flush=True)
    print(f"action_type       : {settings['action_type']}   frequency={settings['frequency']}", flush=True)
    print(f"dtype             : {settings['dtype']}   "
          f"action_chunk_steps={settings['action_chunk_steps'] or 'checkpoint_default'}   "
          f"cameras={','.join(settings['cameras'])}", flush=True)
    print(f"inference_seed    : {settings['inference_seed']}   "
          f"fixed={settings['fixed_episodes']}/scene   random={settings['random_episodes']}/scene", flush=True)
    print(f"eval_env          : {settings['eval_env_conda_env']}", flush=True)
    print(f"policy_python     : {settings['policy_python']}  ({settings['policy_probe']})", flush=True)
    print(f"gpus              : {settings['gpus']}", flush=True)
    print(f"output_dir        : {output_dir}", flush=True)
    print(f"contract          : NEW (palletizing_v3 5fixed+5random) - NOT comparable to legacy 0/102", flush=True)
    print(f"source_fingerprint: {settings.get('provenance', {}).get('source_fingerprint')}", flush=True)
    print("=" * 72, flush=True)

    if not args.dry_run and not args.allow_busy_gpus:
        busy = require_idle_gpus(settings["gpus"])
        if busy:
            print(f"[ERROR] GPUs not idle: {', '.join(busy)}. Collection/eval require strict-idle GPUs.", flush=True)
            print("        Wait for idle, choose idle --gpus, or pass --allow-busy-gpus to override.", flush=True)
            return 1

    if args.dry_run:
        for idx, job in enumerate(jobs):
            gpu = settings["gpus"][idx % len(settings["gpus"])]
            preview = job["seeds"] if job["split"] == "fixed" else (
                f"{len(job['seeds'])} fresh random candidates (excluded collection seeds)"
            )
            print(
                f"[dry-run] {job['task']}/{job['split']} gpu={gpu} target={job['target']} "
                f"expert_check={job['expert_check']} seeds={preview}",
                flush=True,
            )
        return 0

    job_results: dict[tuple[str, str], dict[str, Any]] = {}
    print_lock = threading.Lock()
    max_workers = args.max_parallel or len(settings["gpus"])
    max_workers = max(1, min(max_workers, len(jobs)))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {}
        for idx, job in enumerate(jobs):
            gpu = settings["gpus"][idx % len(settings["gpus"])]
            future = executor.submit(
                run_job,
                job=job,
                gpu=gpu,
                root=root,
                output_dir=output_dir,
                settings=settings,
                print_lock=print_lock,
            )
            future_map[future] = (job["task"], job["split"])
        for future in as_completed(future_map):
            key = future_map[future]
            try:
                job_results[key] = future.result()
            except Exception as exc:
                job_results[key] = {
                    "task": key[0],
                    "task_config": TASK_TO_CONFIG[key[0]],
                    "split": key[1],
                    "prompt": settings["prompts"][key[0]],
                    "expert_check": key[1] == "random",
                    "target": settings["random_episodes"] if key[1] == "random" else settings["fixed_episodes"],
                    "status": "error",
                    "success": 0,
                    "completed": 0,
                    "pass_rate": 0.0,
                    "episodes": [],
                    "seeds_evaluated": [],
                    "log": "",
                    "error": repr(exc),
                }

    summary, summary_text = summarize(tasks, job_results, settings, output_dir)
    summary_json = output_dir / "summary.json"
    summary_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary_txt = output_dir / "summary.txt"
    summary_txt.write_text(summary_text + "\n", encoding="utf-8")

    print("", flush=True)
    print(summary_text, flush=True)
    print(f"summary.json: {summary_json}", flush=True)
    print(f"summary.txt : {summary_txt}", flush=True)
    print(f"logs        : {output_dir / 'scenes'}", flush=True)

    failed = any(item["status"] != "ok" for item in job_results.values())
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[INTERRUPTED]", file=sys.stderr)
        sys.exit(130)
