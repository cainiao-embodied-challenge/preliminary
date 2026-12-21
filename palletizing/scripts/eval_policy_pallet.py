"""Dedicated palletizing_v3 eval client (RoboTwin_py310 / sapien).

PalletTaskV3 is a standalone class, not a Base_Task: it has no is_test /
plan_success / eval_success / set_instruction / is_episode_end. The induction
dual-arm client (eval_policy_xpolicylab.py) cannot drive it, so this client ports
that file's batch *skeleton* (mp-spawn worker, seed queue, skip/refill, canonical
logs, os._exit teardown) onto the verified pallet plumbing:

  * task lifecycle / success audit / repro gate  -> eval_pallet_v3.py (library)
  * 10 Hz <-> 60 Hz STRIDE-6 interpolation rhythm -> policies/pallet_v3_pi05_bridge.py
  * random spec generation                        -> scripts/run_pallet_v3_batch._make_spec
  * transport                                     -> client_server.tcp.model_client (legacy_tcp)

One request = one chunk of n_exec absolute-joint + binary-vacuum rows. The rhythm
gate lives here (the sim client), not in the adapter. The adapter is stateful and
single-env, so num_workers is clamped to 1: concurrent workers would interleave
configure/reset RPCs on one policy server and corrupt episode state.

New contract: 5 fixed (equidistant training seeds, repro-gated) + 5 random
(on-site generated, expert-prechecked, skip/refill) per variant. Scores are NOT
comparable to the legacy binary 0/102 contract.
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import queue
import random
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
XPL_ROOT = ROOT / "XPolicyLab"
for _p in (str(ROOT), str(XPL_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.collect_pallet_v3 import dataset, make_task, VARIANTS  # noqa: E402
from scripts.run_pallet_v3_batch import _make_spec  # noqa: E402
import eval_pallet_v3 as pallet_lib  # noqa: E402  (repro_check / progress_of / summarize)
import pallet_v3_scoring as scoring  # noqa: E402  (no-early-stop / 终态过程分+任务分)
from client_server.tcp.model_client import ModelClient  # noqa: E402

STRIDE = int(dataset.STRIDE)          # 6
CONTROL_HZ = int(dataset.CONTROL_HZ)  # 60
CAMERA_HZ = int(dataset.CAMERA_HZ)    # 10
TASK_NAME = "palletizing_v3"


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "y"}:
            return True
        if lowered in {"false", "0", "no", "n"}:
            return False
    return bool(value)


def parse_seed_list(value: Any) -> list[int]:
    """Accept a comma/whitespace list, a JSON list, or a path to a seed file."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    text = str(value).strip()
    if not text:
        return []
    path = Path(text).expanduser()
    try:
        is_file = path.is_file()
    except OSError:
        is_file = False
    if is_file:
        text = path.read_text(encoding="utf-8")
    text = text.strip()
    if text.startswith("["):
        return [int(v) for v in json.loads(text)]
    tokens = text.replace(",", " ").split()
    return [int(tok) for tok in tokens if tok]


def safe_close(task: Any) -> None:
    if task is None:
        return
    try:
        task.close_env()
    except Exception:
        pass


class PalletPolicy:
    """TCP-backed rhythm gate. Ports BridgePolicy.__call__ math verbatim.

    The eval loop calls this every 60 Hz control tick; a chunk element may only
    advance on a native 10 Hz camera sample (tick % STRIDE == 0), and one
    inference covers n_exec elements. Each element is linearly expanded across
    its STRIDE ticks (fraction = (tick % STRIDE + 1) / STRIDE) rather than
    step-and-held, against the 1 mm seal tolerance.
    """

    def __init__(self, client: ModelClient, cameras: tuple[str, ...], n_exec: int, stride: int = STRIDE):
        self.client = client
        self.cameras = tuple(cameras)
        self.n_exec = int(n_exec)
        self.stride = int(stride)
        self.instruction = ""
        self.reset()

    def configure(self, spec: dict[str, Any]) -> None:
        if "qlimits" not in spec:
            raise ValueError("configure() needs qlimits from task.robot.qlimits")
        self.qlimits = np.asarray(spec["qlimits"], dtype=np.float32)
        self.instruction = str(spec.get("instruction", ""))
        self.client.call("prepare_case", dict(spec))
        self.client.call("reset")
        self.reset()

    def reset(self) -> None:
        self._queue: list[np.ndarray] = []
        self._held: np.ndarray | None = None
        self._start: np.ndarray | None = None
        self._end: np.ndarray | None = None
        self._last_tick: int | None = None
        self._last_action: np.ndarray | None = None
        self.infer_ticks: list[int] = []
        self.n_ticks = 0
        self.seal_ticks = 0
        self.first_seal_tick: int | None = None
        self.max_cups = 0

    def _infer(self, obs: dict[str, Any]) -> list[np.ndarray]:
        vision: dict[str, Any] = {}
        for name in self.cameras:
            camera = obs["cameras"][name]
            rgb = np.asarray(camera["rgb"], dtype=np.uint8)
            vision[f"cam_{name}"] = {
                "color": rgb,
                "shape": list(rgb.shape),
                "intrinsic_matrix": np.asarray(camera.get("intrinsics"), dtype=np.float32),
                "extrinsics_matrix": np.asarray(camera.get("camera_from_world_cv"), dtype=np.float32),
            }
        v1_obs = {
            "data_format_version": "1.0",
            "instruction": self.instruction or str(obs.get("instruction", "")),
            "env_idx": 0,
            "vision": vision,
            # process_data._get_state_keys(obs, joint, single-arm) -> joint_state / ee_joint_state.
            "state": {
                "joint_state": np.asarray(obs["qpos"], dtype=np.float32).reshape(6),
                "ee_joint_state": np.asarray(obs["vacuum"], dtype=np.float32).reshape(1),
            },
            "additional_info": {"frequency": CAMERA_HZ},
        }
        self.client.call("update_obs", v1_obs)
        rows = self.client.call("get_action")
        if not isinstance(rows, list) or not rows:
            raise RuntimeError("Policy returned an empty action chunk")
        actions = np.stack([
            np.concatenate([
                np.asarray(row["arm_joint_state"], dtype=np.float32).reshape(6),
                np.asarray(row["ee_joint_state"], dtype=np.float32).reshape(1),
            ])
            for row in rows
        ])
        if actions.shape != (self.n_exec, 7) or not np.isfinite(actions).all():
            raise RuntimeError(f"Bad action block {actions.shape}")
        if not np.isin(actions[:, 6], (0.0, 1.0)).all():
            raise RuntimeError("Policy returned a non-binary vacuum")
        return [row for row in actions]

    def __call__(self, obs: dict[str, Any]) -> np.ndarray:
        tick = int(obs["tick"])
        if self._last_tick is not None and tick not in (self._last_tick, self._last_tick + 1):
            raise RuntimeError(f"Control ticks must advance by zero or one: {self._last_tick} -> {tick}")
        if tick == self._last_tick and self._last_action is not None:
            # motion_collision veto froze physics (env safety guard, tick unchanged):
            # replay the same commanded pose; the loop budget ends the episode.
            return self._last_action
        self._last_tick = tick
        self.n_ticks += 1
        cups = int(np.asarray(obs["active_cups"]).sum())
        if cups > 0:
            self.seal_ticks += 1
            self.max_cups = max(self.max_cups, cups)
            if self.first_seal_tick is None:
                self.first_seal_tick = tick
        if tick % self.stride == 0:
            if not self._queue:
                self._queue = self._infer(obs)
                self.infer_ticks.append(tick)
            self._held = self._queue.pop(0)
            self._start = self._end if self._end is not None else np.asarray(obs["qpos"], dtype=np.float32)
            self._end = np.asarray(self._held[:6], dtype=np.float32).copy()
        if self._held is None:
            raise RuntimeError("No action available before the first native sample")
        fraction = (tick % self.stride + 1) / self.stride
        q = self._start + (self._end - self._start) * fraction
        # Saturate at the physical joint stops (real-robot behavior) instead of letting
        # take_action raise on an out-of-limit target — no artificial system stop.
        qlimits = getattr(self, "qlimits", None)
        if qlimits is not None:
            q = np.clip(q, qlimits[:, 0], qlimits[:, 1])
        self._last_action = np.concatenate([q, self._held[6:]]).astype(np.float32)
        return self._last_action

    def stats(self) -> dict[str, Any]:
        worker = self.client.call("stats") or {}
        expected = (self.n_ticks + self.stride - 1) // self.stride
        return {
            **worker,
            "n_ticks": self.n_ticks,
            "n_infer_ticks": len(self.infer_ticks),
            "infer_ticks_head": self.infer_ticks[:5],
            "infer_interval_ok": all(
                b - a == self.stride * self.n_exec
                for a, b in zip(self.infer_ticks, self.infer_ticks[1:])
            ),
            "native_samples": expected,
            "sealed_ever": self.first_seal_tick is not None,
            "first_seal_tick": self.first_seal_tick,
            "seal_ticks": self.seal_ticks,
            "max_cups": self.max_cups,
            "stride": self.stride,
            "expansion": "interp_within_stride",
        }

    def trial_end(self, meta: dict[str, Any]) -> None:
        self.client.call("on_trial_end", dict(meta))


def _spec_extra(variant: str, spec: dict[str, Any]) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    if variant in ("T2", "T4") and spec.get("mix") is not None:
        extra["mix"] = spec["mix"]
    if spec.get("stress") is not None:
        extra["stress"] = spec["stress"]
    if spec.get("suction_scale") is not None:
        extra["suction_scale"] = spec["suction_scale"]
    return extra


def _success_conjunction(task: Any, report: dict[str, Any]) -> bool:
    # Verbatim eval_pallet_v3.py:218-220.
    return bool(
        task.done and task.success
        and report.get("success") is True
        and report.get("done") is True
        and report.get("audit", {}).get("passed") is True
        and not report.get("failure")
    )


def run_one_pallet_episode(
    worker_id: int,
    local_episode_id: int,
    seed: int,
    variant: str,
    usr_args: dict[str, Any],
    policy: PalletPolicy,
    *,
    test_num: int,
    episode_counter,
    fixed_specs: dict[str, Any] | None,
    expert_check: bool,
    instruction_override: str | None,
    max_ticks: int | None,
    config_path: str | None,
    save_dir: Path,
    eval_video_log: bool,
) -> dict[str, Any]:
    if fixed_specs is not None:
        spec = fixed_specs.get(str(seed))
        if spec is None:
            return {"type": "seed_skipped", "worker_id": worker_id, "seed": seed, "reason": "no_spec"}
        spec = dict(spec)
        spec["seed"] = seed
        spec["variant"] = variant
    else:
        spec = _make_spec(variant, seed, random.Random(seed), induce=False)
        spec["variant"] = variant

    # Expert precheck (random only): the scene must be expert-solvable before it
    # counts as an eval slot. Unstable / unsolvable seeds are skipped and refilled.
    if expert_check:
        probe = None
        try:
            probe = make_task(
                variant=variant, seed=seed, render=True, config_path=config_path,
                count=spec.get("count"),
                sku=spec.get("sku") if variant in ("T1", "T3") else None,
                **_spec_extra(variant, spec),
            )
            probe_report = probe.play_once()
            ok = _success_conjunction(probe, probe_report)
        except Exception as exc:  # noqa: BLE001 - setup/runtime instability is a skip, not a crash
            safe_close(probe)
            reason = "unstable" if isinstance(exc, RuntimeError) else "expert_error"
            print(f"[pallet] expert precheck skip seed={seed} reason={reason} err={type(exc).__name__}: {exc}", flush=True)
            return {"type": "seed_skipped", "worker_id": worker_id, "seed": seed, "reason": reason}
        safe_close(probe)
        if not ok:
            return {"type": "seed_skipped", "worker_id": worker_id, "seed": seed, "reason": "expert_failed"}

    episode_id = allocate_batch_episode_id(episode_counter, test_num)
    if episode_id is None:
        return {"type": "episode_slot_exhausted", "worker_id": worker_id}

    task = None
    success = False
    error: str | None = None
    report: dict[str, Any] = {"success": False, "done": False}
    provenance = repro = policy_stats = None
    policy_instruction = None
    wall_seconds = None
    scores = None
    ffmpeg = None
    video_size = None
    try:
        task = make_task(
            variant=variant, seed=seed, render=True, config_path=config_path,
            count=None if fixed_specs is not None else spec.get("count"),
            sku=spec.get("sku") if variant in ("T1", "T3") else None,
            **_spec_extra(variant, spec),
        )
        cfg = scoring.load_scoring_config()
        scoring.install_no_early_stop(task, cfg)
        provenance = {
            "source": dataset.source_fingerprint(task.config),
            "config": dataset.json_clean(task.config),
            "config_sha256": dataset.digest_config(task.config),
        }
        if not expert_check:
            # Fixed seeds carry a reproduction gate instead of an expert precheck.
            repro = pallet_lib.repro_check(task, spec, provenance)
            if not repro["ok"]:
                raise RuntimeError(f"Scene reproduction gate failed: {repro}")

        if max_ticks:
            # 评测侧运行时覆盖时限（env 文件冻结、指纹已在上方按原始 config 计算）。
            task.config['limits']['max_ticks'] = int(max_ticks)

        native_instruction = task.get_obs(include_images=False)["instruction"]
        policy_instruction = instruction_override or native_instruction
        policy.configure({
            **spec,
            "qlimits": task.robot.qlimits.tolist(),
            "variant": variant,
            "instruction": policy_instruction,
            "task_name": TASK_NAME,
            "action_type": "joint",
        })

        limit = scoring.loop_limit(task, cfg, max_ticks)
        need_overview = "overview" in policy.cameras
        images = None
        started = time.perf_counter()
        for _ in range(limit):
            if task.done:
                break
            current = task.get_obs(
                include_images=task.ticks % STRIDE == 0,
                include_depth=False,
                include_overview=need_overview,
            )
            if "cameras" in current:
                images = current["cameras"]
            if images is None:
                raise RuntimeError("No initial camera observation")
            current["cameras"] = images
            action = np.asarray(policy(dataset.policy_observation(current)), dtype=np.float32)
            if action.shape != (7,) or not np.isfinite(action).all() or action[6] not in (0.0, 1.0):
                raise ValueError("Policy must return finite absolute six-joint targets plus binary vacuum")
            tick = task.ticks
            task.take_action(action)
            advanced = task.ticks - tick
            # 关早停后 motion_collision veto 不步进物理（advanced==0）但不再置 done；
            # 容忍 0/1，仅以 done（time_limit/stable_success）或预算上限停止。
            if advanced not in (0, 1):
                raise RuntimeError("take_action advanced an unexpected number of control ticks")
            if eval_video_log and task.ticks % STRIDE == 0:
                frame = np.asarray(images["head"]["rgb"], dtype=np.uint8)
                if ffmpeg is None:
                    video_size = f"{frame.shape[1]}x{frame.shape[0]}"
                    ffmpeg = subprocess.Popen(
                        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                         "-pixel_format", "rgb24", "-video_size", video_size,
                         "-framerate", str(CAMERA_HZ), "-i", "-", "-pix_fmt", "yuv420p",
                         "-vcodec", "libx264", "-crf", "23",
                         str(save_dir / variant / f"seed_{seed:010d}" / "episode.mp4")],
                        stdin=subprocess.PIPE,
                    )
                if ffmpeg.stdin is not None:
                    ffmpeg.stdin.write(frame.tobytes())
        scoring.settle_wait(task, cfg)
        wall_seconds = time.perf_counter() - started
        report = task.report()
        success = _success_conjunction(task, report)
        scores = scoring.score_scene(task, variant, cfg, wall_seconds)
        if not task.done:
            error = "Evaluation control-tick budget exhausted"
        policy_stats = policy.stats()
        policy.trial_end({"task_name": TASK_NAME, "variant": variant, "seed": seed, "success": success})
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
        if task is not None:
            try:
                report = task.report()
            except Exception as report_error:  # noqa: BLE001
                report = {"success": False, "report_error": str(report_error)}
        success = False
        try:
            policy.trial_end({"task_name": TASK_NAME, "variant": variant, "seed": seed, "success": False})
        except Exception:  # noqa: BLE001
            pass
    finally:
        if ffmpeg is not None and ffmpeg.stdin is not None:
            try:
                ffmpeg.stdin.close()
                ffmpeg.wait(timeout=30)
            except Exception:  # noqa: BLE001
                pass
        safe_close(task)

    progress = pallet_lib.progress_of(report, variant)
    failure = report.get("failure") or {}
    scores = scores or {}
    directory = save_dir / variant / f"seed_{seed:010d}"
    directory.mkdir(parents=True, exist_ok=True)
    entry = {
        "variant": variant, "seed": seed, "success": success, "error": error,
        "report": report, "provenance": provenance,
        "policy_input": "get_obs_only_hold_last_RGB_10Hz",
        "expert_called": bool(expert_check),
        "group": spec.get("group"), "spec": spec, "progress": progress,
        "ticks": report.get("tick"),
        "sim_seconds": (report.get("tick") or 0) / CONTROL_HZ,
        "failure_code": failure.get("code"), "failure_message": failure.get("message"),
        "wall_seconds": wall_seconds, "policy_stats": policy_stats, "repro_check": repro,
        "instruction": policy_instruction,
        "process_score": scores.get("process_score"), "task_score": scores.get("task_score"),
        "overall_score": scores.get("overall_score"), "completion": scores.get("completion"),
        "compliance": scores.get("compliance"), "space_utilization": scores.get("space_utilization"),
        "completed": scores.get("completed"), "scoring": scores,
    }
    try:
        dataset.json_clean(entry)
    except (ValueError, TypeError) as exc:
        entry.update(success=False, error=f"Invalid report serialization: {exc}",
                     report={"success": False}, provenance=None)
        success = False
    dataset.atomic_json(directory / "report.json", entry)

    return {
        "type": "episode_done", "worker_id": worker_id, "episode_id": episode_id,
        "seed": seed, "variant": variant, "success": success, "error": error,
        "progress": progress, "group": spec.get("group"),
        "failure_code": entry["failure_code"],
        "process_score": scores.get("process_score"), "task_score": scores.get("task_score"),
        "overall_score": scores.get("overall_score"), "completion": scores.get("completion"),
        "compliance": scores.get("compliance"), "space_utilization": scores.get("space_utilization"),
        "complete_but_unstable": bool(progress == 1.0 and not success and error is None),
    }


def allocate_batch_episode_id(episode_counter, test_num: int) -> int | None:
    with episode_counter.get_lock():
        episode_id = int(episode_counter.value)
        if episode_id >= test_num:
            return None
        episode_counter.value = episode_id + 1
        return episode_id


def pallet_eval_worker(
    worker_id: int,
    usr_args: dict[str, Any],
    variant: str,
    save_dir: str,
    test_num: int,
    seed_queue,
    result_queue,
    stop_event,
    episode_counter,
) -> None:
    client = None
    try:
        host = usr_args.get("host") or "localhost"
        port = usr_args.get("port")
        if port is None:
            raise ValueError("port must be set for legacy_tcp pallet eval")
        client = ModelClient(host=host, port=int(port))
        info = client.call("info") or {}
        cameras = tuple(info.get("cameras") or ("head", "wrist"))
        n_exec = int(info.get("n_exec", 10))
        policy = PalletPolicy(client, cameras, n_exec, stride=STRIDE)

        fixed_specs = None
        spec_file = usr_args.get("spec_file")
        if spec_file:
            loaded = json.loads(Path(spec_file).read_text(encoding="utf-8"))
            fixed_specs = loaded.get(variant, loaded) if isinstance(loaded, dict) else None
            if isinstance(fixed_specs, dict) and "specs" in fixed_specs:
                fixed_specs = fixed_specs["specs"]

        expert_check = parse_bool(usr_args.get("expert_check", True))
        instruction_override = usr_args.get("instruction_override") or None
        max_ticks = usr_args.get("max_ticks")
        max_ticks = int(max_ticks) if max_ticks else None
        config_path = usr_args.get("config_path") or None
        eval_video_log = parse_bool(usr_args.get("eval_video_log", False))
        save_path = Path(save_dir)
        if eval_video_log:
            (save_path / variant).mkdir(parents=True, exist_ok=True)

        local_episode_id = 0
        while not stop_event.is_set():
            try:
                seed_value = seed_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            if seed_value is None or stop_event.is_set():
                break
            result = run_one_pallet_episode(
                worker_id, local_episode_id, int(seed_value), variant, usr_args, policy,
                test_num=test_num, episode_counter=episode_counter,
                fixed_specs=fixed_specs, expert_check=expert_check,
                instruction_override=instruction_override, max_ticks=max_ticks,
                config_path=config_path, save_dir=save_path, eval_video_log=eval_video_log,
            )
            local_episode_id += 1
            if result.get("type") == "episode_slot_exhausted":
                result_queue.put(result)
                stop_event.set()
                break
            result_queue.put(result)
    except Exception:  # noqa: BLE001
        result_queue.put({"type": "worker_error", "worker_id": worker_id, "traceback": traceback.format_exc()})
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass
        result_queue.put({"type": "worker_done", "worker_id": worker_id})


def main_batch(usr_args: dict[str, Any]) -> None:
    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    variant = usr_args.get("variant")
    if variant not in VARIANTS:
        raise ValueError(f"--variant must be one of {VARIANTS}, got {variant!r}")
    policy_name = usr_args.get("policy_name", "Lerobot_Pi05")
    save_dir = Path(usr_args.get("save_dir") or (ROOT / "eval_result" / "pallet_client" / f"{variant}_{current_time}"))
    save_dir.mkdir(parents=True, exist_ok=True)

    seeds = parse_seed_list(usr_args.get("seed_list"))
    if not seeds:
        raise ValueError("--seed_list must provide at least one seed (fixed seeds or random candidate pool)")
    test_num = int(usr_args.get("test_num") or len(seeds))
    requested_workers = int(usr_args.get("num_workers") or 1)
    # The adapter is stateful and single-env: one policy server, one sim client.
    worker_num = 1
    if requested_workers > 1:
        print(f"\033[33m[pallet]\033[0m num_workers={requested_workers} clamped to 1 "
              f"(stateful single-env Pi05 adapter; concurrent workers would corrupt episode state)", flush=True)

    expert_check = parse_bool(usr_args.get("expert_check", True))
    mode = "random" if expert_check else "fixed"
    print(f"\033[34mPallet Batch Eval:\033[0m variant={variant} mode={mode} workers={worker_num} "
          f"target_episodes={test_num} candidate_seeds={len(seeds)} policy={policy_name}", flush=True)
    print(f"\033[33m[Pallet Batch Eval]\033[0m NEW CONTRACT (5 fixed + 5 random per variant); "
          f"scores are NOT comparable to the legacy binary 0/102 contract.", flush=True)

    ctx = mp.get_context("spawn")
    seed_queue = ctx.Queue()
    result_queue = ctx.Queue()
    stop_event = ctx.Event()
    episode_counter = ctx.Value("i", 0)

    for seed_value in seeds:
        seed_queue.put(int(seed_value))
    for _ in range(worker_num):
        seed_queue.put(None)

    workers = [
        ctx.Process(
            target=pallet_eval_worker,
            args=(worker_id, copy.deepcopy(usr_args), variant, str(save_dir), test_num,
                  seed_queue, result_queue, stop_event, episode_counter),
            daemon=False,
        )
        for worker_id in range(worker_num)
    ]
    for worker in workers:
        worker.start()

    completed = 0
    success_num = 0
    skipped = 0
    worker_done = 0
    results: list[dict[str, Any]] = []
    try:
        while worker_done < worker_num:
            try:
                message = result_queue.get(timeout=1.0)
            except queue.Empty:
                if all(not worker.is_alive() for worker in workers):
                    break
                continue
            msg_type = message.get("type")
            if msg_type == "seed_skipped":
                skipped += 1
                print(f"\033[33m[pallet]\033[0m seed_skipped seed={message.get('seed')} "
                      f"reason={message.get('reason')} (skipped_total={skipped})", flush=True)
                continue
            if msg_type == "episode_done":
                if completed < test_num:
                    completed += 1
                    success_num += int(bool(message.get("success")))
                    results.append({
                        "variant": message.get("variant"), "seed": message.get("seed"),
                        "success": bool(message.get("success")), "error": message.get("error"),
                        "group": message.get("group"), "progress": message.get("progress"),
                        "failure_code": message.get("failure_code"),
                        "process_score": message.get("process_score"), "task_score": message.get("task_score"),
                        "overall_score": message.get("overall_score"), "completion": message.get("completion"),
                        "compliance": message.get("compliance"), "space_utilization": message.get("space_utilization"),
                        "complete_but_unstable": bool(message.get("complete_but_unstable")),
                    })
                    pct = round(success_num / completed * 100, 1)
                    print(
                        f"\033[93m{variant}\033[0m | episode={message.get('episode_id')} | "
                        f"worker={message.get('worker_id')} | seed={message.get('seed')} | "
                        f"success={message.get('success')} | "
                        f"process={message.get('process_score')} task={message.get('task_score')} "
                        f"overall={message.get('overall_score')} | "
                        f"batch success: \033[96m{success_num}/{completed}\033[0m => "
                        f"\033[95m{pct}%\033[0m",
                        flush=True,
                    )
                if completed >= test_num:
                    stop_event.set()
                continue
            if msg_type == "episode_slot_exhausted":
                stop_event.set()
                continue
            if msg_type == "worker_error":
                print(f"\033[91m[Pallet Worker Error]\033[0m worker={message.get('worker_id')}", flush=True)
                print(message.get("traceback", ""), flush=True)
                worker_done += 1
                continue
            if msg_type == "worker_done":
                worker_done += 1
                continue
        stop_event.set()
    finally:
        for _ in range(worker_num):
            try:
                seed_queue.put_nowait(None)
            except Exception:  # noqa: BLE001
                pass
        for worker in workers:
            worker.join(timeout=20)
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
            if worker.is_alive():
                worker.kill()
                worker.join(timeout=2)
        for q in (seed_queue, result_queue):
            try:
                q.close()
            except Exception:  # noqa: BLE001
                pass
            try:
                q.cancel_join_thread()
            except Exception:  # noqa: BLE001
                pass

    if completed == 0:
        raise RuntimeError(f"Pallet batch eval completed zero episodes. skipped_seeds={skipped}, candidates={len(seeds)}")

    summary = pallet_lib.summarize(results, [variant])
    summary["output"] = str(save_dir)
    summary["variant"] = variant
    summary["mode"] = mode
    summary["skipped_seeds"] = skipped
    summary["contract"] = "palletizing_v3_new_5fixed_5random"
    dataset.atomic_json(save_dir / "evaluation.json", summary)

    file_path = save_dir / "_result.txt"
    with open(file_path, "w", encoding="utf-8") as file:
        file.write(f"Timestamp: {current_time}\n\n")
        file.write(f"Variant: {variant}\n")
        file.write(f"Mode: {mode}\n")
        file.write(f"Batch Workers: {worker_num}\n")
        file.write(f"Skipped Seeds: {skipped}\n")
        file.write(str(success_num / completed))

    print(f"Data has been saved to {file_path}", flush=True)
    print(f"Final batch success rate: {success_num}/{completed} = {round(success_num / completed * 100, 1)}%", flush=True)
    print(f"Final batch scores: process={summary.get('process_mean')} task={summary.get('task_mean')} "
          f"overall={summary.get('overall_mean')}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    # Sapien/CUDA in the spawned child routinely deadlocks normal interpreter
    # teardown; results are already on disk.
    os._exit(0)


def parse_args() -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="palletizing_v3 dedicated eval client (legacy_tcp)")
    # Standard args from run_sim_env_client.sh / eval_policy.sh.
    parser.add_argument("--bench_name", default="RoboTwin")
    parser.add_argument("--task_name", default=TASK_NAME)
    parser.add_argument("--env_cfg_type", default="single_ur5_suction")
    parser.add_argument("--policy_name", default="Lerobot_Pi05")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--protocol", default="legacy_tcp")
    parser.add_argument("--eval_batch", default="true")
    parser.add_argument("--root_dir", default=str(ROOT))
    parser.add_argument("--device_id", default="0")
    parser.add_argument("--additional_info", default="")
    parser.add_argument("--seed", default="0")
    # Pallet-specific args (from ROBOTWIN_EVAL_ARGS_FILE written by eval_submission).
    parser.add_argument("--variant", required=True, choices=(*VARIANTS,))
    parser.add_argument("--spec_file", default=None)
    parser.add_argument("--seed_list", default=None)
    parser.add_argument("--test_num", type=int, default=None)
    parser.add_argument("--frequency", type=int, default=CAMERA_HZ)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--instruction_override", default=None)
    parser.add_argument("--expert_check", default="true")
    parser.add_argument("--max_ticks", type=int, default=None)
    parser.add_argument("--config_path", default=None)
    parser.add_argument("--eval_video_log", default="false")
    parser.add_argument("--save_dir", default=None)
    parsed = vars(parser.parse_args())
    return parsed


if __name__ == "__main__":
    args = parse_args()
    if args.get("protocol") not in ("legacy_tcp",):
        raise ValueError(f"palletizing_v3 client supports legacy_tcp only, got {args.get('protocol')!r}")
    main_batch(args)