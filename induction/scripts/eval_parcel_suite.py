#!/usr/bin/env python3
"""Evaluate a policy on the four parcel scenes with fixed or random seeds.

Modes
-----
fixed  : use the successful data-collection seeds recorded in seeds/<task>_seed.txt.
random : sample fresh seeds so parcel sizes/positions change every run; every
         random layout is first validated by the scripted expert (play_once +
         check_success), and invalid seeds are skipped and replaced until the
         requested number of valid episodes is completed.

The script delegates to the existing XPolicyLab pipeline
(scripts/eval_policy_xpolicylab.py via XPolicyLab/policy/<policy_name>/eval.sh)
and only uses the Python standard library. Paths are resolved relative to the
induction root, so the repository can be cloned anywhere.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import secrets
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

SCENES = [
    ("place_parcels_nolabel3", "place_parcels_nolabel3_cam"),
    ("place_parcel_single", "place_parcel_single_cam"),
    ("place_parcels_nolabel", "place_parcels_nolabel_cam"),
    ("place_parcels_same", "place_parcels_same_cam"),
]
TASK_TO_CONFIG = dict(SCENES)
ALL_TASKS = [task for task, _ in SCENES]
ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
RATE_RE = re.compile(r"Final\s+(?:batch\s+)?success\s+rate:\s*(\d+)\s*/\s*(\d+)")
EPISODE_RE = re.compile(
    r"\|\s*episode=(\d+)\s*\|\s*worker=(\d+)\s*\|\s*seed=(\d+)\s*\|\s*"
    r"success=(True|False)"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the parcel scene seed suite (fixed collection seeds or "
                    "expert-validated random seeds).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # fixed collection seeds, full 50 per scene\n"
            "  python scripts/eval_parcel_suite.py --mode fixed \\\n"
            "      --policy-name my_policy --ckpt-name my_ckpt \\\n"
            "      --policy-conda-env my_policy_env \\\n"
            "      --eval-env-conda-env robotwin\n\n"
            "  # random layouts (expert-checked), 20 valid episodes per scene\n"
            "  python scripts/eval_parcel_suite.py --mode random --episodes 20 \\\n"
            "      --policy-name my_policy --ckpt-name my_ckpt \\\n"
            "      --policy-conda-env my_policy_env \\\n"
            "      --eval-env-conda-env robotwin\n"
        ),
    )
    parser.add_argument(
        "--induction-root",
        type=Path,
        default=None,
        help="induction repo root (default: parent of scripts/ or $INDUCTION_ROOT)",
    )
    parser.add_argument("--mode", choices=("fixed", "random"), default="fixed")
    parser.add_argument("--policy-name", required=True)
    parser.add_argument(
        "--ckpt-name",
        default=None,
        help="Checkpoint name/path passed to the policy adapter (required unless remote)",
    )
    parser.add_argument(
        "--policy-conda-env",
        default=os.environ.get("POLICY_CONDA_ENV"),
        help="Policy conda/uv env argument passed to the policy adapter "
             "(required for local plugin mode)",
    )
    parser.add_argument(
        "--eval-env-conda-env",
        default=os.environ.get("EVAL_ENV_CONDA_ENV"),
        help="Simulation/eval conda env name (required)",
    )
    parser.add_argument("--bench-name", default="RoboTwin")
    parser.add_argument("--env-cfg-type", default="aloha_agilex")
    parser.add_argument("--action-type", default="joint")
    parser.add_argument("--frequency", type=int, default=30)
    parser.add_argument(
        "--tasks",
        default="all",
        help="Comma-separated task names, or 'all' (default: all four scenes)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=50,
        help="Episodes per scene: fixed=seed cap, random=number of valid episodes to complete",
    )
    parser.add_argument(
        "--policy-gpu",
        default=os.environ.get("POLICY_GPU", "0"),
        help="GPU id for local policy server (default: $POLICY_GPU or 0)",
    )
    parser.add_argument(
        "--env-gpu",
        default=os.environ.get("ENV_GPU", "0"),
        help="GPU id for simulator client (default: $ENV_GPU or 0)",
    )
    parser.add_argument(
        "--server-seed",
        type=int,
        default=0,
        help="Seed passed to the policy server/init (layout seeds come from mode)",
    )
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--instruction-type", choices=("seen", "unseen"), default=None)
    parser.add_argument(
        "--instruction-override",
        action="append",
        default=[],
        metavar="[TASK=]TEXT",
        help="Instruction override; repeatable. Use TASK=TEXT to target one scene "
             "or TEXT to apply to all scenes.",
    )
    parser.add_argument(
        "--instruction-overrides-file",
        type=Path,
        default=None,
        help="JSON mapping {task_name: instruction_text}",
    )
    parser.add_argument(
        "--seeds-dir",
        type=Path,
        default=None,
        help="Directory containing <task>_seed.txt (default: <root>/seeds, "
             "with fallback to data_cam/*/<task>/aloha_agilex/seed.txt)",
    )
    parser.add_argument(
        "--random-run-seed",
        type=int,
        default=None,
        help="Seed for random-mode candidate generation (default: random, printed and saved)",
    )
    parser.add_argument(
        "--seed-pool-size",
        type=int,
        default=None,
        help="Random mode candidate pool size (default: max(episodes*20, 200))",
    )
    parser.add_argument(
        "--expert-check",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force scripted expert validation. Default auto: random mode always true; "
             "fixed mode false when an instruction override is given, otherwise true "
             "(needed to generate episode instructions).",
    )
    parser.add_argument("--remote-host", default=None, help="Remote policy server host")
    parser.add_argument("--remote-port", type=int, default=None, help="Remote policy server port")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for logs/summary/seed lists (default under eval_result/parcel_suite/)",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def resolve_root(args: argparse.Namespace) -> Path:
    if args.induction_root:
        root = args.induction_root.expanduser().resolve()
    elif os.environ.get("INDUCTION_ROOT"):
        root = Path(os.environ["INDUCTION_ROOT"]).expanduser().resolve()
    else:
        root = Path(__file__).resolve().parents[1]
    required = [
        root / "scripts" / "eval_policy.sh",
        root / "XPolicyLab",
        root / "env_cfg" / "task_config",
    ]
    for path in required:
        if not path.exists():
            raise SystemExit(f"[ERROR] induction root is missing: {path}")
    return root


def parse_tasks(raw: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(ALL_TASKS)
    tasks = [token.strip() for token in raw.replace(",", " ").split() if token.strip()]
    if not tasks:
        raise SystemExit("[ERROR] --tasks is empty")
    unknown = [task for task in tasks if task not in TASK_TO_CONFIG]
    if unknown:
        raise SystemExit(
            f"[ERROR] unknown task(s): {', '.join(unknown)}; "
            f"available: {', '.join(ALL_TASKS)}"
        )
    # keep deterministic scene order without duplicates
    seen = set()
    ordered = []
    for task in ALL_TASKS:
        if task in tasks and task not in seen:
            ordered.append(task)
            seen.add(task)
    return ordered


def load_instruction_overrides(args: argparse.Namespace, tasks: list[str]) -> dict[str, str | None]:
    mapping: dict[str, str] = {}
    if args.instruction_overrides_file:
        path = args.instruction_overrides_file.expanduser()
        if not path.is_file():
            raise SystemExit(f"[ERROR] instruction overrides file not found: {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"[ERROR] invalid JSON in {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise SystemExit("[ERROR] --instruction-overrides-file must be a JSON object")
        for key, value in data.items():
            if key not in TASK_TO_CONFIG:
                raise SystemExit(f"[ERROR] unknown task in overrides file: {key}")
            if not isinstance(value, str) or not value.strip():
                raise SystemExit(f"[ERROR] invalid instruction for {key} in {path}")
            mapping[key] = value.strip()

    global_override: str | None = None
    for raw in args.instruction_override:
        prefix, sep, rest = raw.partition("=")
        if sep and prefix in TASK_TO_CONFIG:
            if not rest.strip():
                raise SystemExit(f"[ERROR] empty instruction override for {prefix}")
            mapping[prefix] = rest.strip()
        else:
            if not raw.strip():
                raise SystemExit("[ERROR] empty --instruction-override")
            global_override = raw.strip()

    result: dict[str, str | None] = {}
    for task in tasks:
        if task in mapping:
            result[task] = mapping[task]
        elif global_override is not None:
            result[task] = global_override
        else:
            result[task] = None
    return result


def resolve_seed_path(args: argparse.Namespace, root: Path, task: str) -> Path:
    if args.seeds_dir:
        seed_dir = args.seeds_dir.expanduser()
        candidates = [
            seed_dir / f"{task}_seed.txt",
            seed_dir / f"{task}.txt",
            seed_dir / task,
        ]
        for path in candidates:
            if path.is_file():
                return path
        raise SystemExit(
            f"[ERROR] seed file for {task} not found under {seed_dir} "
            f"(expected {task}_seed.txt)"
        )
    default_dir = root / "seeds"
    default_path = default_dir / f"{task}_seed.txt"
    if default_path.is_file():
        return default_path
    fallback = sorted(root.glob(f"data_cam/*/{task}/aloha_agilex/seed.txt"))
    if len(fallback) == 1:
        return fallback[0]
    if len(fallback) > 1:
        raise SystemExit(
            f"[ERROR] multiple seed files found for {task}: "
            + ", ".join(str(path) for path in fallback)
            + "; pass --seeds-dir"
        )
    raise SystemExit(f"[ERROR] seed file not found: {default_path}")


def parse_seed_file(path: Path) -> list[int]:
    tokens = path.read_text(encoding="utf-8").replace(",", " ").split()
    seeds: list[int] = []
    for token in tokens:
        try:
            seeds.append(int(token))
        except ValueError as exc:
            raise SystemExit(f"[ERROR] non-integer seed {token!r} in {path}") from exc
    if not seeds:
        raise SystemExit(f"[ERROR] empty seed file: {path}")
    return seeds


def validate_environment(args: argparse.Namespace, root: Path) -> None:
    if args.episodes <= 0:
        raise SystemExit("[ERROR] --episodes must be greater than zero")
    if args.frequency <= 0:
        raise SystemExit("[ERROR] --frequency must be greater than zero")
    if args.num_workers <= 0:
        raise SystemExit("[ERROR] --num-workers must be greater than zero")
    if not args.eval_env_conda_env:
        raise SystemExit("[ERROR] --eval-env-conda-env is required")
    if args.remote_host or args.remote_port:
        if not (args.remote_host and args.remote_port):
            raise SystemExit("[ERROR] both --remote-host and --remote-port are required")
    else:
        if not args.ckpt_name:
            raise SystemExit("[ERROR] --ckpt-name is required for local plugin evaluation")
        if not args.policy_conda_env:
            raise SystemExit("[ERROR] --policy-conda-env is required for local plugin evaluation")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.policy_name):
        raise SystemExit(f"[ERROR] unsupported policy name: {args.policy_name!r}")
    for command in ("bash", "conda", "ffmpeg"):
        if shutil.which(command) is None:
            raise SystemExit(
                f"[ERROR] command not found in PATH: {command}. "
                "Activate/setup the machine environment first (see README + INSTALL notes)."
            )
    if args.seed_pool_size is not None and args.seed_pool_size < args.episodes:
        raise SystemExit("[ERROR] --seed-pool-size must be >= --episodes")


def policy_entry_script(args: argparse.Namespace, root: Path) -> tuple[str, Path]:
    policy_dir = root / "XPolicyLab" / "policy" / args.policy_name
    if args.remote_host:
        script = policy_dir / "setup_eval_env_client.sh"
        kind = "remote"
    else:
        script = policy_dir / "eval.sh"
        kind = "local"
    if not script.is_file():
        raise SystemExit(
            f"[ERROR] policy entry script not found: {script}\n"
            "Place the policy adapter under XPolicyLab/policy/<policy_name>/ "
            "following XPolicyLab/policy/demo_policy/."
        )
    return kind, script


def write_arg_file(path: Path, lines: list[str]) -> None:
    # scripts/eval_policy.sh reads this file with `mapfile -t`, one CLI argument per line.
    cleaned = []
    for line in lines:
        cleaned.append(str(line).replace("\n", " ").replace("\r", " "))
    path.write_text("\n".join(cleaned) + "\n", encoding="utf-8")


def build_output_dir(args: argparse.Namespace, root: Path) -> Path:
    if args.output_dir:
        return args.output_dir.expanduser().resolve()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return (root / "eval_result" / "parcel_suite" / f"{args.mode}_{stamp}").resolve()


def parse_scene_log(log_path: Path) -> dict:
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    clean = ANSI_RE.sub("", text)
    rates = RATE_RE.findall(clean)
    episodes_map: dict[int, dict] = {}
    for match in EPISODE_RE.finditer(clean):
        episode_id = int(match.group(1))
        episodes_map[episode_id] = {
            "episode_id": episode_id,
            "worker_id": int(match.group(2)),
            "seed": int(match.group(3)),
            "success": match.group(4) == "True",
        }
    episodes = [episodes_map[key] for key in sorted(episodes_map)]
    rate = None
    if rates:
        success_num, done_num = int(rates[-1][0]), int(rates[-1][1])
        rate = {
            "success": success_num,
            "completed": done_num,
            "pass_rate": (round(success_num / done_num * 100, 1) if done_num else 0.0),
        }
    return {"rate": rate, "episodes": episodes, "clean_text": clean}


def run_scene(
    *,
    args: argparse.Namespace,
    root: Path,
    output_dir: Path,
    policy_kind: str,
    policy_script: Path,
    task: str,
    task_config: str,
    prompt: str | None,
    seed_pool: list[int],
    seed_source_desc: str,
    target_episodes: int,
    expert_check: bool,
) -> dict:
    scene_dir = output_dir / "scenes" / task
    scene_dir.mkdir(parents=True, exist_ok=True)
    seed_file = scene_dir / "candidate_seeds.txt"
    seed_file.write_text(" ".join(str(seed) for seed in seed_pool) + "\n", encoding="utf-8")
    args_file = scene_dir / "eval.args"

    arg_lines = [
        "--task_config", task_config,
        "--seed_list", str(seed_file),
        "--test_num", str(target_episodes),
        "--eval_batch", "true",
        "--expert_check", "true" if expert_check else "false",
        "--frequency", str(args.frequency),
        "--num_workers", str(args.num_workers),
    ]
    if args.instruction_type:
        arg_lines += ["--instruction_type", args.instruction_type]
    if prompt:
        arg_lines += ["--instruction_override", prompt]
    write_arg_file(args_file, arg_lines)

    ckpt_label = args.ckpt_name or "remote"
    if policy_kind == "remote":
        command = [
            "bash", str(policy_script),
            args.bench_name, task, ckpt_label, args.env_cfg_type, args.action_type,
            str(args.server_seed), str(args.env_gpu), str(args.eval_env_conda_env),
            f"ckpt_name={ckpt_label},action_type={args.action_type}",
            str(args.remote_port), str(args.remote_host),
        ]
    else:
        command = [
            "bash", str(policy_script),
            args.bench_name, task, ckpt_label, args.env_cfg_type, args.action_type,
            str(args.server_seed), str(args.policy_gpu), str(args.env_gpu),
            str(args.policy_conda_env), str(args.eval_env_conda_env),
        ]

    log_path = scene_dir / "eval.log"
    result = {
        "task": task,
        "task_config": task_config,
        "status": "pending",
        "success": 0,
        "completed": 0,
        "target": target_episodes,
        "pass_rate": 0.0,
        "expert_check": expert_check,
        "instruction_override": prompt,
        "seed_source": seed_source_desc,
        "seed_pool_size": len(seed_pool),
        "seeds_evaluated": [],
        "episodes": [],
        "command": command,
        "args_file": str(args_file),
        "candidate_seeds_file": str(seed_file),
        "log": str(log_path),
    }

    print(
        f"[{datetime.now().strftime('%T')}] START {task} "
        f"(mode={args.mode}, target={target_episodes}, candidates={len(seed_pool)}, "
        f"expert_check={expert_check})"
    )
    if args.dry_run:
        print("  command:", " ".join(command))
        print(f"  args_file: {args_file}")
        result["status"] = "dry_run"
        return result

    env = os.environ.copy()
    env["ROBOTWIN_EVAL_ARGS_FILE"] = str(args_file)
    env["PYTHONUNBUFFERED"] = "1"

    with log_path.open("w", encoding="utf-8") as log_handle:
        proc = subprocess.Popen(
            command,
            cwd=str(root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            log_handle.write(line)
            log_handle.flush()
            sys.stdout.write(f"[{task}] {line}")
            sys.stdout.flush()
        returncode = proc.wait()

    parsed = parse_scene_log(log_path)
    result["episodes"] = parsed["episodes"]
    result["seeds_evaluated"] = [episode["seed"] for episode in parsed["episodes"]]
    if parsed["rate"]:
        result["success"] = parsed["rate"]["success"]
        result["completed"] = parsed["rate"]["completed"]
        result["pass_rate"] = parsed["rate"]["pass_rate"]
    if returncode != 0:
        tail = "\n".join(parsed["clean_text"].splitlines()[-20:])
        result["status"] = "error"
        result["error"] = f"exit code {returncode}"
        result["log_tail"] = tail
        print(f"[{datetime.now().strftime('%T')}] ERROR {task} rc={returncode} (see {log_path})")
    elif not parsed["rate"]:
        tail = "\n".join(parsed["clean_text"].splitlines()[-20:])
        result["status"] = "error"
        result["error"] = "no success rate found in log"
        result["log_tail"] = tail
        print(f"[{datetime.now().strftime('%T')}] ERROR {task} (no success rate; see {log_path})")
    elif result["completed"] < target_episodes:
        result["status"] = "incomplete"
        result["error"] = (
            f"completed {result['completed']}/{target_episodes} episodes; "
            "increase --seed-pool-size if seeds ran out"
        )
        print(
            f"[{datetime.now().strftime('%T')}] INCOMPLETE {task} "
            f"{result['success']}/{result['completed']} (target {target_episodes})"
        )
    else:
        result["status"] = "ok"
        print(
            f"[{datetime.now().strftime('%T')}] DONE {task} "
            f"{result['success']}/{result['completed']} = {result['pass_rate']}%"
        )
    return result


def main() -> int:
    args = parse_args()
    root = resolve_root(args)
    validate_environment(args, root)
    tasks = parse_tasks(args.tasks)
    if args.mode == "random" and args.expert_check is False:
        raise SystemExit(
            "[ERROR] random mode requires expert validation so every layout is solvable; "
            "remove --no-expert-check"
        )
    prompts = load_instruction_overrides(args, tasks)
    if args.mode == "fixed":
        for task, prompt in prompts.items():
            if args.expert_check is False and not prompt:
                raise SystemExit(
                    f"[ERROR] fixed mode with --no-expert-check needs an instruction override "
                    f"for {task} (episode instructions otherwise cannot be generated)"
                )
    policy_kind, policy_script = policy_entry_script(args, root)
    for task in tasks:
        task_config = TASK_TO_CONFIG[task]
        config_path = root / "env_cfg" / "task_config" / f"{task_config}.yml"
        if not config_path.is_file():
            raise SystemExit(f"[ERROR] missing task config: {config_path}")

    output_dir = build_output_dir(args, root)
    output_dir.mkdir(parents=True, exist_ok=True)

    random_run_seed = args.random_run_seed
    if args.mode == "random":
        if random_run_seed is None:
            random_run_seed = secrets.randbelow(2**31)
        pool_size = args.seed_pool_size or max(args.episodes * 20, 200)
        rng = random.Random(random_run_seed)
        random_pool = rng.sample(range(1, 2**31 - 1), pool_size)
        print(f"random mode: run_seed={random_run_seed}, candidate_pool={pool_size}")
    else:
        pool_size = None
        random_pool = []

    results = []
    for task in tasks:
        task_config = TASK_TO_CONFIG[task]
        prompt = prompts[task]
        if args.mode == "random":
            expert_check = True if args.expert_check is None else bool(args.expert_check)
            if not expert_check:
                raise SystemExit("[ERROR] random mode requires expert validation")
            seed_pool = random_pool
            seed_desc = (
                f"random seed pool (run_seed={random_run_seed}, pool_size={pool_size}); "
                "each layout validated by scripted expert before policy rollout"
            )
            target = args.episodes
        else:
            seed_path = resolve_seed_path(args, root, task)
            seeds = parse_seed_file(seed_path)
            target = min(args.episodes, len(seeds))
            if target < args.episodes:
                print(
                    f"[WARN] {task}: only {len(seeds)} seeds available, "
                    f"running {target} instead of {args.episodes}"
                )
            seed_pool = seeds[:target]
            seed_desc = f"{seed_path} (first {target} of {len(seeds)} seeds)"
            if args.expert_check is None:
                expert_check = prompt is None
            else:
                expert_check = bool(args.expert_check)
            if not expert_check and not prompt:
                raise SystemExit(
                    f"[ERROR] fixed mode with --no-expert-check needs an instruction override "
                    f"for {task}"
                )

        results.append(
            run_scene(
                args=args,
                root=root,
                output_dir=output_dir,
                policy_kind=policy_kind,
                policy_script=policy_script,
                task=task,
                task_config=task_config,
                prompt=prompt,
                seed_pool=seed_pool,
                seed_source_desc=seed_desc,
                target_episodes=target,
                expert_check=expert_check,
            )
        )

    total_success = sum(item["success"] for item in results if item["status"] != "error")
    total_done = sum(item["completed"] for item in results if item["status"] != "error")
    total_rate = round(total_success / total_done * 100, 1) if total_done else 0.0
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "mode": args.mode,
        "policy_name": args.policy_name,
        "ckpt_name": args.ckpt_name,
        "action_type": args.action_type,
        "frequency": args.frequency,
        "env_cfg_type": args.env_cfg_type,
        "episodes_per_scene": args.episodes,
        "random_run_seed": random_run_seed,
        "random_seed_pool_size": pool_size,
        "policy_mode": policy_kind,
        "scenes": results,
        "total": {
            "success": total_success,
            "completed": total_done,
            "pass_rate": total_rate,
        },
    }
    summary_json = output_dir / "summary.json"
    summary_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    rows = []
    for item in results:
        if item["status"] == "dry_run":
            status = "DRY-RUN"
        elif item["status"] == "ok":
            status = f"{item['pass_rate']:.1f}%"
        else:
            status = item["status"].upper()
        rows.append(
            f"{item['task']:<26} {item['success']:>3}/{item['completed']:<3} "
            f"target={item['target']:<3} {status}"
        )
    summary_txt = "\n".join(
        [
            f"mode: {args.mode}",
            f"policy: {args.policy_name}  ckpt: {args.ckpt_name}",
            f"date: {summary['created_at']}",
            "",
            *rows,
            "",
            f"TOTAL {total_success}/{total_done} = {total_rate:.1f}%",
            f"summary: {summary_json}",
            f"logs: {output_dir / 'scenes'}",
        ]
    )
    (output_dir / "summary.txt").write_text(summary_txt + "\n", encoding="utf-8")
    print()
    print(summary_txt)

    if args.dry_run:
        return 0
    has_failure = any(item["status"] != "ok" for item in results)
    return 1 if has_failure else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[INTERRUPTED]", file=sys.stderr)
        sys.exit(130)
