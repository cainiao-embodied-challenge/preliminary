#!/usr/bin/env python
"""Shard orchestrator for the pi05 palletizing_v3 closed-loop evaluation.

Each shard owns one (env process, policy worker) pair. The env side runs the
unmodified RoboTwin_py310 stack; the worker runs the unmodified lerobot-py312
stack. A crashed worker is restarted and the shard continues with the episodes
that have no report yet, in a fresh attempt directory (eval_pallet_v3.py refuses
to reuse an existing output dir, and that guarantee is kept).

Run with the RoboTwin_py310 interpreter.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.collect_pallet_v3 import dataset, VARIANTS
from policies.pallet_v3_wire import recv_frame, send_frame

def _conda_envs_root():
    override = os.environ.get('PALLET_V3_CONDA_ENVS')
    if override:
        return Path(override)
    exe = Path(sys.executable).resolve()
    if exe.parent.name == 'bin' and exe.parents[2].name == 'envs':
        return exe.parents[2]
    if os.environ.get('CONDA_EXE'):
        return Path(os.environ['CONDA_EXE']).resolve().parents[1] / 'envs'
    prefix = os.environ.get('CONDA_PREFIX')
    if prefix:
        p = Path(prefix)
        return p.parent if p.parent.name == 'envs' else p / 'envs'
    return Path.home() / 'miniconda3' / 'envs'


CONDA = _conda_envs_root()
ENV_PY = CONDA / 'RoboTwin_py310/bin/python'
WORKER_PY = CONDA / 'lerobot-py312/bin/python'
DEFAULT_CKPT = ROOT / 'lerobot_runs/pi05_pallet_v3/full/checkpoints/last/pretrained_model'
# Mean expert episode length in 60 Hz ticks, used only for shard balancing.
COST = {'T1': 16853, 'T2': 19899, 'T3': 15937, 'T4': 9901}


def assign_shards(episodes, shards):
    def cost(spec):
        if spec['group'] == 'failed':
            return int(spec.get('expected_tick') or 3000)
        return COST[spec['variant']]
    buckets = [[] for _ in range(shards)]
    loads = [0] * shards
    for spec in sorted(episodes, key=cost, reverse=True):
        index = loads.index(min(loads))
        buckets[index].append(spec)
        loads[index] += cost(spec)
    return buckets, loads


def wait_for_socket(path, timeout=900, proc=None):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if Path(path).exists():
            return
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f'worker exited (code={proc.returncode}) before binding {path}')
        time.sleep(1)
    raise TimeoutError(f'Worker socket never appeared: {path}')


def ping(path, timeout=60):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(timeout)
        connection.connect(str(path))
        send_frame(connection, {'op': 'ping'})
        response, _ = recv_frame(connection)
        if not response.get('ok'):
            raise RuntimeError(f'ping failed: {response}')
        return response['pid']


def start_worker(socket_path, checkpoint, device, n_exec, log_path, tmpdir, n_samples=1):
    env = dict(os.environ)
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
               TMPDIR=str(tmpdir), TORCHINDUCTOR_CACHE_DIR=str(tmpdir / 'inductor'))
    Path(tmpdir).mkdir(parents=True, exist_ok=True)
    log = log_path.open('a')
    return subprocess.Popen(
        [str(WORKER_PY), str(ROOT / 'policies/pallet_v3_pi05_worker.py'),
         '--socket', str(socket_path), '--checkpoint', str(checkpoint),
         '--device', device, '--n-exec', str(n_exec), '--n-samples', str(n_samples)],
        stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT)), log


def launch_worker(index, socket_path, args, log_path, tmpdir):
    """Start a worker and prove it is serving; clean up and raise if it never comes up.

    A worker can be OOM-killed while materialising weights, before it prints anything.
    That must cost one attempt, not the whole shard.
    """
    socket_path.unlink(missing_ok=True)
    worker, log = start_worker(socket_path, args.checkpoint, args.device, args.n_exec, log_path, tmpdir,
                               n_samples=args.n_samples)
    try:
        wait_for_socket(socket_path, proc=worker)
        pid = ping(socket_path)
    except Exception:
        stop_worker(worker, log, socket_path)
        raise
    print(f'[shard {index}] worker ready pid={pid} socket={socket_path}', flush=True)
    return worker, log


def stop_worker(worker, log, socket_path):
    if worker.poll() is None:
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                connection.settimeout(30)
                connection.connect(str(socket_path))
                send_frame(connection, {'op': 'shutdown'})
                recv_frame(connection)
        except OSError:
            pass
        try:
            worker.wait(timeout=60)
        except subprocess.TimeoutExpired:
            worker.terminate()
            try:
                worker.wait(timeout=30)
            except subprocess.TimeoutExpired:
                worker.kill()
    log.close()
    Path(socket_path).unlink(missing_ok=True)


BUDGET = 'Evaluation control-tick budget exhausted'


def settled(path):
    """A report only counts as done if it is a real rollout outcome.

    eval_pallet_v3.py catches per-episode exceptions and still exits 0, so a worker
    that dies mid-shard leaves every later episode marked harness_error. Those must
    be retried, not merged. A reproduction-gate failure is a manifest defect that
    retrying cannot fix, so it is left alone.
    """
    entry = json.loads(path.read_text(encoding='utf-8'))
    error = entry.get('error')
    return (error is None or error.startswith(BUDGET)
            or 'Scene reproduction gate failed' in error)


def completed(shard_dir, spec):
    name = f'seed_{spec["seed"]:010d}'
    return any(settled(path)
               for attempt in sorted(shard_dir.glob('attempt_*'))
               for path in [attempt / spec['variant'] / name / 'report.json']
               if path.exists())


def run_shard(index, specs, args, run_dir, output_root):
    shard_dir = output_root / f'shard_{index:02d}'
    shard_dir.mkdir(parents=True, exist_ok=True)
    tmpdir = run_dir / f'shard_{index:02d}'
    tmpdir.mkdir(parents=True, exist_ok=True)
    socket_path = tmpdir / 'worker.sock'
    worker_log_path = tmpdir / 'worker.log'
    attempts = []
    worker = log = None
    try:
        for attempt in range(args.max_attempts):
            remaining = [s for s in specs if not completed(shard_dir, s)]
            if not remaining:
                break
            if worker is None or worker.poll() is not None:
                if worker is not None:
                    print(f'[shard {index}] worker died (exit={worker.returncode}); restarting', flush=True)
                    stop_worker(worker, log, socket_path)
                    worker = log = None
                try:
                    worker, log = launch_worker(index, socket_path, args, worker_log_path, tmpdir)
                except (TimeoutError, OSError, RuntimeError) as exc:
                    print(f'[shard {index}] worker startup failed ({type(exc).__name__}: {exc}); retrying', flush=True)
                    continue
            attempt_dir = shard_dir / f'attempt_{attempt:02d}'
            spec_path = tmpdir / f'specs_attempt_{attempt:02d}.json'
            spec_path.write_text(json.dumps({'episodes': remaining}, ensure_ascii=False), encoding='utf-8')
            env = dict(os.environ)
            env.update(PALLET_V3_PI05_SOCKET=str(socket_path), PALLET_V3_EVAL_N_EXEC=str(args.n_exec),
                       PALLET_V3_EVAL_STRIDE='6', PALLET_V3_STAGE_DIR=str(tmpdir / 'stage'),
                       TMPDIR=str(tmpdir))
            command = [str(ENV_PY), str(ROOT / 'eval_pallet_v3.py'),
                       '--policy', str(ROOT / 'policies/pallet_v3_pi05_bridge.py') + ':bridge_factory',
                       '--specs', str(spec_path), '--task', 'all', '--device', args.device,
                       '--output', str(attempt_dir)]
            if args.max_ticks:
                command += ['--max-ticks', str(args.max_ticks)]
            if args.config_path:
                command += ['--config-path', args.config_path]
            env_log_path = tmpdir / f'env_attempt_{attempt:02d}.log'
            print(f'[shard {index}] attempt {attempt}: {len(remaining)} episodes -> {attempt_dir}', flush=True)
            with env_log_path.open('w') as env_log:
                finished = subprocess.run(command, stdout=env_log, stderr=subprocess.STDOUT,
                                          env=env, cwd=str(ROOT))
            attempts.append({'attempt': attempt, 'episodes': len(remaining),
                             'exit': finished.returncode, 'log': str(env_log_path)})
            print(f'[shard {index}] attempt {attempt} exit={finished.returncode}', flush=True)
            if finished.returncode == 0 and all(completed(shard_dir, s) for s in specs):
                break
        else:
            print(f'[shard {index}] attempt cap {args.max_attempts} reached', flush=True)
    finally:
        if worker is not None:
            stop_worker(worker, log, socket_path)
    done = sum(completed(shard_dir, s) for s in specs)
    return {'shard': index, 'episodes': len(specs), 'completed': done, 'attempts': attempts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True, help='Run root under result/palletizing_v3/')
    parser.add_argument('--shards', type=int, default=4)
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--checkpoint', default=str(DEFAULT_CKPT))
    parser.add_argument('--n-exec', type=int, default=10)
    parser.add_argument('--n-samples', type=int, default=1,
                        help='average K flow draws per observation; 1 is the authoritative arm')
    parser.add_argument('--max-ticks', type=int)
    parser.add_argument('--max-attempts', type=int, default=4)
    parser.add_argument('--groups', nargs='+', default=['seen', 'unseen', 'failed'])
    parser.add_argument('--variants', nargs='+', default=list(VARIANTS))
    parser.add_argument('--config-path')
    parser.add_argument('--run-dir', help='Scratch dir for sockets/logs (default /dev/shm/pallet_v3_eval_<tag>)')
    parser.add_argument('--only-shard', type=int,
                        help='Re-run a single shard index into an existing run root (assignment is deterministic)')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    episodes = [e for e in manifest['episodes']
                if e['group'] in args.groups and e['variant'] in args.variants]
    if not episodes:
        raise ValueError('no episodes selected')
    if not 1 <= args.shards <= len(episodes):
        raise ValueError('shards must be in 1..len(episodes)')
    buckets, loads = assign_shards(episodes, args.shards)
    if args.only_shard is not None and not 0 <= args.only_shard < args.shards:
        raise ValueError('--only-shard must be in 0..shards-1')
    selected = range(args.shards) if args.only_shard is None else [args.only_shard]
    output_root = dataset.safe_output(args.output, 'result')
    if output_root.exists() and args.only_shard is None:
        raise FileExistsError(f'Run root exists: {output_root}')
    tag = output_root.name
    run_dir = Path(args.run_dir) if args.run_dir else Path('/dev/shm') / f'pallet_v3_eval_{tag}'
    if run_dir.exists():
        raise FileExistsError(f'Run dir exists: {run_dir}')
    print(f'[orchestrator] {len(episodes)} episodes, {args.shards} shards, device={args.device}'
          + (f', only-shard={args.only_shard}' if args.only_shard is not None else ''), flush=True)
    for index in selected:
        bucket, load = buckets[index], loads[index]
        mix = {}
        for spec in bucket:
            key = f'{spec["variant"]}/{spec["group"]}'
            mix[key] = mix.get(key, 0) + 1
        print(f'[orchestrator] shard {index}: {len(bucket)} episodes, est_ticks={load}, {mix}', flush=True)
    if args.dry_run:
        return 0
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True)
    if args.only_shard is None:
        dataset.atomic_json(output_root / 'manifest.json', manifest)
        dataset.atomic_json(output_root / 'orchestration_plan.json',
                            {'episodes': len(episodes), 'shards': args.shards, 'device': args.device,
                             'checkpoint': str(Path(args.checkpoint).resolve()), 'n_exec': args.n_exec,
                             'n_samples': args.n_samples,
                             'max_ticks': args.max_ticks, 'run_dir': str(run_dir),
                             'assignment': [{ 'shard': i, 'estimated_ticks': load,
                                              'episodes': [{'variant': s['variant'], 'seed': s['seed'],
                                                            'group': s['group']} for s in bucket]}
                                            for i, (bucket, load) in enumerate(zip(buckets, loads))]})
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(selected)) as pool:
        futures = [pool.submit(run_shard, i, buckets[i], args, run_dir, output_root) for i in selected]
        reports = [f.result() for f in futures]
    scoped = len(episodes) if args.only_shard is None else len(buckets[args.only_shard])
    summary = {'output': str(output_root), 'run_dir': str(run_dir),
               'n_exec': args.n_exec, 'n_samples': args.n_samples,
               'wall_seconds': time.perf_counter() - started,
               'episodes': scoped, 'completed': sum(r['completed'] for r in reports),
               'shards': reports, 'only_shard': args.only_shard,
               'finished_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    name = 'orchestration.json' if args.only_shard is None else f'orchestration_shard_{args.only_shard:02d}.json'
    dataset.atomic_json(output_root / name, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != 'shards'}, indent=2), flush=True)
    for report in reports:
        print(f'[orchestrator] shard {report["shard"]}: {report["completed"]}/{report["episodes"]} '
              f'attempts={[(a["attempt"], a["exit"]) for a in report["attempts"]]}', flush=True)
    return 0 if summary['completed'] == scoped else 2


if __name__ == '__main__':
    raise SystemExit(main())