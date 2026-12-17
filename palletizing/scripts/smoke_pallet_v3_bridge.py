#!/usr/bin/env python
"""Bridge smoke test. Launch with the RoboTwin_py310 interpreter.

Starts a lerobot-py312 policy worker, builds one real scene, and checks the five
smoke gates from the plan: cold load, bit-exact jitter reproduction, one legal
infer round trip, RGB byte integrity, and GPU placement.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.collect_pallet_v3 import dataset, make_task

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
WORKER_PY = CONDA / 'lerobot-py312/bin/python'
DEFAULT_CKPT = ROOT / 'lerobot_runs/pi05_pallet_v3/full/checkpoints/last/pretrained_model'
FINGERPRINT = 'd1984d27706b0155e791505c5de2227e27864d0fefcd34a5c452d710a3529c38'


def pick_seen(variant):
    path = ROOT / 'lerobot_data/palletizing_v3' / variant / 'conversion.json'
    document = json.loads(path.read_text(encoding='utf-8'))
    for episode in document['episodes']:
        report = episode.get('report') or {}
        attributes = episode.get('attributes') or {}
        if attributes.get('source_sha256') != FINGERPRINT:
            continue
        if not all(k in report for k in ('stress', 'suction_scale', 'jitter')):
            continue
        if report['stress'] != 1.0 or report['suction_scale'] != 1.0:
            continue
        spec = {'group': 'seen', 'variant': variant, 'seed': int(episode['seed']),
                'count': int(report['count']), 'stress': 1.0, 'suction_scale': 1.0,
                'expected_jitter': report['jitter'], 'expected_counts': report['counts'],
                'expected_source_sha256': FINGERPRINT}
        if variant in ('T1', 'T3'):
            spec['sku'] = next(k for k, v in report['counts'].items() if v)
        else:
            spec['mix'] = report['counts']
        return spec
    raise ValueError(f'No eligible seen episode for {variant}')


def wait_for_socket(path, timeout=600):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if Path(path).exists():
            return
        time.sleep(1)
    raise TimeoutError(f'Worker socket never appeared: {path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', default='T1')
    parser.add_argument('--variants', nargs='+', help='Calibrate several variants against one worker')
    parser.add_argument('--report', help='Write the per-variant timing summary as JSON')
    parser.add_argument('--ticks', type=int, default=180)
    parser.add_argument('--checkpoint', default=str(DEFAULT_CKPT))
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--n-exec', type=int, default=10)
    parser.add_argument('--socket', default='/dev/shm/pallet_v3_eval_smoke/worker.sock')
    args = parser.parse_args()
    args.variants = args.variants or [args.variant]

    socket_path = Path(args.socket)
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    if socket_path.exists():
        raise FileExistsError(f'Remove the stale socket first: {socket_path}')

    env = dict(os.environ)
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
               TMPDIR='/dev/shm/pallet_v3_eval_smoke')
    Path(env['TMPDIR']).mkdir(parents=True, exist_ok=True)
    log_path = socket_path.parent / 'worker.log'
    print(f'[smoke] worker log: {log_path}', flush=True)
    with log_path.open('w') as log:
        worker = subprocess.Popen(
            [str(WORKER_PY), str(ROOT / 'policies/pallet_v3_pi05_worker.py'),
             '--socket', str(socket_path), '--checkpoint', args.checkpoint,
             '--device', args.device, '--n-exec', str(args.n_exec)],
            stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT))
        try:
            wait_for_socket(socket_path)
            summaries = run_checks(args, socket_path)
            if args.report:
                Path(args.report).write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding='utf-8')
                print(f'[smoke] timing report: {args.report}', flush=True)
        finally:
            if worker.poll() is None:
                worker.terminate()
                try:
                    worker.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    worker.kill()
            print(f'[smoke] worker exit={worker.returncode}', flush=True)
            socket_path.unlink(missing_ok=True)


def run_checks(args, socket_path):
    os.environ['PALLET_V3_PI05_SOCKET'] = str(socket_path)
    os.environ['PALLET_V3_EVAL_N_EXEC'] = str(args.n_exec)
    import importlib.util
    spec = importlib.util.spec_from_file_location('smoke_bridge', ROOT / 'policies/pallet_v3_pi05_bridge.py')
    bridge = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bridge
    spec.loader.exec_module(bridge)
    policy = bridge.bridge_factory()

    info = policy._request({'op': 'info'})[0]['info']
    print(f"[smoke] gate1 cold load: {info['parameters']/1e9:.3f} B params dtype={info['dtype']} "
          f"chunk_size={info['chunk_size']} device={info['physical_device']} "
          f"(visible={info['device']})", flush=True)
    assert info['chunk_size'] == 50 and info['n_obs_steps'] == 1, info
    assert info['physical_device'] == args.device, info

    summaries = {}
    for variant in args.variants:
        summaries[variant] = run_scene(policy, args, variant)
    print(f'[smoke] per-tick cost by variant: '
          f'{json.dumps({v: round(s["per_tick_ms"], 2) for v, s in summaries.items()})}', flush=True)
    print('[smoke] ALL GATES PASSED', flush=True)
    return summaries


def run_scene(policy, args, variant):
    scene = pick_seen(variant)
    extra = {}
    if variant in ('T2', 'T4'):
        extra['mix'] = scene['mix']
    task = make_task(variant=variant, seed=scene['seed'], render=True,
                     count=scene['count'], sku=scene.get('sku'),
                     stress=scene['stress'], suction_scale=scene['suction_scale'], **extra)
    try:
        report = task.report()
        assert dataset.json_text(report['jitter']) == dataset.json_text(scene['expected_jitter']), 'jitter mismatch'
        assert report['counts'] == scene['expected_counts'], 'counts mismatch'
        source = dataset.source_fingerprint(task.config)
        assert source['sha256'] == scene['expected_source_sha256'], 'source fingerprint mismatch'
        print(f"[smoke] gate2 scene reproduced bit-exactly: {variant} seed={scene['seed']} "
              f"count={scene['count']} jitter/counts/fingerprint all equal", flush=True)

        configured = policy.configure({**scene, 'qlimits': task.robot.qlimits.tolist()})
        policy.reset()
        print(f"[smoke] {variant} configured: {configured}", flush=True)

        images = None
        timings = []
        tick_seconds = []
        obs_seconds = []
        for _ in range(args.ticks):
            if task.done:
                break
            obs_started = time.perf_counter()
            current = task.get_obs(include_images=task.ticks % dataset.STRIDE == 0)
            obs_seconds.append(time.perf_counter() - obs_started)
            if 'cameras' in current:
                images = current['cameras']
            current['cameras'] = images
            started = time.perf_counter()
            action = np.asarray(policy(dataset.policy_observation(current)), dtype=np.float32)
            timings.append((task.ticks, time.perf_counter() - started))
            assert action.shape == (7,) and np.isfinite(action).all() and action[6] in (0., 1.), action
            assert not np.any(action[:6] < task.robot.qlimits[:, 0]), action
            assert not np.any(action[:6] > task.robot.qlimits[:, 1]), action
            tick = task.ticks
            step_started = time.perf_counter()
            task.take_action(action)
            tick_seconds.append(time.perf_counter() - step_started)
            advanced = task.ticks - tick
            assert advanced == 1 or (advanced == 0 and task.done), (tick, task.ticks, task.done)
        stats = policy.stats()
        print(f'[smoke] {variant} gate3/4 stats: {json.dumps(stats, ensure_ascii=False)}', flush=True)
        assert stats['rgb_mismatch'] == 0, 'RGB bytes changed in transit'
        assert stats['infer_interval_ok'], stats['infer_ticks_head']
        expected_inferences = len(range(0, stats['n_ticks'], dataset.STRIDE * args.n_exec))
        assert stats['n_inferences'] == expected_inferences, (stats['n_inferences'], expected_inferences)
        assert stats['n_infer_ticks'] == expected_inferences, stats
        assert stats['infer_ticks_head'] == list(range(0, min(5, expected_inferences) * 60, 60)), stats
        infer_seconds = [s for t, s in timings if t % dataset.STRIDE == 0 and s > 0.02]
        hold_seconds = [s for t, s in timings if t % dataset.STRIDE != 0]
        print(f'[smoke] {variant} infer-call seconds: {[round(s, 3) for s in infer_seconds]}', flush=True)
        print(f'[smoke] {variant} mean infer-call {np.mean(infer_seconds)*1000:.1f} ms over {len(infer_seconds)} calls; '
              f'mean hold-call {np.mean(hold_seconds)*1e6:.1f} us over {len(hold_seconds)} calls', flush=True)
        steady = infer_seconds[3:] if len(infer_seconds) > 3 else infer_seconds
        if len(infer_seconds) > 3:
            print(f'[smoke] {variant} steady-state infer (drop first 3): mean {np.mean(steady)*1000:.1f} ms '
                  f'min {min(steady)*1000:.1f} max {max(steady)*1000:.1f}', flush=True)
        print(f'[smoke] {variant} mean take_action {np.mean(tick_seconds)*1000:.2f} ms; '
              f'mean get_obs {np.mean(obs_seconds)*1000:.2f} ms; '
              f'render-tick get_obs {np.mean(obs_seconds[::6])*1000:.2f} ms', flush=True)
        amortized = float(np.mean(tick_seconds) + np.mean(obs_seconds))
        steady_infer = float(np.mean(steady))
        per_tick = amortized + steady_infer / (dataset.STRIDE * args.n_exec)
        print(f'[smoke] {variant} amortized per-tick {per_tick*1000:.2f} ms '
              f'(physics+obs {amortized*1000:.2f} + infer {steady_infer/(dataset.STRIDE*args.n_exec)*1000:.2f})',
              flush=True)
        print(f'[smoke] {variant} report tick={task.report()["tick"]} done={task.done} '
              f'failure={task.report()["failure"]}', flush=True)
        return {'seed': scene['seed'], 'ticks': stats['n_ticks'], 'per_tick_ms': per_tick * 1000,
                'infer_ms': steady_infer * 1000, 'take_action_ms': float(np.mean(tick_seconds)) * 1000,
                'get_obs_ms': float(np.mean(obs_seconds)) * 1000,
                'sealed_ever': stats['sealed_ever'], 'clip_count': stats['clip_count']}
    finally:
        task.close_env()


if __name__ == '__main__':
    main()