"""Batch driver: top up each palletizing_v3 variant to a success/failure quota.

Default quota per variant: 45 unique successful trajectories + 5 retained RL
failure trajectories (published as episode_XXXXXXX_failed.*).

Randomized specs per episode:
    T1/T3: sku uniform S/M/L; count ranges S:5-20, M:5-12, L:5-11
    T2/T4: count 5-12 with a random feasible S/M/L mix (total fixed per episode)
Every seed carries scene jitter, so each trajectory is unique. Once the
success quota is met, remaining rounds induce failures with reduced suction
(suction_scale) plus mild stress; induced successes are kept and counted.
Seeds are unique random draws above the current native maximum, sorted
ascending per batch because seed.txt requires ascending seed order.
"""
import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.collect_pallet_v3 import (RAW_DIRNAME, TASK_NAME, VARIANTS,  # noqa: E402
                                       _resumable, collect)

COUNT_RANGES = {'S': (5, 20), 'M': (5, 12), 'L': (5, 11)}
SUCTION_FAILURE_SCALES = (0.05, 0.1, 0.25, 0.4)


def _load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


packing = _load('_pallet_v3_batch_packing', 'envs/palletizing_v3/packing.py')
_config = _load('_pallet_v3_batch_config', 'envs/palletizing_v3/config.py').load_config()
_MIX_CACHE = {}


def _mixes(count):
    if count not in _MIX_CACHE:
        _MIX_CACHE[count] = packing.feasible_mixes(count, _config)
    return _MIX_CACHE[count]


def _manifest(raw_root):
    path = raw_root / 'manifest.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'successes': [], 'failures': []}


def _delivery_counts(delivery, variant):
    base = delivery / variant
    data = base / 'data'
    paths = sorted(data.glob('episode_*.hdf5')) if data.is_dir() else []
    failed = sum(p.stem.endswith('_failed') for p in paths)
    seed_path = base / 'seed.txt'
    seeds = [int(t) for t in seed_path.read_text(encoding='utf-8').split()] if seed_path.exists() else []
    return len(paths) - failed, failed, seeds


def _used_seeds(raw_root, delivery, variant):
    manifest = _manifest(raw_root)
    used = {e['seed'] for e in manifest['successes'] + manifest['failures'] if e['variant'] == variant}
    return used | set(_delivery_counts(delivery, variant)[2])


def _make_spec(variant, seed, rng, induce=False):
    if variant in ('T1', 'T3'):
        sku = rng.choice(('S', 'M', 'L'))
        low, high = COUNT_RANGES[sku]
        spec = {'seed': seed, 'count': rng.randint(low, high), 'sku': sku}
    else:
        count = rng.randint(5, 12)
        spec = {'seed': seed, 'count': count, 'mix': dict(rng.choice(_mixes(count)))}
    if induce:
        spec['suction_scale'] = rng.choice(SUCTION_FAILURE_SCALES)
        # T3/T4 setup audit rejects overhanging stacks above ~1.5 stress.
        spec['stress'] = round(rng.uniform(1.0, 2.0 if variant in ('T1', 'T2') else 1.3), 3)
    return spec


def _target_raw(delivery):
    """First free-or-compatible raw root; concurrent drivers converge on the same one."""
    base = delivery / RAW_DIRNAME
    for index in range(1000):
        candidate = base if index == 0 else base.with_name(f'{base.name}_{index:06d}')
        if not candidate.exists() or _resumable(candidate, True):
            return candidate
    raise RuntimeError(f'No usable raw root under {delivery}')


def run_variant(variant, success_target, failure_target, seed_max, rng, delivery, raw_root, max_rounds,
                seed_min=0):
    stale_rounds = 0
    for _ in range(max_rounds):
        successes, failures, native_seeds = _delivery_counts(delivery, variant)
        if successes >= success_target and failures >= failure_target:
            return successes, failures
        induce = successes >= success_target
        need = max(2, min((failure_target - failures) * 2, 8)) if induce else min(success_target - successes, 10)
        used = _used_seeds(raw_root, delivery, variant)
        # A shard driver owns a disjoint seed band so two lines can fill one
        # variant quota and still merge into ascending seed order.
        low = max(seed_min, max(native_seeds, default=-1) + 1)
        pool = [s for s in range(low, seed_max + 1) if s not in used]
        while len(pool) < need:
            seed_max *= 10
            pool = [s for s in range(low, seed_max + 1) if s not in used]
            print(f'{variant}: seed pool exhausted below {seed_max // 10}, extending to {seed_max}', flush=True)
        specs = [_make_spec(variant, seed, rng, induce) for seed in sorted(rng.sample(pool, need))]
        mode = 'failure-induction' if induce else 'success'
        print(f'{variant}: {mode} batch of {len(specs)} (success {successes}/{success_target}, '
              f'failed {failures}/{failure_target}), seeds {specs[0]["seed"]}..{specs[-1]["seed"]}', flush=True)
        result = collect(raw_root, tasks=(variant,), specs=specs, delivery=delivery, task_name=TASK_NAME)
        raw_root = Path(result['raw_root'])
        new_successes, new_failures, _ = _delivery_counts(delivery, variant)
        gained = (new_successes - successes) + (new_failures - failures)
        print(f'{variant}: +{gained} -> success {new_successes}/{success_target}, '
              f'failed {new_failures}/{failure_target}', flush=True)
        if gained <= 0:
            stale_rounds += 1
            if stale_rounds >= 3:
                raise RuntimeError(f'{variant}: no progress in {stale_rounds} consecutive batches; inspect failed/')
        else:
            stale_rounds = 0
    raise RuntimeError(f'{variant}: round cap {max_rounds} reached before quota')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument('--success-target', type=int, default=45)
    parser.add_argument('--failure-target', type=int, default=5)
    parser.add_argument('--seed-max', type=int, default=999)
    parser.add_argument('--seed-min', type=int, default=0)
    parser.add_argument('--rng-seed', type=int, default=20261203)
    parser.add_argument('--max-rounds', type=int, default=60)
    parser.add_argument('--data-root', default=str(ROOT / 'data'))
    args = parser.parse_args()
    rng = random.Random(args.rng_seed)
    delivery = Path(args.data_root) / TASK_NAME
    raw_root = _target_raw(delivery)
    if raw_root != delivery / RAW_DIRNAME:
        print(f'Existing {delivery / RAW_DIRNAME} incompatible; using {raw_root}', flush=True)
    summary = {}
    for variant in args.variants:
        successes, failures = run_variant(variant, args.success_target, args.failure_target,
                                          args.seed_max, rng, delivery, raw_root, args.max_rounds,
                                          seed_min=args.seed_min)
        summary[variant] = {'success': successes, 'failed': failures}
        print(f'{variant}: DONE success={successes} failed={failures}', flush=True)
    print(json.dumps({'success_target': args.success_target, 'failure_target': args.failure_target,
                      'counts': summary}, sort_keys=True))
    ok = all(c['success'] >= args.success_target and c['failed'] >= args.failure_target
             for c in summary.values())
    return 0 if ok else 2


if __name__ == '__main__':
    raise SystemExit(main())