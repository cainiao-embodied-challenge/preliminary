import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from scripts.collect_pallet_v3 import dataset, make_task, VARIANTS
import numpy as np
import pallet_v3_scoring as scoring


class HoldPolicy:
    def __call__(self, observation):
        return np.r_[observation['qpos'], 0.].astype(np.float32)


def hold_factory():
    return HoldPolicy()


def plugin_factory(specification):
    if ':' not in specification:
        raise ValueError('--policy must be a trusted local path.py:factory')
    filename, name = specification.rsplit(':', 1)
    path = Path(filename).expanduser().resolve(strict=True)
    if path.suffix != '.py' or not name.isidentifier():
        raise ValueError('Expected a Python file and a factory identifier')
    spec = importlib.util.spec_from_file_location('trusted_pallet_v3_policy_' + uuid.uuid4().hex, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    factory = getattr(module, name)
    if not callable(factory):
        raise TypeError('Policy factory is not callable')
    return factory


def validate_specs(specs, tasks, group=None):
    """Mirror collect_pallet_v3 spec rules, but uniqueness is (variant, seed)."""
    if not isinstance(specs, list) or not specs:
        raise ValueError('specs must be a nonempty list')
    seen, kept = set(), []
    for spec in specs:
        if not isinstance(spec, dict):
            raise ValueError('each spec must be an object')
        variant = spec.get('variant')
        if variant not in VARIANTS:
            raise ValueError(f'spec variant must be one of {VARIANTS}')
        seed = spec.get('seed')
        if type(seed) is not int or not 0 <= seed < 2**31:
            raise ValueError('each spec needs a non-negative 31-bit integer seed')
        if (variant, seed) in seen:
            raise ValueError('spec (variant, seed) pairs must be unique')
        seen.add((variant, seed))
        count = spec.get('count')
        if type(count) is not int or not 5 <= count <= 20:
            raise ValueError('spec count must be an integer in 5-20')
        if variant in ('T1', 'T3'):
            if spec.get('sku') not in ('S', 'M', 'L'):
                raise ValueError('T1/T3 spec needs sku S/M/L')
            if 'mix' in spec:
                raise ValueError('T1/T3 spec must not carry mix')
        else:
            mix = spec.get('mix')
            if (not isinstance(mix, dict) or set(mix) != {'S', 'M', 'L'}
                    or any(type(v) is not int or v < 0 for v in mix.values())):
                raise ValueError('spec mix must map S/M/L to nonnegative integers')
            if sum(mix.values()) != count:
                raise ValueError('spec mix must sum to spec count')
            if 'sku' in spec:
                raise ValueError('T2/T4 spec must not carry sku')
        stress = spec.get('stress', 1.0)
        if type(stress) not in (int, float) or not 0 <= stress <= 5:
            raise ValueError('spec stress must be a number in 0-5')
        suction = spec.get('suction_scale', 1.0)
        if type(suction) not in (int, float) or not 0 < suction <= 1:
            raise ValueError('spec suction_scale must be a number in (0, 1]')
        if variant in tasks and (group is None or spec.get('group') == group):
            kept.append(spec)
    if not kept:
        raise ValueError('no specs left after task/group filtering')
    return kept


def repro_check(task, spec, provenance):
    report = task.report()
    expected_fp = spec.get('expected_source_sha256')
    expected_jitter = spec.get('expected_jitter')
    expected_counts = spec.get('expected_counts')
    checks = {
        'L1_source_fingerprint': provenance['source']['sha256'] == expected_fp if expected_fp else None,
        'L2_jitter': (dataset.json_text(report['jitter']) == dataset.json_text(expected_jitter)
                      if expected_jitter is not None else None),
        'L3_counts': report['counts'] == expected_counts if expected_counts is not None else None,
        'L3_count': report['count'] == spec['count'],
        'L3_stress': report['stress'] == spec.get('stress', 1.0),
        'L3_suction_scale': report['suction_scale'] == spec.get('suction_scale', 1.0),
    }
    checks['ok'] = all(value is not False for value in checks.values())
    return checks


def progress_of(report, variant):
    count = report.get('count')
    items = report.get('received' if variant in ('T1', 'T2') else 'delivered')
    if type(count) is not int or count < 1 or not isinstance(items, list):
        return None
    return len(items) / count


def _block(rows):
    episodes = len(rows)
    successes = sum(r['success'] for r in rows)
    progresses = [r['progress'] for r in rows if r['progress'] is not None]
    codes = {}
    for row in rows:
        key = row['failure_code'] or ('budget_exhausted' if row['error'] else 'none')
        codes[key] = codes.get(key, 0) + 1
    return {'episodes': episodes, 'successes': successes,
            'success_rate': successes / episodes if episodes else 0.0,
            'failure_codes': dict(sorted(codes.items())),
            'progress_mean': sum(progresses) / len(progresses) if progresses else None,
            'process_mean': scoring.mean([r.get('process_score') for r in rows]),
            'task_mean': scoring.mean([r.get('task_score') for r in rows]),
            'overall_mean': scoring.mean([r.get('overall_score') for r in rows]),
            'completion_mean': scoring.mean([r.get('completion') for r in rows]),
            'compliance_mean': scoring.mean([r.get('compliance') for r in rows]),
            'space_mean': scoring.mean([r.get('space_utilization') for r in rows]),
            'complete_but_unstable': sum(r['complete_but_unstable'] for r in rows)}


def summarize(results, tasks):
    by_task = {v: _block([r for r in results if r['variant'] == v])
               for v in tasks if any(r['variant'] == v for r in results)}
    summary = {'episodes': len(results), 'successes': sum(r['success'] for r in results),
               'success_rate': sum(r['success'] for r in results) / len(results) if results else 0.0,
               'results': results,
               'by_task': by_task,
               'by_group': {g: _block([r for r in results if r['group'] == g])
                            for g in sorted({r['group'] for r in results if r['group']})}}
    # 等权聚合：任务间等权（各任务场景均值的均值）；过程/任务等权已含于 overall_score。
    summary['process_mean'] = scoring.mean([b['process_mean'] for b in by_task.values()])
    summary['task_mean'] = scoring.mean([b['task_mean'] for b in by_task.values()])
    summary['overall_mean'] = scoring.mean([b['overall_mean'] for b in by_task.values()])
    summary['failure_modes'] = _block(results)['failure_codes']
    return summary


def evaluate(output, tasks, episodes, policy_factory, start_seed=0, max_ticks=None,
             task_factory=make_task, config_path=None, specs=None, group=None):
    if specs is None:
        if episodes < 1 or start_seed < 0 or start_seed + episodes > 2**31:
            raise ValueError('Invalid episode count or seed range')
        work = [(variant, seed, None) for variant in tasks
                for seed in range(start_seed, start_seed + episodes)]
    else:
        work = [(s['variant'], s['seed'], s) for s in validate_specs(specs, tasks, group)]
    if max_ticks is not None and max_ticks < 1:
        raise ValueError('max-ticks must be positive')
    if not tasks or any(t not in VARIANTS for t in tasks):
        raise ValueError('Unknown task variant')
    output = dataset.safe_output(output, 'result')
    if output.exists():
        raise FileExistsError(f'Evaluation output exists: {output}')
    output.mkdir(parents=True)
    cfg = scoring.load_scoring_config()
    results = []
    for variant, seed, spec in work:
        task, success, error = None, False, None
        report = {'success': False, 'done': False}
        provenance = repro = policy_stats = None
        wall_seconds = None
        scores = None
        try:
            policy = policy_factory()
            if not callable(policy):
                raise TypeError('Policy factory must return a callable accepting only observation')
            extra = {}
            if spec is not None:
                if variant in ('T2', 'T4') and spec.get('mix') is not None:
                    extra['mix'] = spec['mix']
                if spec.get('stress') is not None:
                    extra['stress'] = spec['stress']
                if spec.get('suction_scale') is not None:
                    extra['suction_scale'] = spec['suction_scale']
            task = task_factory(variant=variant, seed=seed, render=True, config_path=config_path,
                                count=(spec or {}).get('count'),
                                sku=(spec or {}).get('sku') if variant in ('T1', 'T3') else None,
                                **extra)
            scoring.install_no_early_stop(task, cfg)
            provenance = {'source': dataset.source_fingerprint(task.config),
                          'config': dataset.json_clean(task.config),
                          'config_sha256': dataset.digest_config(task.config)}
            if spec is not None:
                repro = repro_check(task, spec, provenance)
                if not repro['ok']:
                    raise RuntimeError(f'Scene reproduction gate failed: {repro}')
            if max_ticks:
                # 评测侧运行时覆盖时限（env 文件冻结、指纹已按原始 config 计算）。
                task.config['limits']['max_ticks'] = int(max_ticks)
            if hasattr(policy, 'configure'):
                policy.configure({**(spec or {'variant': variant, 'seed': seed}),
                                  'qlimits': task.robot.qlimits.tolist()})
            if hasattr(policy, 'reset'):
                policy.reset()
            limit = scoring.loop_limit(task, cfg, max_ticks)
            # 与 demo model_step 同构：3-cam checkpoint 的 worker 需要 overview 帧，
            # 否则 bridge._infer 在 obs['cameras']['overview'] 处 KeyError。
            need_overview = 'overview' in getattr(policy, 'cameras', ())
            images = None
            started = time.perf_counter()
            for _ in range(limit):
                if task.done:
                    break
                current = task.get_obs(include_images=task.ticks % dataset.STRIDE == 0,
                                       include_overview=need_overview)
                if 'cameras' in current:
                    images = current['cameras']
                if images is None:
                    raise RuntimeError('No initial camera observation')
                current['cameras'] = images
                action = np.asarray(policy(dataset.policy_observation(current)), dtype=np.float32)
                if action.shape != (7,) or not np.isfinite(action).all() or action[6] not in (0., 1.):
                    raise ValueError('Policy must return finite absolute six-joint targets plus binary vacuum')
                tick = task.ticks
                task.take_action(action)
                advanced = task.ticks - tick
                # 关早停后 motion_collision veto 仍不步进物理（advanced==0）但不再置 done；
                # 容忍 0（veto）/1（正常），仅以 done（time_limit/stable_success）或预算上限停止。
                if advanced not in (0, 1):
                    raise RuntimeError('take_action advanced an unexpected number of control ticks')
            scoring.settle_wait(task, cfg)
            wall_seconds = time.perf_counter() - started
            report = task.report()
            success = bool(task.done and task.success and report.get('success') is True and
                           report.get('done') is True and report.get('audit', {}).get('passed') is True and
                           not report.get('failure'))
            scores = scoring.score_scene(task, variant, cfg, wall_seconds)
            if not task.done:
                error = 'Evaluation control-tick budget exhausted'
            if hasattr(policy, 'stats'):
                policy_stats = policy.stats()
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            if task is not None:
                try:
                    report = task.report()
                except Exception as report_error:
                    report = {'success': False, 'report_error': str(report_error)}
            success = False
        finally:
            if task is not None:
                try:
                    task.close_env()
                except Exception as close_error:
                    error = (error + '; ' if error else '') + f'close_env: {close_error}'
        progress = progress_of(report, variant)
        failure = report.get('failure') or {}
        scores = scores or {}
        entry = {'variant': variant, 'seed': seed, 'success': success, 'error': error,
                 'report': report, 'provenance': provenance, 'policy_input': 'get_obs_only_hold_last_RGBD_10Hz',
                 'expert_called': False,
                 'group': (spec or {}).get('group'), 'spec': spec, 'progress': progress,
                 'ticks': report.get('tick'),
                 'sim_seconds': (report.get('tick') or 0) / dataset.CONTROL_HZ,
                 'failure_code': failure.get('code'), 'failure_message': failure.get('message'),
                 'wall_seconds': wall_seconds, 'policy_stats': policy_stats, 'repro_check': repro,
                 'process_score': scores.get('process_score'), 'task_score': scores.get('task_score'),
                 'overall_score': scores.get('overall_score'), 'completion': scores.get('completion'),
                 'compliance': scores.get('compliance'), 'space_utilization': scores.get('space_utilization'),
                 'completed': scores.get('completed'), 'scoring': scores}
        try:
            dataset.json_clean(entry)
        except (ValueError, TypeError) as exc:
            entry.update(success=False, error=f'Invalid report serialization: {exc}',
                         report={'success': False}, provenance=None)
            success = False
        directory = output / variant / f'seed_{seed:010d}'
        directory.mkdir(parents=True)
        dataset.atomic_json(directory / 'report.json', entry)
        results.append({'variant': variant, 'seed': seed, 'success': success, 'error': entry['error'],
                        'group': entry['group'], 'progress': progress,
                        'failure_code': entry['failure_code'],
                        'process_score': scores.get('process_score'), 'task_score': scores.get('task_score'),
                        'overall_score': scores.get('overall_score'), 'completion': scores.get('completion'),
                        'compliance': scores.get('compliance'), 'space_utilization': scores.get('space_utilization'),
                        'complete_but_unstable': bool(progress == 1.0 and not success and entry['error'] is None)})
        summary = summarize(results, tasks)
        dataset.atomic_json(output / 'evaluation.json', summary)
        print(f'{variant} seed={seed}: success={success} progress={progress} '
              f'process={scores.get("process_score")} task={scores.get("task_score")} '
              f'overall={scores.get("overall_score")} error={entry["error"]}', flush=True)
    summary['output'] = str(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description='Evaluate real low-level v3 policies, never expert fallbacks')
    parser.add_argument('--task', choices=(*VARIANTS, 'all'), default='all')
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--start-seed', type=int, default=10000)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--policy', help='Trusted local path.py:factory; negative example: eval_pallet_v3.py:hold_factory')
    source.add_argument('--checkpoint', help='Trusted local BC checkpoint generated by train_pallet_v3_bc.py')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--max-ticks', type=int)
    parser.add_argument('--config-path')
    parser.add_argument('--specs', help='JSON manifest ({"episodes": [...]} or a bare list); overrides --episodes/--start-seed')
    parser.add_argument('--group', help='Keep only specs with this group (seen/unseen/failed)')
    parser.add_argument('--output', default=str(ROOT / 'result/palletizing_v3' / ('eval_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])))
    args = parser.parse_args()
    try:
        os.environ['PALLET_V3_EVAL_DEVICE'] = args.device
        specs = None
        if args.specs:
            document = json.loads(Path(args.specs).read_text(encoding='utf-8'))
            specs = document['episodes'] if isinstance(document, dict) else document
        if args.policy:
            factory = plugin_factory(args.policy)
            policy = factory()
            if not callable(policy):
                raise TypeError('Plugin factory did not return a callable policy')
        else:
            from train_pallet_v3_bc import BCPolicy
            BCPolicy(args.checkpoint, args.device)
            factory = lambda: BCPolicy(args.checkpoint, args.device)
        result = evaluate(args.output, VARIANTS if args.task == 'all' else (args.task,), args.episodes,
                          factory, args.start_seed, args.max_ticks, config_path=args.config_path,
                          specs=specs, group=args.group)
        print(dataset.json_text(result))
    except Exception as exc:
        parser.exit(2, f'Evaluation error: {type(exc).__name__}: {exc}\n')


if __name__ == '__main__':
    main()
