import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import subprocess
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo.palletizing_v3.runtime import prepare


def main():
    parser = argparse.ArgumentParser(description='Independent RoboTwin palletizing V3')
    parser.add_argument('--panel', action='store_true')
    parser.add_argument('--background', action='store_true')
    parser.add_argument('--port', type=int, default=8784)
    parser.add_argument('--task', choices=('T1', 'T2', 'T3', 'T4', 'all'), default='T1')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--count', type=int)
    parser.add_argument('--sku', choices=('S', 'M', 'L'))
    parser.add_argument('--no-render', action='store_true')
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--max-ticks', type=int, default=30000)
    parser.add_argument('--policy', help='trusted local path.py:factory driving the panel instead of the expert')
    parser.add_argument('--manifest', help='eval manifest JSON offering its episodes as scene presets')
    args = parser.parse_args()
    prepare()
    if args.background:
        if not args.panel:
            parser.error('--background requires --panel')
        log = ROOT / 'result/palletizing_v3' / f'panel-{args.port}-{uuid4().hex}.log'
        forwarded = [sys.executable, str(Path(__file__).resolve()), '--panel', '--port', str(args.port)]
        for flag in ('--policy', '--manifest'):
            value = getattr(args, flag[2:])
            if value:
                forwarded += [flag, value]
        with log.open('x') as stream:
            process = subprocess.Popen(forwarded, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        record = {'pid': process.pid, 'port': args.port, 'log': str(log)}
        log.with_suffix('.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
        print(json.dumps(record))
        return
    if args.panel:
        from demo.palletizing_v3.server import create_app
        app = create_app(policy_spec=args.policy, manifest_path=args.manifest)
        def stop(signum, frame):
            raise SystemExit(0)
        previous = signal.signal(signal.SIGTERM, stop)
        try:
            app.run(host='127.0.0.1', port=args.port, threaded=True, use_reloader=False)
        finally:
            try:
                app.extensions['pallet_worker'].close()
            finally:
                signal.signal(signal.SIGTERM, previous)
        return
    from envs.palletizing_v3.task import PalletTaskV3
    from PIL import Image
    tasks = ('T1', 'T2', 'T3', 'T4') if args.task == 'all' else (args.task,)
    passed = True
    for variant in tasks:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        output = ROOT / 'result/palletizing_v3' / f'{variant}-{args.seed}-{stamp}'
        output.mkdir(parents=True, exist_ok=False)
        task = PalletTaskV3()
        try:
            task.setup_demo(variant, args.seed, render=not args.no_render, count=args.count, sku=args.sku)
            if not args.preview:
                while not task.done and task.ticks < args.max_ticks:
                    task.expert_step()
                    if task.ticks % 600 == 0:
                        print(json.dumps({'task': variant, 'tick': task.ticks, 'phase': task.phase}), flush=True)
            report = task.report()
            (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
            for name, image in task.frames().items():
                Image.fromarray(image).save(output / f'{name}.png')
            print(json.dumps({'task': variant, 'success': task.success, 'failure': task.failure,
                              'report': str(output / 'report.json')}, ensure_ascii=False), flush=True)
            passed &= args.preview or task.success
        except Exception as exc:
            report = {'variant': variant, 'seed': args.seed, 'success': False, 'error': f'{type(exc).__name__}: {exc}'}
            (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
            print(json.dumps(report, ensure_ascii=False), flush=True)
            passed = False
        finally:
            task.close_env()
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
