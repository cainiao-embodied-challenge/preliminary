#!/usr/bin/env python
"""Model-driven palletizing_v3 demo: one lerobot-py312 worker + one RoboTwin_py310 panel.

The panel is the ordinary demo UI with an added driver switch, so the 3D viewer,
three cameras, single-step, speed control and overview MP4 recording all still work.
The policy plugin is the same bridge the closed-loop evaluation uses, with the same
interp-6 expansion, so what the panel shows is the evaluation arm's behaviour.

Run with the RoboTwin_py310 interpreter. Keep --run-dir on /dev/shm: the NAS root is
long enough to push the Unix socket path past the 108-byte sockaddr_un limit.
"""
import argparse
import os
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_pallet_v3_eval import DEFAULT_CKPT, ping, start_worker, stop_worker, wait_for_socket

DEFAULT_MANIFEST = ROOT / 'lerobot_runs/pi05_pallet_v3/eval/manifest_pi05_eval_v2.json'
BRIDGE = f'{ROOT}/policies/pallet_v3_pi05_bridge.py:bridge_factory'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8787)
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--checkpoint', default=str(DEFAULT_CKPT))
    parser.add_argument('--n-exec', type=int, default=10)
    parser.add_argument('--manifest', default=str(DEFAULT_MANIFEST))
    parser.add_argument('--run-dir', required=True, help='must not exist; holds the socket and logs')
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    socket_path = run_dir / 'worker.sock'
    if len(str(socket_path)) > 100:
        raise ValueError(f'Unix socket path too long ({len(str(socket_path))} bytes); use /dev/shm')
    worker, log = start_worker(socket_path, args.checkpoint, args.device, args.n_exec,
                               run_dir / 'worker.log', run_dir / 'tmp')
    app = None
    try:
        wait_for_socket(socket_path, proc=worker)
        print(f'worker ready pid={ping(socket_path)} socket={socket_path}', flush=True)
        os.environ['PALLET_V3_PI05_SOCKET'] = str(socket_path)
        from demo.palletizing_v3.server import create_app
        app = create_app(policy_spec=BRIDGE, manifest_path=args.manifest)
        print(f'panel http://127.0.0.1:{args.port}  driver=expert|model  manifest={args.manifest}', flush=True)

        def stop(signum, frame):
            raise SystemExit(0)

        previous = signal.signal(signal.SIGTERM, stop)
        try:
            app.run(host='127.0.0.1', port=args.port, threaded=True, use_reloader=False)
        finally:
            signal.signal(signal.SIGTERM, previous)
    finally:
        if app is not None:
            app.extensions['pallet_worker'].close()
        stop_worker(worker, log, socket_path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())