#!/usr/bin/env python
"""Policy-side socket server. Launch with the lerobot-py312 interpreter.

One worker serves one env shard. Weights load once at startup; every request is
either a control message or a single 10 Hz observation -> n_exec actions.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from policies.pallet_v3_wire import recv_frame, send_frame, unpack_rgb, pack_f32

CAMERAS = ('head', 'wrist')


def _derive_cameras(checkpoint):
    """Real cameras from the checkpoint VISUAL features, in order, dropping the
    pi05 empty_camera_* placeholder slots (the preprocessor fills those internally).
    Mirrors XPolicyLab Lerobot_Pi05._resolve_cameras so 2-cam ckpts derive ('head','wrist')."""
    cfg = json.loads((Path(checkpoint) / 'config.json').read_text(encoding='utf-8'))
    names = []
    for key, feature in cfg.get('input_features', {}).items():
        ftype = feature.get('type') if isinstance(feature, dict) else getattr(feature, 'type', None)
        if str(getattr(ftype, 'value', ftype)).upper() != 'VISUAL':
            continue
        name = key.split('observation.images.')[-1]
        if not name.startswith('empty_camera'):
            names.append(name)
    if not names:
        raise ValueError(f'No VISUAL input features found in checkpoint config: {checkpoint}')
    return tuple(names)


def dispatch(core, header, blobs):
    op = header.get('op')
    if op == 'ping':
        return {'ok': True, 'op': op, 'pid': os.getpid()}, []
    if op == 'info':
        return {'ok': True, 'op': op, 'info': core.info()}, []
    if op == 'configure':
        return {'ok': True, 'op': op, 'configured': core.configure(header['spec'])}, []
    if op == 'reset':
        core.reset()
        return {'ok': True, 'op': op}, []
    if op == 'stats':
        return {'ok': True, 'op': op, 'stats': core.stats()}, []
    if op == 'infer':
        shape = header['rgb_shape']
        images = [unpack_rgb(blob, shape) for blob in blobs]
        actions = core.infer(header, images)
        payload, action_shape = pack_f32(actions)
        return {'ok': True, 'op': op, 'action_shape': action_shape,
                'rgb_sha256': [hashlib.sha256(blob).hexdigest() for blob in blobs]}, [payload]
    raise ValueError(f'Unknown op: {op!r}')


def serve(core, socket_path):
    path = Path(socket_path)
    if path.exists():
        raise FileExistsError(f'Socket already exists: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    server.listen(1)
    print(f'[worker] ready pid={os.getpid()} socket={path}', flush=True)
    try:
        while True:
            connection, _ = server.accept()
            with connection:
                while True:
                    try:
                        header, blobs = recv_frame(connection)
                    except (ConnectionError, OSError):
                        break
                    if header.get('op') == 'shutdown':
                        send_frame(connection, {'ok': True, 'op': 'shutdown'})
                        print('[worker] shutdown requested', flush=True)
                        return
                    try:
                        response, response_blobs = dispatch(core, header, blobs)
                    except Exception as exc:
                        traceback.print_exc()
                        response = {'ok': False, 'op': header.get('op'),
                                    'error': f'{type(exc).__name__}: {exc}'}
                        response_blobs = []
                    send_frame(connection, response, response_blobs)
    finally:
        server.close()
        path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description='palletizing_v3 π0.5 policy worker (lerobot-py312)')
    parser.add_argument('--socket', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--n-exec', type=int, default=10)
    parser.add_argument('--n-samples', type=int, default=1,
                        help='average K independent flow draws per observation (1 = authoritative arm)')
    args = parser.parse_args()

    # from_pretrained materialises weights on cuda:0 before .to(device), which would
    # reserve ~9.5 GB on the GPU hosting the demo panels. Mask everything else first.
    physical = args.device
    device = args.device
    if args.device.startswith('cuda:'):
        os.environ['CUDA_VISIBLE_DEVICES'] = args.device.split(':', 1)[1]
        device = 'cuda:0'
    elif args.device == 'cuda':
        device = 'cuda:0'

    from policies.pallet_v3_pi05_core import Pi05Core
    cameras = _derive_cameras(args.checkpoint)
    core = Pi05Core(args.checkpoint, device=device, n_exec=args.n_exec, physical_device=physical,
                    n_samples=args.n_samples, cameras=cameras)
    info = core.info()
    print(f"[worker] cameras={list(cameras)}", flush=True)
    print(f"[worker] loaded {info['parameters']/1e9:.3f} B params dtype={info['dtype']} "
          f"chunk_size={info['chunk_size']} n_exec={info['n_exec']} n_samples={info['n_samples']} "
          f"device={info['physical_device']} "
          f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}", flush=True)
    print(f"[worker] checkpoint={info['checkpoint']}", flush=True)
    print(f"[worker] sha256={info['checkpoint_sha256']}", flush=True)
    print(f"[worker] use_relative_actions={info['use_relative_actions']} "
          f"relative_enabled={info['relative_enabled']} mask={info['relative_mask']} "
          f"exclude_joints={info['relative_exclude_joints']} "
          f"absolute_wired={info['absolute_wired_to_relative']} "
          f"queue_bound={info['relative_queue_bound']}", flush=True)
    print(f"[worker] pre_steps={info['pre_steps']}", flush=True)
    print(f"[worker] post_steps={info['post_steps']}", flush=True)
    serve(core, args.socket)


if __name__ == '__main__':
    main()