"""Env-side `--policy` plugin for eval_pallet_v3.py. Runs in RoboTwin_py310.

Thin socket client that owns the 10 Hz <-> 60 Hz rhythm gate: the eval loop calls
us every 60 Hz control tick, but a chunk element may only advance on a native
10 Hz camera sample (tick % STRIDE == 0), and one inference covers N_EXEC elements.
Each element is linearly expanded across its STRIDE ticks rather than step-and-held:
the collision guard inspects the commanded pose, and a step target leads the expert's
own 60 Hz commands by up to 0.054 rad against a 1 mm seal tolerance.

Usage:
    PALLET_V3_PI05_SOCKET=/dev/shm/.../worker.sock \
    python eval_pallet_v3.py --policy policies/pallet_v3_pi05_bridge.py:bridge_factory ...
"""
import hashlib
import os
from pathlib import Path
import socket
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from policies.pallet_v3_wire import (pack_rgb, recv_frame, send_frame, unpack_f32)

CAMERAS = ('head', 'wrist')
STRIDE = int(os.environ.get('PALLET_V3_EVAL_STRIDE', '6'))
N_EXEC = int(os.environ.get('PALLET_V3_EVAL_N_EXEC', '10'))
TIMEOUT = float(os.environ.get('PALLET_V3_PI05_TIMEOUT', '300'))


class BridgePolicy:
    def __init__(self, socket_path):
        self.socket_path = str(socket_path)
        self.connection = None
        self.spec = None
        self.cameras = CAMERAS
        self.reset()

    def _connect(self):
        if self.connection is None:
            connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            connection.settimeout(TIMEOUT)
            connection.connect(self.socket_path)
            self.connection = connection
        return self.connection

    def _request(self, header, blobs=()):
        connection = self._connect()
        send_frame(connection, header, blobs)
        response, response_blobs = recv_frame(connection)
        if not response.get('ok'):
            raise RuntimeError(f"policy worker failed {header.get('op')}: {response.get('error')}")
        return response, response_blobs

    def configure(self, spec):
        if 'qlimits' not in spec:
            raise ValueError('configure() needs qlimits from task.robot.qlimits')
        self.spec = dict(spec)
        response, _ = self._request({'op': 'configure', 'spec': spec})
        configured = response['configured']
        if int(configured['seed']) != int(spec['seed']):
            raise RuntimeError('worker echoed a different seed')
        self.torch_seed = configured['torch_seed']
        self.n_exec = int(configured['n_exec'])
        self.cameras = tuple(configured.get('cameras', CAMERAS))
        return configured

    def reset(self):
        self._queue = []
        self._held = None
        self._start = None
        self._end = None
        self._last_tick = None
        self._last_action = None
        self.infer_ticks = []
        self.n_ticks = 0
        self.seal_ticks = 0
        self.first_seal_tick = None
        self.max_cups = 0
        self.rgb_mismatch = 0
        if self.connection is not None:
            self._request({'op': 'reset'})

    def _infer(self, obs):
        blobs, digests = [], []
        shape = None
        for name in self.cameras:
            payload, shape = pack_rgb(obs['cameras'][name]['rgb'])
            blobs.append(payload)
            digests.append(hashlib.sha256(payload).hexdigest())
        header = {'op': 'infer', 'tick': int(obs['tick']), 'variant': obs['variant'],
                  'instruction': obs['instruction'], 'qpos': np.asarray(obs['qpos']).tolist(),
                  'vacuum': np.asarray(obs['vacuum']).tolist(), 'rgb_shape': shape}
        response, response_blobs = self._request(header, blobs)
        if response['rgb_sha256'] != digests:
            self.rgb_mismatch += 1
            raise RuntimeError('RGB bytes changed in transit; frame protocol is misaligned')
        actions = unpack_f32(response_blobs[0], response['action_shape'])
        if actions.shape != (self.n_exec, 7) or not np.isfinite(actions).all():
            raise RuntimeError(f'Bad action block {actions.shape}')
        if not np.isin(actions[:, 6], (0., 1.)).all():
            raise RuntimeError('Worker returned a non-binary vacuum')
        return [row for row in actions]

    def __call__(self, obs):
        tick = int(obs['tick'])
        if self._last_tick is not None and tick not in (self._last_tick, self._last_tick + 1):
            raise RuntimeError(f'Control ticks must advance by zero or one: {self._last_tick} -> {tick}')
        if tick == self._last_tick and self._last_action is not None:
            # motion_collision veto froze physics (env safety guard, tick unchanged):
            # replay the same commanded pose; the eval/demo budget ends the episode.
            return self._last_action
        self._last_tick = tick
        self.n_ticks += 1
        cups = int(np.asarray(obs['active_cups']).sum())
        if cups > 0:
            self.seal_ticks += 1
            self.max_cups = max(self.max_cups, cups)
            if self.first_seal_tick is None:
                self.first_seal_tick = tick
        if tick % STRIDE == 0:
            if not self._queue:
                self._queue = self._infer(obs)
                self.infer_ticks.append(tick)
            self._held = self._queue.pop(0)
            self._start = self._end if self._end is not None else np.asarray(obs['qpos'], dtype=np.float32)
            self._end = np.asarray(self._held[:6], dtype=np.float32).copy()
        if self._held is None:
            raise RuntimeError('No action available before the first native sample')
        # The guard checks the *commanded* pose and the servo slews ~10x faster than the
        # expert moves, so a step-and-hold target arrives in one tick and leads the expert
        # by up to 0.054 rad (~43 mm) against a 1 mm seal tolerance. Spread each 10 Hz
        # element over its six ticks; measured on the expert's own 60 Hz commands this
        # cuts max deviation to 0.0048 rad.
        fraction = (tick % STRIDE + 1) / STRIDE
        q = self._start + (self._end - self._start) * fraction
        # Saturate at the physical joint stops (real-robot behavior) instead of letting
        # take_action raise on an out-of-limit target — no artificial system stop.
        qlimits = (self.spec or {}).get('qlimits')
        if qlimits is not None:
            qlimits = np.asarray(qlimits, dtype=np.float32)
            q = np.clip(q, qlimits[:, 0], qlimits[:, 1])
        self._last_action = np.concatenate([q, self._held[6:]]).astype(np.float32)
        return self._last_action

    def stats(self):
        response, _ = self._request({'op': 'stats'})
        worker = response['stats']
        expected = (self.n_ticks + STRIDE - 1) // STRIDE
        return {
            **worker,
            'n_ticks': self.n_ticks,
            'n_infer_ticks': len(self.infer_ticks),
            'infer_ticks_head': self.infer_ticks[:5],
            'infer_interval_ok': all(b - a == STRIDE * self.n_exec
                                     for a, b in zip(self.infer_ticks, self.infer_ticks[1:])),
            'native_samples': expected,
            'rgb_mismatch': self.rgb_mismatch,
            'sealed_ever': self.first_seal_tick is not None,
            'first_seal_tick': self.first_seal_tick,
            'seal_ticks': self.seal_ticks,
            'max_cups': self.max_cups,
            'stride': STRIDE,
            'expansion': 'interp_within_stride',
        }

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None


_SINGLETON = None


def bridge_factory():
    global _SINGLETON
    if _SINGLETON is None:
        socket_path = os.environ.get('PALLET_V3_PI05_SOCKET')
        if not socket_path:
            raise ValueError('Set PALLET_V3_PI05_SOCKET to the worker Unix socket path')
        _SINGLETON = BridgePolicy(socket_path)
    return _SINGLETON