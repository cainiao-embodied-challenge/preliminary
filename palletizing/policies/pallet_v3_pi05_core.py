"""π0.5 inference core for palletizing_v3 — runs in the lerobot-py312 process.

Holds the policy and the pre/post pipelines. The 10 Hz <-> 60 Hz rhythm gate lives
on the env side (pallet_v3_pi05_bridge.py); this side is one request = one chunk.
"""
import hashlib
from pathlib import Path

import numpy as np
import torch

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.processor.relative_action_processor import (
    AbsoluteActionsProcessorStep,
    RelativeActionsProcessorStep,
)
from lerobot.utils.constants import OBS_STATE

CAMERAS = ('head', 'wrist')
TORCH_SEED_BASE = 20261207
_DTYPES = {'bf16': torch.bfloat16, 'bfloat16': torch.bfloat16, 'fp32': torch.float32, 'float32': torch.float32}


def _normalize_dtype(dtype):
    key = str(dtype).lower()
    if key not in _DTYPES:
        raise ValueError(f'Unsupported dtype {dtype!r}; expected bf16/fp32')
    return _DTYPES[key]


def checkpoint_sha256(checkpoint):
    path = Path(checkpoint) / 'model.safetensors'
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


class Pi05Core:
    def __init__(self, checkpoint, device='cuda:1', n_exec=10, physical_device=None, n_samples=1,
                 cameras=CAMERAS, dtype=None):
        self.checkpoint = str(Path(checkpoint).resolve())
        self.device = device
        self.physical_device = physical_device or device
        self.n_exec = int(n_exec)
        self._base_n_exec = self.n_exec
        self.n_samples = int(n_samples)
        self.cameras = tuple(cameras)
        if not 1 <= self.n_samples <= 64:
            raise ValueError('n_samples must be in 1..64')
        self._sha256 = None
        config = PI05Config.from_pretrained(self.checkpoint)
        if dtype is not None:
            config.dtype = _normalize_dtype(dtype)
        if self.n_exec < 1 or self.n_exec > config.chunk_size:
            raise ValueError('n_exec must be in 1..chunk_size')
        self.policy = PI05Policy.from_pretrained(self.checkpoint, config=config)
        self.policy.to(device).eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=self.policy.config,
            pretrained_path=self.checkpoint,
            preprocessor_overrides={'device_processor': {'device': device}},
            postprocessor_overrides={'device_processor': {'device': 'cpu'}},
        )
        self.chunk_size = int(self.policy.config.chunk_size)
        self.max_action_dim = int(self.policy.config.max_action_dim)
        self.limits = None
        self.spec = None
        self.torch_seed = None
        self._generator = None
        self._lo = self._hi = None
        self.reset()

    def pipeline_info(self):
        """Reporting only: which action representation the loaded pipelines actually implement."""
        rel = next((s for s in self.pre.steps if isinstance(s, RelativeActionsProcessorStep)), None)
        absolute = next((s for s in self.post.steps if isinstance(s, AbsoluteActionsProcessorStep)), None)
        return {
            'use_relative_actions': bool(self.policy.config.use_relative_actions),
            'relative_exclude_joints': list(self.policy.config.relative_exclude_joints),
            'pre_steps': [type(s)._registry_name for s in self.pre.steps],
            'post_steps': [type(s)._registry_name for s in self.post.steps],
            'relative_enabled': bool(rel is not None and rel.enabled),
            'relative_action_names': list(rel.action_names) if rel is not None and rel.action_names else None,
            'relative_mask': rel._build_mask(7) if rel is not None else None,
            'absolute_enabled': bool(absolute is not None and absolute.enabled),
            'absolute_wired_to_relative': bool(absolute is not None and rel is not None
                                              and absolute.relative_step is rel),
            'relative_queue_bound': bool(rel is not None and rel._count_queued_actions is not None),
        }

    def info(self):
        if self._sha256 is None:
            self._sha256 = checkpoint_sha256(self.checkpoint)
        return {
            'checkpoint': self.checkpoint,
            'checkpoint_sha256': self._sha256,
            'device': self.device,
            'physical_device': self.physical_device,
            'n_exec': self.n_exec,
            'n_samples': self.n_samples,
            'chunk_size': self.chunk_size,
            'n_action_steps': int(self.policy.config.n_action_steps),
            'dtype': str(self.policy.config.dtype),
            'n_obs_steps': int(self.policy.config.n_obs_steps),
            'parameters': sum(p.numel() for p in self.policy.parameters()),
            'input_features': list(self.policy.config.input_features),
            'cameras': list(self.cameras),
            **self.pipeline_info(),
        }

    def configure(self, spec):
        limits = np.asarray(spec['qlimits'], dtype=np.float64)
        if limits.shape != (6, 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
            raise ValueError(f'Bad qlimits: {limits.shape}')
        self.limits = limits
        # float32(3.142) rounds above 3.142, so clip one ulp inside the limit.
        self._lo = np.nextafter(limits[:, 0].astype(np.float32), np.float32(-np.inf))
        self._hi = np.nextafter(limits[:, 1].astype(np.float32), np.float32(np.inf))
        requested = spec.get('n_exec', self._base_n_exec)
        if type(requested) is not int or not 1 <= requested <= self.chunk_size:
            raise ValueError(f'n_exec must be an integer in 1..{self.chunk_size}, got {requested!r}')
        self.n_exec = requested
        self.spec = {k: v for k, v in spec.items() if k != 'qlimits'}
        self.torch_seed = TORCH_SEED_BASE + int(spec['seed'])
        torch.manual_seed(self.torch_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.torch_seed)
        # Dedicated CPU generator: the K noise draws are reproducible per episode and
        # independent of the global RNG, so n_samples=1 keeps the authoritative path untouched.
        self._generator = torch.Generator()
        self._generator.manual_seed(self.torch_seed)
        return {'seed': int(spec['seed']), 'torch_seed': self.torch_seed, 'n_exec': self.n_exec,
                'n_samples': self.n_samples, 'cameras': list(self.cameras)}

    def reset(self):
        self.policy.reset()
        if self._generator is not None:
            self._generator.manual_seed(self.torch_seed)
        self.n_inferences = 0
        self.clip_count = 0
        self.vacuum_raw_min = None
        self.vacuum_raw_max = None
        self.last_chunk_range = None
        self.draw_spread = None

    def _legalize(self, action):
        if self._lo is None:
            raise RuntimeError('configure() must precede infer()')
        joints = np.asarray(action[:6], dtype=np.float32)
        if np.any(joints < self.limits[:, 0]) or np.any(joints > self.limits[:, 1]):
            self.clip_count += 1
        clipped = np.clip(joints, self._lo, self._hi)
        raw = float(action[6])
        self.vacuum_raw_min = raw if self.vacuum_raw_min is None else min(self.vacuum_raw_min, raw)
        self.vacuum_raw_max = raw if self.vacuum_raw_max is None else max(self.vacuum_raw_max, raw)
        vacuum = np.float32(1.0 if raw >= 0.5 else 0.0)
        return np.concatenate([clipped, [vacuum]]).astype(np.float32)

    def _observation(self, header, images):
        qpos = np.asarray(header['qpos'], dtype=np.float32).reshape(6)
        vacuum = np.asarray(header['vacuum'], dtype=np.float32).reshape(1)
        state = np.concatenate([qpos, vacuum])
        observation = {OBS_STATE: torch.from_numpy(state), 'task': str(header['instruction'])}
        for name, image in zip(self.cameras, images):
            # pi05 does img*2-1 internally, so the input must be float32 in [0,1].
            tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float().div_(255.0)
            observation[f'observation.images.{name}'] = tensor
        return observation

    @torch.inference_mode()
    def _restore(self, observation):
        batch = self.pre(observation)
        if self.n_samples == 1:
            chunk = self.policy.predict_action_chunk(batch)
            self.draw_spread = None
        else:
            # Average in the model's own output space, before unnormalization: QUANTILES
            # unnormalization is per-dimension affine, so this equals averaging restored actions.
            draws = [self.policy.predict_action_chunk(
                batch, noise=torch.randn((1, self.chunk_size, self.max_action_dim),
                                         generator=self._generator, dtype=torch.float32))
                for _ in range(self.n_samples)]
            stacked = torch.stack(draws)
            chunk = stacked.mean(dim=0)
            self.draw_spread = float((stacked - chunk).abs().mean())
        if chunk.ndim != 3 or chunk.shape[0] != 1 or chunk.shape[1] != self.chunk_size or chunk.shape[2] != 7:
            raise RuntimeError(f'Unexpected chunk shape {tuple(chunk.shape)}')
        selected = chunk[:, :self.n_exec]
        restored = self.post(selected)[0].detach().cpu().float().numpy()
        if restored.shape != (self.n_exec, 7) or not np.isfinite(restored).all():
            raise RuntimeError(f'Bad restored actions {restored.shape}')
        self.last_chunk_range = [float(chunk.min()), float(chunk.max())]
        self.n_inferences += 1
        return restored

    def infer(self, header, images):
        restored = self._restore(self._observation(header, images))
        return np.stack([self._legalize(row) for row in restored])

    @torch.inference_mode()
    def infer_observation(self, observation, legalize=True):
        """Offline calibration entry: feed dataset tensors straight through the same path."""
        restored = self._restore(observation)
        return np.stack([self._legalize(row) for row in restored]) if legalize else restored

    def stats(self):
        return {
            'n_inferences': self.n_inferences,
            'clip_count': self.clip_count,
            'vacuum_raw_min': self.vacuum_raw_min,
            'vacuum_raw_max': self.vacuum_raw_max,
            'last_chunk_range': self.last_chunk_range,
            'torch_seed': self.torch_seed,
            'n_exec': self.n_exec,
            'n_samples': self.n_samples,
            'draw_spread': self.draw_spread,
        }