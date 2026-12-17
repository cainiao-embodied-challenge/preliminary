"""Native RoboTwin frame mapping and replay validation for the v3 collector.

The pkl cache rows use exactly the observation keys consumed by the original
envs/utils/pkl2hdf5.py writer (head_camera/left_camera, joint_action, endpose),
so collect_data.py's storage format is reproduced without a dual-arm fiction.
This module is IO-only: it never imports SAPIEN or the task environment, and it
is excluded from the task source fingerprint like dataset.py/native.py.
"""
import importlib.util
import json
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _load_dataset():
    name = 'pallet_v3_dataset'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / 'envs/palletizing_v3/dataset.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


dataset = _load_dataset()


def _codec():
    if not hasattr(_codec, '_module'):
        spec = importlib.util.spec_from_file_location('_pallet_v3_image_codec', ROOT / 'data/decode_image_bit.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _codec._module = module
    return _codec._module


def decode_image_bit(buffer):
    return _codec().decode_image_bit(buffer)


CAMERA_MAP = {'head': 'head_camera', 'wrist': 'left_camera', 'overview': 'front_camera'}
NATIVE_VISION = {'head': 'cam_head', 'wrist': 'cam_left_wrist', 'overview': 'cam_third_view'}
REQUIRED_VISION = ('cam_head', 'cam_left_wrist')
STATE_FIELDS = {'left_arm_joint_states': ('qpos', 6), 'left_ee_joint_states': ('vacuum', 1),
                'left_ee_poses': ('tcp_pose', 7)}


def native_frame(obs):
    """Map one v3 observation to the reference pkl row (measured states only)."""
    frame = {'observation': {}, 'pointcloud': [], 'joint_action': {}, 'endpose': {}}
    qpos = np.asarray(obs['qpos'], dtype=np.float32)
    vacuum = float(np.asarray(obs['vacuum']).reshape(-1)[0])
    frame['joint_action']['left_arm'] = qpos
    frame['joint_action']['left_gripper'] = vacuum
    frame['endpose']['left_endpose'] = np.asarray(obs['tcp_pose'], dtype=np.float32)
    frame['endpose']['left_gripper'] = vacuum
    for name, native_name in CAMERA_MAP.items():
        if name not in obs['cameras']:
            continue
        camera = obs['cameras'][name]
        observation = {
            'rgb': np.asarray(camera['rgb'], dtype=np.uint8),
            'intrinsic_cv': np.asarray(camera['intrinsics'], dtype=np.float64),
            'extrinsic_cv': np.asarray(camera['camera_from_world_cv'], dtype=np.float64),
            'cam2world_gl': np.asarray(camera['world_from_camera_gl'], dtype=np.float64),
        }
        if 'depth_m' in camera:
            # Reference get_depth(): millimetres, float64, alpha-masked (alpha=255 here).
            observation['depth'] = np.asarray(camera['depth_m'], dtype=np.float64) * 1000.0
        frame['observation'][native_name] = observation
    return frame


def validate_native(path, samples, report, instruction, require_success=True):
    """Read back a merged native HDF5 against the recorded sample observations.

    samples is the ordered list of v3 observations cached as pkl rows (camera
    ticks plus the terminal tick). State rows supervise the next sample's
    measured state, exactly like the original collect_data.py pipeline.
    """
    errors, summary = [], {'path': str(Path(path).absolute()), 'valid': False}
    try:
        rows = len(samples) - 1
        if rows < 1:
            raise ValueError('At least one state/action pair is required')
        ticks = [int(obs['tick']) for obs in samples]
        if ticks != sorted(set(ticks)):
            raise ValueError('Sample ticks must be strictly increasing')
        with h5py.File(path, 'r') as source:
            def require(condition, message):
                if not condition:
                    raise ValueError(message)
            require(source['data_format_version'].asstr()[()] == 'v1.0', 'Native format must be v1.0')
            require(json.loads(source['instructions'].asstr()[()]) == [instruction], 'Native instructions mismatch')
            require(source['additional_info/frequency'][()] == dataset.CAMERA_HZ, 'Native frequency must be 10 Hz')
            require(source.attrs['embodiment'] == 'single_ur5_suction' and
                    source.attrs['ee_semantics'] == 'binary_vacuum' and
                    source.attrs['action_alignment'] == 'next_sample_measured_state', 'Native semantics mismatch')
            require(source.attrs['variant'] == report['variant'] and source.attrs['seed'] == report['seed'],
                    'Native episode identity mismatch')
            if require_success:
                require(bool(report.get('success')) and bool(report.get('done')) and
                        report.get('audit', {}).get('passed') is True, 'Native report not a passed success')
            else:
                require(bool(report.get('done')), 'Native report not terminal')
            for group, offset in (('state', 0), ('action', 1)):
                require(set(source[group]) == set(STATE_FIELDS), 'Native single-arm fields mismatch')
                for native_name, (raw_name, width) in STATE_FIELDS.items():
                    expected = np.stack([np.asarray(samples[offset + row][raw_name], np.float32).reshape(width)
                                         for row in range(rows)])
                    actual = source[f'{group}/{native_name}']
                    require(actual.shape == (rows, width) and actual.dtype == np.float32,
                            f'Bad native shape/dtype: {group}/{native_name}')
                    require(np.array_equal(actual[:], expected), f'Native sample mismatch: {group}/{native_name}')
            present = [name for name in NATIVE_VISION if name in samples[0]['cameras']]
            expected_vision = {NATIVE_VISION[name] for name in present}
            require(set(REQUIRED_VISION) <= expected_vision, 'Native head/wrist cameras required')
            require(set(source['vision']) == expected_vision, 'Native vision set differs from recorded samples')
            for name in present:
                vision = NATIVE_VISION[name]
                camera = source[f'vision/{vision}']
                shape = tuple(int(v) for v in camera['shape'][:])
                require(shape == samples[0]['cameras'][name]['rgb'].shape, 'Native RGB shape mismatch')
                require(camera['colors'].shape == (rows,) and camera['colors'].dtype.kind == 'S',
                        'Native colors must be fixed-width encoded byte rows')
                has_depth = 'depths' in camera
                require(has_depth == ('depth_m' in samples[0]['cameras'][name]),
                        f'Native depth presence differs from samples: {name}')
                # Row-at-a-time reads turn a multi-GB NAS file into thousands of
                # random round trips; block reads keep the same checks sequential.
                for start in range(0, rows, 64):
                    stop = min(start + 64, rows)
                    colors = camera['colors'][start:stop]
                    depths = camera['depths'][start:stop] if has_depth else None
                    intrinsics = camera['intrinsic_matrix'][start:stop]
                    extrinsics = camera['extrinsics_matrix'][start:stop]
                    for offset, row in enumerate(range(start, stop)):
                        decoded = decode_image_bit(colors[offset])
                        reference = samples[row]['cameras'][name]['rgb']
                        require(decoded.shape == shape and decoded.dtype == np.uint8, 'Native JPEG readback failed')
                        error = np.abs(decoded.astype(np.float32) - reference.astype(np.float32)).mean()
                        require(error <= 3., f'Native JPEG content differs: {name} row {row} MAE={error}')
                        if has_depth:
                            expected_depth = np.asarray(samples[row]['cameras'][name]['depth_m'], np.float64) * 1000.
                            require(np.allclose(depths[offset], expected_depth, atol=1e-3),
                                    f'Native depth mismatch: {name} row {row}')
                        require(np.array_equal(intrinsics[offset],
                                               np.asarray(samples[row]['cameras'][name]['intrinsics'], np.float32)),
                                f'Native intrinsics mismatch: {name} row {row}')
                        require(np.allclose(extrinsics[offset],
                                            samples[row]['cameras'][name]['world_from_camera_gl'], atol=1e-6),
                                f'Native extrinsics mismatch: {name} row {row}')
        summary.update(valid=True, rows=rows, sample_ticks=ticks)
    except Exception as exc:
        errors.append(f'{type(exc).__name__}: {exc}')
    summary['errors'] = errors
    return summary