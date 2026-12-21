"""Offline, official LeRobot v3.0 conversion of audited single-arm native data.

The native writer supervises the NEXT CAMERA-SAMPLE MEASURED STATE, not the
60 Hz drive commands used by the raw-data BC trainer. Sources are read-only.
"""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import multiprocessing
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import sys
import tempfile

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ('T1', 'T2', 'T3', 'T4')
JOINTS = ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
          'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')
CAMERAS = {'head': 'cam_head', 'wrist': 'cam_left_wrist'}
OVERVIEW = {'overview': 'cam_third_view'}


def camera_map(overview=False):
    return {**CAMERAS, **OVERVIEW} if overview else dict(CAMERAS)
FIELDS = {'left_arm_joint_states': 6, 'left_ee_joint_states': 1, 'left_ee_poses': 7}
ALIGNMENT = 'next_sample_measured_state'
SDK_HINT = ('Use a separate Python 3.12 conversion environment with the official '
            'lerobot SDK writing v3.0, plus datasets, av, h5py, numpy and opencv; '
            'no simulation/SAPIEN package is required.')


# Mirrors scripts/collect_pallet_v3.py::_is_physical_failure. A retained RL
# failure must come from task physics; expert/planner/validation artifacts are
# program-side and are never exported.
PHYSICAL_FAILURE_CODES = frozenset({'suction_seal_lost', 'source_stack_displacement'})


def is_physical_failure(report):
    failure = report.get('failure') or {}
    code = failure.get('code')
    if code in PHYSICAL_FAILURE_CODES:
        return True
    return code == 'expert_motion_failed' and 'did not seal' in (failure.get('message') or '')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def text(value):
    return value.decode('utf-8') if isinstance(value, bytes) else str(value)


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def file_sha256(path):
    # Single-stream NFS reads cap around 45 MB/s; concurrent preads reach ~155 MB/s.
    # Chunks are fed to the digest in file order, so the result is unchanged.
    path = str(path)
    size = os.path.getsize(path)
    chunk, workers = 8 * 1024 * 1024, 8
    digest = hashlib.sha256()
    descriptor = os.open(path, os.O_RDONLY)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = deque()
            for offset in range(0, size, chunk):
                pending.append(pool.submit(os.pread, descriptor, min(chunk, size - offset), offset))
                if len(pending) >= workers * 2:
                    digest.update(pending.popleft().result())
            while pending:
                digest.update(pending.popleft().result())
    finally:
        os.close(descriptor)
    return digest.hexdigest()


def checked_path(path):
    """Reject every symlink component, including dangling links and parents."""
    path = Path(os.path.abspath(os.path.expanduser(str(path))))
    for component in (*reversed(path.parents), path):
        require(not component.is_symlink(), f'Symlink paths are forbidden: {component}')
        if component != path and component.exists():
            require(component.is_dir(), f'Parent is not a directory: {component}')
    require(path == path.resolve(), f'Noncanonical path: {path}')
    return path


def output_paths(output_root, task_name, tasks, suffix=''):
    boundary = checked_path(ROOT / 'lerobot_data')
    output_root = checked_path(output_root)
    require(output_root == boundary, f'--output-root must be {boundary}')
    require(bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}', task_name)) and
            task_name not in ('palletizing', 'palletizing_v2', 'v2'),
            'task-name must be a safe new task namespace (not a legacy environment)')
    require(bool(tasks) and len(set(tasks)) == len(tasks) and all(t in VARIANTS for t in tasks),
            'Requested task types must be distinct T1–T4')
    parent = checked_path(boundary / task_name)
    require(not parent.exists() or parent.is_dir(), f'Task parent is not a directory: {parent}')
    destinations = {t: checked_path(parent / (t + suffix)) for t in tasks}
    for destination in destinations.values():
        if destination.exists():
            raise FileExistsError(f'Refusing overwrite of existing output: {destination}')
    return destinations


def official_sdk():
    # Conversion must run in the dedicated Python 3.12 lerobot environment,
    # never inside the simulation interpreter (mission conda requirement).
    if sys.version_info[:2] != (3, 12) and 'lerobot' not in os.environ.get('CONDA_DEFAULT_ENV', ''):
        raise RuntimeError('Use the dedicated conversion environment (lerobot-py312); '
                           f'current interpreter is {sys.version.split()[0]}. {SDK_HINT}')
    # Local SDK reads must never attempt a Hub fallback, upload, or telemetry.
    os.environ.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    try:
        version = importlib.metadata.version('lerobot')
        from lerobot.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset
    except (ImportError, importlib.metadata.PackageNotFoundError, OSError, RuntimeError) as exc:
        raise RuntimeError(f'Official LeRobot SDK unavailable; no conversion performed. {SDK_HINT} ({exc})') from exc
    if CODEBASE_VERSION != 'v3.0':
        raise RuntimeError(f'Official LeRobot {version} writes {CODEBASE_VERSION}, not v3.0; refusing conversion')
    needed = {'repo_id', 'root', 'fps', 'features', 'robot_type', 'use_videos', 'video_backend'}
    if not needed.issubset(inspect.signature(LeRobotDataset.create).parameters):
        raise RuntimeError('Official SDK create API is incompatible; no conversion performed')
    for method in ('add_frame', 'save_episode', 'finalize'):
        if not callable(getattr(LeRobotDataset, method, None)):
            raise RuntimeError(f'Official SDK lacks {method}; no conversion performed')
    return LeRobotDataset, version


def decode_image_bit(buffer):
    # Load ONLY the reference codec; do not import envs, native.py, or a collector.
    if not hasattr(decode_image_bit, '_codec'):
        spec = importlib.util.spec_from_file_location('_pallet_native_image_codec',
                                                     Path(__file__).resolve().parents[1] / 'data/decode_image_bit.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        decode_image_bit._codec = module.decode_image_bit
    return decode_image_bit._codec(buffer)


def read_json(path):
    with checked_path(path).open(encoding='utf-8') as stream:
        value = json.load(stream)
    json_text(value)  # reject NaN/Infinity in provenance and reports
    return value


def success_report(report, variant, seed, failures=False):
    require(isinstance(report, dict) and report.get('variant') == variant and report.get('seed') == seed,
            'Scene/raw report episode identity differs from seed index')
    if failures:
        require(report.get('success') is False and isinstance(report.get('audit'), dict) and
                is_physical_failure(report),
                'Retained failure must be a physical task failure, not a program/expert artifact')
    else:
        require(report.get('success') is True and report.get('done') is True and
                isinstance(report.get('audit'), dict) and report['audit'].get('passed') is True and
                not report.get('failure'), 'Native episode success/report/audit not passed')
    require(type(report.get('count')) is int and 5 <= report['count'] <= 20 and
            type(report.get('tick')) is int and report['tick'] > 0, 'Invalid native report count/tick')


def _numeric(dataset, shape, label, binary=False, pose=False):
    require(dataset.shape == shape and dataset.dtype.kind in 'fiu', f'Invalid shape/dtype: {label}')
    for start in range(0, shape[0], 32):
        values = dataset[start:start + 32].astype(np.float32)
        require(np.isfinite(values).all(), f'Non-finite/overflowing data: {label}')
        if binary:
            require(np.isin(values, (0, 1)).all(), f'Non-binary vacuum: {label}')
        if pose:
            require(np.allclose(np.linalg.norm(values[:, 3:], axis=1), 1., atol=1e-3),
                    f'Invalid wxyz quaternion: {label}')


def inspect_native(path, variant, seed, report, failures=False):
    success_report(report, variant, seed, failures)
    with h5py.File(checked_path(path), 'r') as source:
        require(source['data_format_version'].shape == () and
                source['data_format_version'].asstr()[()] == 'v1.0', 'Native format must be v1.0')
        require(source['instructions'].shape == (), 'Native instructions must be a scalar JSON list')
        instructions = json.loads(source['instructions'].asstr()[()])
        require(isinstance(instructions, list) and bool(instructions) and
                all(isinstance(i, str) and bool(i.strip()) for i in instructions), 'Invalid native instructions')
        require(source['additional_info/frequency'][()] == 10, 'Native frequency must be 10 Hz')
        attrs = {key: text(source.attrs[key]) for key in
                 ('embodiment', 'ee_semantics', 'action_alignment', 'variant',
                  'source_sha256', 'config_sha256', 'raw_sha256', 'raw_path')}
        require(attrs['embodiment'] == 'single_ur5_suction' and attrs['ee_semantics'] == 'binary_vacuum',
                'Native single-arm/vacuum semantics mismatch')
        require(attrs['action_alignment'] == ALIGNMENT, 'Unsupported native action alignment')
        require(attrs['variant'] == variant and source.attrs['seed'] == seed, 'Native episode/seed mismatch')
        for key in ('source_sha256', 'config_sha256', 'raw_sha256'):
            require(bool(re.fullmatch(r'[0-9a-f]{64}', attrs[key])), f'Invalid provenance digest: {key}')
        prefix = 'failed/' if failures else ''
        require(re.fullmatch(rf'_raw(?:_[0-9]{{6}})?/{prefix}{variant}/seed_{seed:010d}/episode\.h5',
                             attrs['raw_path']), 'Noncanonical native raw_path')
        rows = len(source['state/left_arm_joint_states'])
        require(rows > 0, 'Empty native episode')
        require(rows == (report['tick'] + 5) // 6, 'Native sample count differs from terminal report tick')
        for group in ('state', 'action'):
            require(set(source[group]) == set(FIELDS), 'Native fields must be single-arm only')
            for key, width in FIELDS.items():
                _numeric(source[f'{group}/{key}'], (rows, width), f'{group}/{key}',
                         binary=key == 'left_ee_joint_states', pose=key == 'left_ee_poses')
                for start in range(0, rows - 1, 32):
                    end = min(start + 32, rows - 1)
                    require(np.array_equal(source[f'action/{key}'][start:end],
                                           source[f'state/{key}'][start + 1:end + 1]),
                            f'Native next-sample alignment mismatch: {key}')
        allowed_vision = set(CAMERAS.values()) | {'cam_third_view'}
        require(set(CAMERAS.values()) <= set(source['vision']) <= allowed_vision,
                'Native head/wrist cameras required; only optional cam_third_view may be extra')
        present = dict(CAMERAS)
        if 'cam_third_view' in source['vision']:
            present.update(OVERVIEW)
        sizes = {}
        has_depth = True
        for name, native in present.items():
            camera = source[f'vision/{native}']
            shape = tuple(int(v) for v in camera['shape'][:])
            require(len(shape) == 3 and shape[2] == 3 and min(shape) > 0, 'Invalid native HWC camera shape')
            require(camera['colors'].shape == (rows,) and camera['colors'].dtype.kind == 'S',
                    'Native colors must be fixed-length JPEG byte rows')
            sizes[name] = shape
            _numeric(camera['intrinsic_matrix'], (rows, 3, 3), f'{name}/intrinsic_matrix')
            _numeric(camera['extrinsics_matrix'], (rows, 4, 4), f'{name}/extrinsics_matrix')
            depth_present = 'depths' in camera
            has_depth = has_depth and depth_present
            depths = camera['depths'] if depth_present else None
            if depth_present:
                require(depths.shape == (rows, *shape[:2]) and depths.dtype.kind in 'fiu',
                        f'Invalid shape/dtype: {name}/depths')
            # Depths are ~98% of the file. One block pass covers the numeric-domain
            # check and every per-row check; the previous form read depths twice in
            # full and paid one NFS round trip per row for colors/calibration.
            for start in range(0, rows, BLOCK_ROWS):
                stop = min(start + BLOCK_ROWS, rows)
                colors = camera['colors'][start:stop]
                depth_block = depths[start:stop] if depth_present else None
                k_block = camera['intrinsic_matrix'][start:stop]
                world_block = camera['extrinsics_matrix'][start:stop]
                if depth_present:
                    require(np.isfinite(depth_block.astype(np.float32)).all(),
                            f'Non-finite/overflowing data: {name}/depths')
                for offset in range(stop - start):
                    image = decode_image_bit(colors[offset])
                    require(image.shape == shape and image.dtype == np.uint8, 'Native JPEG decode shape/type mismatch')
                    k, world = k_block[offset], world_block[offset]
                    if depth_present:
                        require((depth_block[offset] >= 0).all(), 'Negative depth in native data')
                    require(k[0, 0] > 0 and k[1, 1] > 0 and np.allclose(k[2], [0, 0, 1]), 'Invalid camera intrinsics')
                    require(np.allclose(world[3], [0, 0, 0, 1], atol=1e-5) and
                            np.allclose(world[:3, :3].T @ world[:3, :3], np.eye(3), atol=1e-4) and
                            np.isclose(np.linalg.det(world[:3, :3]), 1., atol=1e-4), 'Invalid world_from_camera_gl')
    return {'path': str(path), 'seed': seed, 'frames': rows, 'instructions': instructions,
            'sizes': sizes, 'depth': has_depth, 'overview': 'overview' in present,
            'attributes': attrs, 'report': report}


def audit_raw(record, input_root, manifests, failures=False):
    """Optional raw audit: native-only deliveries remain independently readable.

    raw_path is relative to the delivery root and starts with the raw
    namespace directory (_raw, _raw_000001, ...), so episodes collected
    under different source fingerprints can coexist in one delivery.
    """
    variant, seed = record['attributes']['variant'], record['seed']
    rel = record['attributes']['raw_path']
    namespace = rel.split('/')[0]
    raw_path = checked_path(input_root / rel)
    if namespace not in manifests:
        manifest_path = checked_path(input_root / namespace / 'manifest.json')
        manifests[namespace] = read_json(manifest_path) if manifest_path.exists() else None
    manifest = manifests[namespace]
    if manifest is None:
        record['raw_audit'] = {'verified': False, 'reason': 'Native-only delivery; raw files not supplied'}
        return
    require(manifest.get('schema') == 'robotwin_pallet_episode_v3', 'Raw manifest schema mismatch')
    entries = manifest.get('failures' if failures else 'successes', [])
    matches = [r for r in entries if r.get('variant') == variant and r.get('seed') == seed]
    if failures:
        require(len(matches) == 1 and matches[0].get('retained') is True and
                matches[0].get('success') is False and
                matches[0].get('path') == f'failed/{variant}/seed_{seed:010d}',
                'Raw episode is not a unique retained manifest failure')
    else:
        require(len(matches) == 1 and matches[0].get('valid') is True and
                matches[0].get('path') == f'{variant}/seed_{seed:010d}/episode.h5',
                'Raw episode is not a unique manifest success')
    raw_digest = file_sha256(raw_path)
    require(raw_digest == record['attributes']['raw_sha256'], 'Raw provenance SHA256 mismatch')
    with h5py.File(raw_path, 'r') as raw, h5py.File(record['path'], 'r') as native:
        require(text(raw.attrs['schema']) == 'robotwin_pallet_episode_v3' and bool(raw.attrs['finalized']) and
                bool(raw.attrs['success']) is (not failures), 'Raw schema/finalized/success mismatch')
        require(raw.attrs['control_hz'] == 60 and raw.attrs['camera_hz'] == 10 and raw.attrs['camera_stride'] == 6,
                'Raw frequency mismatch')
        require(text(raw.attrs['action_semantics']) == 'absolute_qtarget_rad_6_binary_vacuum_1',
                'Raw command action semantics mismatch')
        require(text(raw.attrs['variant']) == variant and raw.attrs['seed'] == seed, 'Raw identity mismatch')
        require(json.loads(text(raw.attrs['joint_order'])) == list(JOINTS), 'Raw joint order mismatch')
        require(text(raw.attrs['tcp_quaternion']) == 'wxyz' and
                text(raw.attrs['camera_convention']) == 'OpenGL_RUB_to_OpenCV_RDF', 'Raw coordinate conventions mismatch')
        report = json.loads(text(raw.attrs['report_json']))
        success_report(report, variant, seed, failures)
        require(report == record['report'], 'Scene report differs from raw audit report')
        require(record['instructions'] == [text(raw.attrs['instruction'])], 'Native/raw instruction mismatch')
        config = json.loads(text(raw.attrs['config_json']))
        provenance = json.loads(text(raw.attrs['source_json']))
        require(bool(provenance['files']) and hashlib.sha256(json_text(provenance['files']).encode()).hexdigest() ==
                provenance['sha256'], 'Raw embedded source provenance mismatch')
        for key, digest in (('source_sha256', provenance['sha256']),
                            ('config_sha256', hashlib.sha256(json_text(config).encode()).hexdigest())):
            require(text(raw.attrs[key]) == record['attributes'][key] == digest,
                    f'Native/raw provenance mismatch: {key}')
        require(manifest.get('config_sha256') == record['attributes']['config_sha256'] or
                manifest.get('config_sha256_by_variant', {}).get(variant) == record['attributes']['config_sha256'],
                'Native/manifest provenance mismatch: config_sha256')
        count = len(raw['actions'])
        require(count > 0 and raw['actions'].shape == (count, 7) and report['tick'] == count and
                raw['terminal/tick'][()] == count, 'Raw terminal/frame count mismatch')
        ticks = np.arange(0, count, 6)
        require(len(ticks) == record['frames'], 'Native/raw camera frame count mismatch')
        for raw_field, native_field in (('qpos', 'left_arm_joint_states'), ('vacuum', 'left_ee_joint_states'),
                                        ('tcp_pose', 'left_ee_poses')):
            states = np.concatenate([raw[f'observations/{raw_field}'][ticks],
                                     raw[f'terminal/{raw_field}'][()][None]], axis=0)
            for group, offset in (('state', 0), ('action', 1)):
                require(np.array_equal(native[f'{group}/{native_field}'][:], states[offset:offset + len(ticks)]),
                        f'Native supervision differs from raw measured samples: {group}/{native_field}')
        for name, native_name in CAMERAS.items():
            camera, expected = native[f'vision/{native_name}'], raw[f'cameras/{name}']
            require(np.array_equal(expected['source_tick'][:], ticks), 'Raw camera sampling ticks mismatch')
            keys = [('intrinsic_matrix', 'intrinsics'),
                    ('extrinsics_matrix', 'world_from_camera_gl')]
            if 'depths' in camera and 'depth_m' in expected:
                keys.insert(0, ('depths', 'depth_m'))
            # One h5py row read is one NFS round trip; block reads cut the trip
            # count 16x while comparing exactly the same values.
            for start in range(0, len(ticks), 16):
                stop = min(start + 16, len(ticks))
                source_block = {key: expected[raw_key][start:stop] for key, raw_key in keys}
                native_block = {key: camera[key][start:stop] for key, _ in keys}
                for row in range(start, stop):
                    for key, _ in keys:
                        reference = source_block[key][row - start]
                        if key == 'depths':
                            reference = reference.astype(np.float64) * 1000.
                        actual = native_block[key][row - start]
                        require(np.array_equal(actual, reference.astype(actual.dtype)),
                                f'Native/raw depth or calibration differs: {name}/{key}')
    record['raw_audit'] = {'verified': True, 'path': str(raw_path), 'sha256': raw_digest,
                           'sample_ticks': ticks.tolist(), 'terminal_tick': count,
                           'action_semantics': 'absolute_qtarget_rad_6_binary_vacuum_1'}


def variant_config_digest(record, input_root, variant):
    """Config provenance restricted to the keys this variant actually reads.

    Buffer pallets are built only for T2 (task.py), so relocating them leaves
    every other variant's scene and samples bit-identical.
    """
    with h5py.File(checked_path(input_root / record['attributes']['raw_path']), 'r') as raw:
        config = json.loads(text(raw.attrs['config_json']))
    if variant != 'T2':
        scene = dict(config.get('scene', {}))
        for key in ('buffer_a_center', 'buffer_b_center'):
            scene.pop(key, None)
        config = dict(config, scene=scene)
    return hashlib.sha256(json_text(config).encode()).hexdigest()


PARALLEL_HASH_MIN_BYTES = 512 * 1024 * 1024


def hash_paths(paths, workers=6):
    """file_sha256 over many files, concurrently.

    Each file already hashes at ~320 MB/s with 8 pread threads, but a serial
    comprehension leaves the NFS mount idle between files. Spawn keeps children
    free of the parent's SDK/torch state. Digests are identical either way.
    A spawn child re-imports the whole SDK, so a metadata-only set stays serial:
    startup would cost orders of magnitude more than hashing a few kilobytes.
    """
    paths = [str(p) for p in paths]
    total = sum(Path(p).stat().st_size for p in paths)
    if len(paths) < 2 or total < PARALLEL_HASH_MIN_BYTES:
        return {p: file_sha256(p) for p in paths}
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=min(workers, len(paths)), mp_context=context) as pool:
        return dict(zip(paths, pool.map(file_sha256, paths)))


def _stage_episode(scratch, native_path, input_root):
    """Copy one native/raw pair (and its namespace manifest) onto local disk."""
    with h5py.File(native_path, 'r') as source:
        rel = text(source.attrs['raw_path'])
    local_native = scratch / 'native.hdf5'
    shutil.copyfile(native_path, local_native)
    original_raw = input_root / rel
    if not original_raw.is_file():
        return local_native, None, None
    namespace = rel.split('/')[0]
    local_raw = scratch / rel
    local_raw.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(original_raw, local_raw)
    manifest = input_root / namespace / 'manifest.json'
    if manifest.exists():
        local_manifest = scratch / namespace / 'manifest.json'
        local_manifest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(manifest, local_manifest)
    return local_native, local_raw, original_raw


def _inspect_one(payload):
    path, variant, seed, entry, input_root = payload[:5]
    # A spawn child re-imports this file from disk, so it must keep accepting the
    # 5-tuples that an already-running older parent builds.
    failures = payload[5] if len(payload) > 5 else False
    stage_audit = payload[6] if len(payload) > 6 else None
    native_path, root = Path(path), Path(input_root)
    if stage_audit is None:
        record = inspect_native(native_path, variant, seed, entry, failures)
        audit_raw(record, root, {}, failures)
        # Hash here, while this episode is still warm in page cache. A separate
        # global hash pass after all audits re-reads every byte cold, which on this
        # mount costs more than the audit itself. Same digests, same coverage.
        watched = [native_path]
        if record['raw_audit'].get('verified'):
            watched.append(Path(record['raw_audit']['path']))
        record['file_hashes'] = {str(p): file_sha256(p) for p in watched}
        return record
    # The audit reads native three times and raw twice, and the page cache cannot
    # hold them across concurrent children, so all five passes cross NFS. Copying
    # the pair once is two large sequential passes instead, and every check then
    # runs against memory. Copies are byte-exact, so digests are unchanged.
    scratch = Path(tempfile.mkdtemp(prefix='pallet-audit-', dir=stage_audit))
    try:
        local_native, local_raw, original_raw = _stage_episode(scratch, native_path, root)
        record = inspect_native(local_native, variant, seed, entry, failures)
        audit_raw(record, scratch, {}, failures)
        record['path'] = str(native_path)
        hashes = {str(native_path): file_sha256(local_native)}
        if record['raw_audit'].get('verified'):
            record['raw_audit']['path'] = str(original_raw)
            hashes[str(original_raw)] = file_sha256(local_raw)
        record['file_hashes'] = hashes
        return record
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def inspect_records(selected, variant, scene, input_root, failures=False, stage_audit=None, audit_workers=6):
    # Inspection and the raw audit are both per-episode and both read the whole
    # episode; a single h5py stream tops out near 65 MB/s on this NFS mount, so
    # they run together in separate processes. Spawn keeps the child free of the
    # parent's SDK/torch state. Every check still runs on every episode.
    payloads = [(str(p), variant, seed, scene[f'episode_{i}'], str(input_root), failures, stage_audit)
                for i, p, seed in selected]
    if len(payloads) < 2:
        return [_inspect_one(payload) for payload in payloads]
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=min(audit_workers, len(payloads)), mp_context=context) as pool:
        return list(pool.map(_inspect_one, payloads))


def scan_native(input_root, variant, limit=0, failures=False, stage_audit=None, audit_workers=6):
    base = checked_path(input_root / variant)
    data = checked_path(base / 'data')
    require(data.is_dir(), f'Native data directory missing: {data}')
    paths = sorted(data.glob('*.hdf5'))
    require(bool(paths), f'No native episodes for {variant}')
    require(all(re.fullmatch(rf'episode_{i:07d}(_failed)?\.hdf5', p.name)
                for i, p in enumerate(paths)),
            'Native episode filenames must be contiguous canonical indices')
    seed_path, scene_path = checked_path(base / 'seed.txt'), checked_path(base / 'scene_info.json')
    tokens = seed_path.read_text(encoding='utf-8').split()
    require(all(re.fullmatch(r'0|[1-9][0-9]*', t) for t in tokens), 'Invalid seed list')
    seeds = [int(t) for t in tokens]
    require(len(seeds) == len(paths) and len(set(seeds)) == len(seeds) and
            all(0 <= s < 2**31 for s in seeds), 'Native seed count/uniqueness mismatch')
    scene = read_json(scene_path)
    require(isinstance(scene, dict) and set(scene) == {f'episode_{i}' for i in range(len(paths))},
            'scene_info must index the exact native episode IDs')
    # Successes feed BC/pi0.5; retained physical failures are a separate RL export.
    selected = [(i, p, seed) for i, (p, seed) in enumerate(zip(paths, seeds))
                if p.stem.endswith('_failed') == failures]
    if limit:
        selected = selected[:limit]
    require(bool(selected), f'No {"failed" if failures else "successful"} native episodes for {variant}')
    records = inspect_records(selected, variant, scene, input_root, failures, stage_audit, audit_workers)
    for record in records:
        require(record['sizes'] == records[0]['sizes'], 'Mixed RGB dimensions within task type')
        require(record['depth'] == records[0]['depth'], 'Mixed depth presence within task type')
        require(record['overview'] == records[0]['overview'], 'Mixed overview presence within task type')
    if len({r['attributes']['config_sha256'] for r in records}) > 1:
        require(all((input_root / r['attributes']['raw_path']).exists() for r in records) and
                len({variant_config_digest(r, input_root, variant) for r in records}) == 1,
                'Mixed native config provenance within task type: config_sha256')
    # Episode digests come from the audit children while the bytes are still
    # cached; only metadata and natives the children did not cover are read here.
    hashes = {}
    for record in records:
        hashes.update(record.pop('file_hashes', {}))
    # Only the exported subset is watched: a failures export must not hash the
    # successes (and vice versa), which are irrelevant to this dataset.
    native_watch = [p for _, p, _ in selected]
    watched = [seed_path, scene_path, *(p for p in native_watch if str(p) not in hashes)]
    namespaces = {r['attributes']['raw_path'].split('/')[0] for r in records}
    watched += [input_root / ns / 'manifest.json' for ns in sorted(namespaces)
                if (input_root / ns / 'manifest.json').exists()]
    hashes.update(hash_paths(watched, workers=4))
    return records, hashes


def make_features(sizes, image_dtype='video', depth=True, cameras=None):
    names = [*JOINTS, 'vacuum']
    features = {'observation.state': {'dtype': 'float32', 'shape': (7,), 'names': names},
                'action': {'dtype': 'float32', 'shape': (7,), 'names': names},
                'observation.tcp_pose': {'dtype': 'float32', 'shape': (7,), 'names': ['x', 'y', 'z', 'qw', 'qx', 'qy', 'qz']},
                'action.tcp_pose': {'dtype': 'float32', 'shape': (7,), 'names': ['x', 'y', 'z', 'qw', 'qx', 'qy', 'qz']}}
    for name in (cameras or CAMERAS):
        height, width, channels = sizes[name]
        features[f'observation.images.{name}'] = {'dtype': image_dtype, 'shape': (height, width, channels),
                                                 'names': ['height', 'width', 'channels']}
        if not depth:
            continue
        # Official SDK's numeric Sequence features are 1-D. Flatten without
        # discarding elements; original shape, units and order live in the report.
        for key, size in (('depth_mm', height * width), ('intrinsics', 9), ('world_from_camera_gl', 16)):
            feature = f'observation.depth_mm.{name}' if key == 'depth_mm' else f'observation.camera.{name}.{key}'
            features[feature] = {'dtype': 'float32', 'shape': (size,), 'names': None}
    return features


BLOCK_ROWS = 32


def read_block(source, start, stop, depth=True, cameras=None):
    block = {}
    for group in ('state', 'action'):
        for field in FIELDS:
            block[(group, field)] = source[f'{group}/{field}'][start:stop]
    keys = ('colors', 'depths', 'intrinsic_matrix', 'extrinsics_matrix') if depth else ('colors',)
    for name, native in (cameras or CAMERAS).items():
        camera = source[f'vision/{native}']
        for key in keys:
            block[(name, key)] = camera[key][start:stop]
    return block


def frame_from_block(block, offset, instruction, cameras=None):
    result = {'task': instruction}
    for group, feature in (('state', 'observation.state'), ('action', 'action')):
        result[feature] = np.concatenate([block[(group, 'left_arm_joint_states')][offset],
                                          block[(group, 'left_ee_joint_states')][offset]]).astype(np.float32)
        result['observation.tcp_pose' if group == 'state' else 'action.tcp_pose'] = \
            block[(group, 'left_ee_poses')][offset].astype(np.float32)
    for name in (cameras or CAMERAS):
        result[f'observation.images.{name}'] = decode_image_bit(block[(name, 'colors')][offset])
        if (name, 'depths') not in block:
            continue
        result[f'observation.depth_mm.{name}'] = block[(name, 'depths')][offset].astype(np.float32).reshape(-1)
        for old, new in (('intrinsic_matrix', 'intrinsics'), ('extrinsics_matrix', 'world_from_camera_gl')):
            result[f'observation.camera.{name}.{new}'] = block[(name, old)][offset].astype(np.float32).reshape(-1)
    return result


def frame_at(source, row, instruction, depth=True, cameras=None):
    return frame_from_block(read_block(source, row, row + 1, depth, cameras), 0, instruction, cameras)


def iter_frames(source, rows, instruction, depth=True, cameras=None):
    # Row-at-a-time h5py reads are one NFS round trip each; block reads keep
    # every emitted value identical while cutting the trip count.
    for start in range(0, rows, BLOCK_ROWS):
        block = read_block(source, start, min(start + BLOCK_ROWS, rows), depth, cameras)
        for offset in range(block[('state', 'left_arm_joint_states')].shape[0]):
            yield frame_from_block(block, offset, instruction, cameras)


def as_numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)


def verify_readback(dataset_type, destination, repo_id, features, records, depth=True, cameras=None):
    info = read_json(destination / 'meta/info.json')
    require(info.get('codebase_version') == 'v3.0' and info.get('fps') == 10, 'SDK output must be v3.0 at 10 Hz')
    for key, expected in features.items():
        actual = info.get('features', {}).get(key, {})
        require(actual.get('dtype') == expected['dtype'] and tuple(actual.get('shape', ())) == expected['shape'] and
                actual.get('names') == expected['names'], f'SDK feature schema mismatch: {key}')
    restored = dataset_type(repo_id=repo_id, root=destination, video_backend='pyav')
    total = sum(r['frames'] for r in records)
    require(len(restored) == total and restored.meta.total_frames == total and
            restored.meta.total_episodes == len(records), 'Official reader episode/frame count mismatch')
    offset, rgb_probes = 0, 0
    for episode, record in enumerate(records):
        with h5py.File(record['path'], 'r') as source:
            # Probe both cameras and all numeric features at each episode's
            # first/last sample, without repeatedly decoding entire long videos.
            probes = sorted({0, record['frames'] - 1})
            for row in probes:
                actual, expected = restored[offset + row], frame_at(source, row, record['instructions'][0], depth, cameras)
                require(int(as_numpy(actual['episode_index']).item()) == episode and
                        int(as_numpy(actual['frame_index']).item()) == row and
                        np.isclose(float(as_numpy(actual['timestamp']).item()), row / 10, atol=1e-4) and
                        actual['task'] == expected['task'], 'Official reader episode/index/time/instruction mismatch')
                for key, feature in features.items():
                    require(key in actual, f'SDK omitted necessary feature: {key}')
                    value, reference = as_numpy(actual[key]), expected[key]
                    if feature['dtype'] in ('video', 'image'):
                        reference = reference.transpose(2, 0, 1)
                        require(value.shape == reference.shape and np.isfinite(value).all(), f'RGB decode mismatch: {key}')
                        if np.issubdtype(value.dtype, np.floating):
                            require(value.min() >= 0 and value.max() <= 1.001, f'RGB range mismatch: {key}')
                            value = value * 255.
                        error = np.abs(value.astype(np.float32) - reference.astype(np.float32)).mean()
                        require(error <= (12. if feature['dtype'] == 'video' else .01), f'RGB content differs: {key} MAE={error}')
                        rgb_probes += 1
                    else:
                        require(value.shape == reference.shape and np.array_equal(value, reference),
                                f'Official numeric readback mismatch: {key}')
        offset += record['frames']
    return {'official_reader': True, 'video_backend': 'pyav', 'episodes': len(records),
            'frames': total, 'rgb_probes': rgb_probes, 'numeric_probes': 'first_and_last_per_episode'}


def write_report(path, report):
    path = checked_path(path)
    temporary = path.with_name(path.name + f'.tmp-{os.getpid()}')
    try:
        with temporary.open('x', encoding='utf-8') as stream:
            stream.write(json_text(report) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def convert(input_root=None, output_root=None, tasks=VARIANTS, task_name='palletizing_v3', *, images=False,
            depth=True, overview=False, preview=0, failures=False, stage_root=None, reuse_audit=None,
            stage_audit=None, audit_workers=6):
    input_root = checked_path(input_root if input_root is not None else ROOT / 'data/palletizing_v3')
    output_root = output_root if output_root is not None else ROOT / 'lerobot_data'
    require(not preview or len(tasks) == 1, 'Preview converts a single task type')
    suffix = '_failed' if failures else ('_preview' if preview else '')
    destinations = output_paths(output_root, task_name, tasks, suffix)
    dataset_type, version = official_sdk()
    # Validate every requested variant before creating any output directory.
    if reuse_audit:
        previous = read_json(Path(reuse_audit))
        require(previous.get('complete') is False and previous.get('failure_export', False) is failures and
                len(tasks) == 1 and previous.get('task_type') == tasks[0] and
                not previous.get('preview_episodes'),
                'Reuse source must be an incomplete, non-preview conversion of this same task and export kind')
        sources = {tasks[0]: (previous['episodes'], previous['source_sha256'])}
    else:
        sources = {variant: scan_native(input_root, variant, preview, failures, stage_audit, audit_workers)
                   for variant in tasks}
    results = {}
    for variant in tasks:
        records, hashes = sources[variant]
        # Depth-less native (collected with --no-depth) exports RGB-only even when
        # depth was requested; the report records the downgrade explicitly.
        export_depth = depth and records[0]['depth']
        export_overview = overview and records[0]['overview']
        require(not overview or export_overview,
                'Overview requested but native delivery has no cam_third_view; recollect with --overview')
        cameras = camera_map(export_overview)
        final = checked_path(destinations[variant])
        if final.exists():
            raise FileExistsError(f'Refusing overwrite: {final}')
        if stage_root is not None:
            # The SDK writes one PNG per frame per camera under root/images and
            # removes them at save_episode. On this NFS mount a create+fsync costs
            # ~175 ms and a remove ~133 ms, which dominates the whole export; a
            # local root makes those ~0.04 ms. The finished tree is copied back.
            destination = checked_path(Path(stage_root) / f'{task_name}_{variant}{suffix}')
            require(not destination.exists(), f'Refusing overwrite of staging directory: {destination}')
        else:
            destination = final
        checked_path(destination.parent).mkdir(parents=True, exist_ok=True)
        features = make_features(records[0]['sizes'], 'image' if images else 'video', export_depth, cameras)
        repo_id = f'local/{task_name}_{variant}{suffix}'
        report = {'schema': 'robotwin_native_to_lerobot_v3', 'complete': False,
                  'preview_episodes': preview, 'failure_export': failures,
                  'failure_policy': ('retained physical task failures only; program/expert artifacts rejected'
                                     if failures else 'successes only; retained RL failures exported separately'),
                  'task_name': task_name, 'task_type': variant, 'official_sdk': version,
                  'repo_id': repo_id, 'root': str(final), 'codebase_version': 'v3.0',
                  'fps': 10, 'robot_type': 'ur5_suction', 'push_to_hub': False,
                  'depth_exported': export_depth, 'depth_requested': depth,
                  'native_depth_present': records[0]['depth'],
                  'overview_exported': export_overview, 'overview_requested': overview,
                  'native_overview_present': records[0]['overview'],
                  'export_scope': (('RGB + state/action + tcp_pose only; depth and camera calibration stay in the '
                                    'audited native hdf5 (pi0.5 consumes no depth)') if not export_depth else
                                   'RGB + depth_mm + camera calibration + state/action + tcp_pose')
                                  + (' + overview (cam_third_view)' if export_overview else ''),
                  'action_alignment': records[0]['attributes']['action_alignment'],
                  'action_semantics': '6 measured joint positions (rad) + binary vacuum at next native sample',
                  'not_policy_drive_commands': True,
                  'raw_bc_difference': 'Raw BC uses 60 Hz absolute drive commands; this dataset retains native next-sample measured-state supervision.',
                  'sampling': 'One output frame per native state/action row; terminal state is the last action, not an extra observation.',
                  'instruction_selection': 'first instruction; complete original lists retained in episodes',
                  'array_layout': {'order': 'C/row-major, flattened numeric SDK sequences',
                                   'depth_mm': {k: list(v[:2]) for k, v in records[0]['sizes'].items()},
                                   'intrinsics': [3, 3], 'world_from_camera_gl': [4, 4],
                                   'tcp_pose': 'xyz + wxyz', 'depth_unit': 'millimetres',
                                   'extrinsics': 'world_from_camera_gl (OpenGL RUB, not OpenCV world-to-camera)'},
                  'source_sha256': hashes, 'episodes': records}
        converted = dataset_type.create(repo_id=repo_id, root=destination, fps=10, robot_type='ur5_suction',
                                        features=features, use_videos=not images, video_backend='pyav')
        try:
            write_report(destination / 'conversion.json', report)
            require(converted.meta.info.get('codebase_version') == 'v3.0', 'SDK created non-v3.0 data; refusing success')
            for index, record in enumerate(records):
                with h5py.File(record['path'], 'r') as source:
                    for frame in iter_frames(source, record['frames'], record['instructions'][0], export_depth, cameras):
                        converted.add_frame(frame)
                converted.save_episode()
                print(f'{variant} saved {index + 1}/{len(records)} episodes '
                      f'({record["frames"]} frames, seed {record["seed"]})', flush=True)
            converted.finalize()
            report['readback'] = verify_readback(dataset_type, destination, repo_id, features, records, export_depth, cameras)
            watched = {p: checked_path(p) for p in hashes}
            digests = hash_paths(watched.values())
            require(hashes == {p: digests[str(w)] for p, w in watched.items()},
                    'Native/raw inputs changed during conversion')
            if stage_root is not None:
                partial = final.with_name(final.name + f'.partial-{os.getpid()}')
                require(not partial.exists(), f'Refusing overwrite: {partial}')
                final.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(destination, partial)
                # Re-verify against the delivered copy, not the staging copy.
                report['readback'] = verify_readback(dataset_type, partial, repo_id, features, records, export_depth, cameras)
                os.rename(partial, final)
                shutil.rmtree(destination)
                report['staged_root'] = str(destination)
                destination = final
            report['complete'] = True
            write_report(destination / 'conversion.json', report)
            results[variant] = {'root': str(destination), **report['readback']}
        except Exception as exc:
            report['error'] = f'{type(exc).__name__}: {exc}'
            write_report(destination / 'conversion.json', report)
            raise RuntimeError(f'{variant} conversion NOT accepted: {exc}. Source files preserved; partial output retained, never overwritten.') from exc
    return {'complete': True, 'codebase_version': 'v3.0', 'push_to_hub': False, 'tasks': results}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Convert audited native RoboTwin single-arm trajectories with the official LeRobot v3.0 SDK (offline)')
    parser.add_argument('--input', '--data', dest='input', default=str(ROOT / 'data/palletizing_v3'), help='Native delivery root, NOT the raw collection root')
    parser.add_argument('--task', choices=(*VARIANTS, 'all'), default='all')
    parser.add_argument('--task-name', default='palletizing_v3')
    parser.add_argument('--output-root', default=str(ROOT / 'lerobot_data'))
    parser.add_argument('--images', action='store_true', help='Use official lossless image features instead of video features')
    parser.add_argument('--no-depth', action='store_true',
                        help='Export RGB + state/action + tcp_pose only (pi0.5 consumes no depth); native hdf5 keeps depth')
    parser.add_argument('--overview', action='store_true',
                        help='Also export the overview camera (native cam_third_view) as observation.images.overview; '
                             'requires native collected with --overview. Default off keeps the pi0.5 head/wrist schema')
    parser.add_argument('--preview', type=int, default=0, metavar='N',
                        help='Audit and convert only the first N successes into <variant>_preview, for early inspection')
    parser.add_argument('--failures', action='store_true',
                        help='Audit and convert retained physical-failure episodes (_failed) into <task_name>/<T>_failed')
    parser.add_argument('--stage-root', default=None, metavar='DIR',
                        help='Build the dataset on a local filesystem (e.g. /dev/shm/...) then copy the finished tree to --output-root')
    parser.add_argument('--stage-audit', default=None, metavar='DIR',
                        help='Copy each native/raw pair to this local directory before auditing it (2 NFS passes instead of 5)')
    parser.add_argument('--audit-workers', type=int, default=6,
                        help='Concurrent audit children; bound this so staged episodes fit in the local filesystem')
    parser.add_argument('--reuse-audit', default=None, metavar='CONVERSION_JSON',
                        help='Skip re-auditing by reusing the episodes/hashes of an incomplete conversion.json (single task only)')
    parser.add_argument('--probe-sdk', action='store_true', help='Check the real official SDK; do not create a dataset')
    args = parser.parse_args(argv)
    try:
        if args.probe_sdk:
            _, version = official_sdk()
            result = {'official_sdk': version, 'codebase_version': 'v3.0', 'conversion_performed': False}
        else:
            result = convert(args.input, args.output_root, VARIANTS if args.task == 'all' else (args.task,),
                             args.task_name, images=args.images, depth=not args.no_depth, overview=args.overview,
                             preview=args.preview,
                             failures=args.failures, stage_root=args.stage_root, reuse_audit=args.reuse_audit,
                             stage_audit=args.stage_audit, audit_workers=args.audit_workers)
        print(json_text(result))
        return 0
    except Exception as exc:
        parser.exit(2, f'Conversion error: {type(exc).__name__}: {exc}\n')


if __name__ == '__main__':
    main()
