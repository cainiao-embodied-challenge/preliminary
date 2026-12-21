import contextlib
import hashlib
import json
import os
from pathlib import Path
from types import MappingProxyType

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'robotwin_pallet_episode_v3'
CONTROL_HZ, CAMERA_HZ, STRIDE = 60, 10, 6
# H5Fflush rewrites dirty chunk indexes; flushing every control tick dominated
# the simulation loop. ~1 s of control ticks between flushes keeps that cost marginal.
FLUSH_ROWS = 64
CAMERAS = ('head', 'wrist')
# Overview is an opt-in third view; depth is opt-out. Both are additive: legacy
# deliveries (head/wrist + depth) keep validating and converting unchanged.
OPTIONAL_CAMERAS = ('overview',)
CAMERA_KEYS = ('rgb', 'intrinsics', 'world_from_camera_gl', 'camera_from_world_cv')


def camera_names(cameras):
    """Required cameras plus any optional camera present in this observation/file."""
    names = [name for name in (*CAMERAS, *OPTIONAL_CAMERAS) if name in cameras]
    if not set(CAMERAS) <= set(names):
        raise ValueError(f'Required cameras missing: {set(CAMERAS) - set(names)}')
    return names


def camera_keys(group):
    """Per-camera dataset keys, depth included only when present."""
    return (*CAMERA_KEYS, 'depth_m') if 'depth_m' in group else CAMERA_KEYS
STATE_SHAPES = {'qpos': (6,), 'qvel': (6,), 'tcp_pose': (7,),
                'vacuum': (1,), 'active_cups': (12,)}
JOINT_ORDER = ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
               'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')
ACTION_NAMES = (*JOINT_ORDER, 'vacuum')
GL_TO_CV = np.diag([1., -1., -1., 1.])


def json_clean(value):
    if isinstance(value, np.ndarray):
        return json_clean(value.tolist())
    if isinstance(value, np.generic):
        return json_clean(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_clean(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError('JSON contains a non-finite number')
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f'Not JSON serializable: {type(value).__name__}')


def json_text(value):
    return json.dumps(json_clean(value), ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest_config(config):
    return hashlib.sha256(json_text(config).encode()).hexdigest()


def manifest_config_matches(manifest, variant, digest):
    # T2 resolves a different max_ticks budget, so its config digest differs
    # from T1/T3/T4; provenance is tracked per variant inside one manifest.
    by_variant = manifest.get('config_sha256_by_variant', {})
    if variant in by_variant:
        return by_variant[variant] == digest
    return digest == manifest.get('config_sha256')


def source_fingerprint(config, root=ROOT):
    root = Path(root).resolve()
    paths = set()
    for directory in ('envs/palletizing_v3', 'env_cfg/palletizing_v3'):
        base = root / directory
        if base.exists():
            paths.update(p for p in base.rglob('*') if p.is_file() and
                         p.suffix in ('.py', '.yml', '.yaml', '.json', '.urdf', '.srdf') and
                         p.name not in ('dataset.py', 'native_io.py') and '__pycache__' not in p.parts)
    def referenced(value):
        if isinstance(value, dict):
            for v in value.values():
                referenced(v)
        elif isinstance(value, (tuple, list)):
            for v in value:
                referenced(v)
        elif isinstance(value, (str, Path)):
            for candidate in (Path(value), root / value):
                try:
                    is_file, is_body_dir = candidate.is_file(), candidate.is_dir() and 'ur5' in candidate.name.lower()
                except OSError:
                    continue
                if is_file:
                    paths.add(candidate.resolve())
                    if candidate.suffix in ('.urdf', '.srdf'):
                        paths.update(p.resolve() for p in candidate.parent.rglob('*') if p.is_file()
                                     and '__pycache__' not in p.parts)
                    break
                if is_body_dir:
                    paths.update(p.resolve() for p in candidate.rglob('*') if p.is_file()
                                 and '__pycache__' not in p.parts)
                    break
    referenced(config)
    embodiment = root / 'assets/embodiments/ur5-wsg'
    if embodiment.is_dir():
        paths.update(p.resolve() for p in embodiment.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    if not paths:
        raise ValueError('No v3 task/config or embodiment sources found')
    records = {}
    for path in sorted(paths):
        label = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
        hasher = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                hasher.update(chunk)
        records[label] = hasher.hexdigest()
    return {'sha256': hashlib.sha256(json_text(records).encode()).hexdigest(), 'files': records}


def safe_output(path, kind='data'):
    raw = Path(os.path.abspath(os.path.expanduser(str(path))))
    resolved = raw.resolve()
    if raw != resolved:
        raise ValueError(f'Symlink output paths are forbidden: {raw}')
    boundary = ROOT / ('data' if kind == 'data' else 'result')
    if not resolved.is_relative_to(boundary) or resolved == boundary:
        raise ValueError(f'Output must be a new subdirectory of {boundary}')
    relative = resolved.relative_to(boundary)
    if any(p in ('palletizing', 'palletizing_v2', 'v2') for p in relative.parts):
        raise ValueError('Legacy output namespaces are forbidden')
    return resolved


def atomic_json(path, value):
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f'Symlink JSON path: {path}')
    temp = path.with_name(path.name + f'.tmp-{os.getpid()}')
    with temp.open('x', encoding='utf-8') as stream:
        stream.write(json_text(value) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


@contextlib.contextmanager
def collection_lock(output, resume=False, variant=None):
    import fcntl
    output = safe_output(output)
    if output.exists() and not resume:
        raise FileExistsError(f'Output exists; use --resume: {output}')
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / '.collect.lock'
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    variant_fd = None
    try:
        try:
            # Shared root lock + exclusive per-variant lock lets different
            # variants collect concurrently into one dataset.
            mode = fcntl.LOCK_SH if variant is not None else fcntl.LOCK_EX
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Collection already locked: {output}') from exc
        if variant is not None:
            variant_path = output / f'.collect-{variant}.lock'
            variant_fd = os.open(variant_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            try:
                fcntl.flock(variant_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f'Variant {variant} already locked: {output}') from exc
        yield output
    finally:
        if variant_fd is not None:
            os.close(variant_fd)
        os.close(fd)


@contextlib.contextmanager
def manifest_lock(output):
    import fcntl
    path = Path(output) / '.manifest.lock'
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def policy_observation(obs):
    allowed = {'tick', 'instruction', 'variant', *STATE_SHAPES, 'cameras'}
    def frozen(value):
        if isinstance(value, dict):
            return MappingProxyType({k: frozen(v) for k, v in value.items()})
        if isinstance(value, np.ndarray):
            result = value.copy()
            result.flags.writeable = False
            return result
        return value
    return frozen({k: v for k, v in obs.items() if k in allowed})


def _finite(array, label):
    if not np.isfinite(array).all():
        raise ValueError(f'Non-finite values in {label}')


def _state(obs):
    result = {}
    tick = obs['tick']
    if not isinstance(tick, (int, np.integer)) or tick < 0:
        raise ValueError('tick must be a nonnegative integer')
    result['tick'] = np.int64(tick)
    for key, shape in STATE_SHAPES.items():
        value = np.asarray(obs[key])
        if value.shape != shape:
            raise ValueError(f'{key}: expected {shape}, got {value.shape}')
        _finite(value, key)
        if key in ('vacuum', 'active_cups') and not np.isin(value, (0, 1)).all():
            raise ValueError(f'{key} must be binary')
        if key == 'tcp_pose' and not np.isclose(np.linalg.norm(value[3:]), 1., atol=1e-3):
            raise ValueError('TCP quaternion must be normalized wxyz')
        result[key] = value.astype(np.float32)
        _finite(result[key], key)
    return result


def _camera(camera):
    rgb = np.asarray(camera['rgb'])
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3 or min(rgb.shape[:2]) < 1:
        raise ValueError('RGB must be uint8 HxWx3')
    result = {'rgb': rgb}
    if 'depth_m' in camera:
        depth = np.asarray(camera['depth_m'])
        if depth.shape != rgb.shape[:2] or not np.issubdtype(depth.dtype, np.floating):
            raise ValueError('Depth must be float HxW in metres')
        _finite(depth, 'depth_m')
        if np.any(depth < 0):
            raise ValueError('Depth cannot be negative')
        result['depth_m'] = depth.astype(np.float32)
        _finite(result['depth_m'], 'depth_m_float32')
    for key, shape in (('intrinsics', (3, 3)), ('world_from_camera_gl', (4, 4)),
                       ('camera_from_world_cv', (4, 4))):
        a = np.asarray(camera[key], dtype=np.float64)
        if a.shape != shape:
            raise ValueError(f'Bad camera {key} shape')
        _finite(a, key)
        result[key] = a
    k = result['intrinsics']
    if k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1], atol=1e-5):
        raise ValueError('Invalid camera intrinsics')
    world = result['world_from_camera_gl']
    cv = result['camera_from_world_cv']
    if not np.allclose(world[3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError('Invalid homogeneous camera pose')
    if not np.allclose(world[:3, :3].T @ world[:3, :3], np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(world[:3, :3]), 1., atol=1e-4):
        raise ValueError('Camera pose must be a rigid proper rotation')
    if not np.allclose(cv @ world, GL_TO_CV, atol=1e-4):
        raise ValueError('OpenGL model/OpenCV extrinsic conversion mismatch')
    return result


def _row(group, key, value, cache=None):
    value = np.asarray(value)
    slot = None if cache is None else cache.get((group.name, key))
    if slot is None:
        if key not in group:
            options = {'compression': 'lzf'} if value.ndim else {}
            group.create_dataset(key, shape=(0, *value.shape), maxshape=(None, *value.shape),
                                 chunks=(1, *value.shape), dtype=value.dtype, **options)
        ds = group[key]
        slot = [ds, ds.shape[1:], ds.dtype, len(ds)]
        if cache is not None:
            cache[(group.name, key)] = slot
    ds, shape, dtype, rows = slot
    if shape != value.shape or dtype != value.dtype:
        raise ValueError(f'Changed shape/dtype for {group.name}/{key}')
    ds.resize(rows + 1, axis=0)
    ds[rows] = value
    slot[3] = rows + 1


class EpisodeWriter:
    def __init__(self, output, task):
        self.path = Path(output)
        if self.path.is_symlink() or self.path.parent.is_symlink():
            raise ValueError('Symlink episode paths are forbidden')
        self.task, self.rows, self.previous_next = task, 0, None
        config = json_clean(task.config)
        if config.get('control_hz', CONTROL_HZ) != CONTROL_HZ or config.get('camera_hz', CAMERA_HZ) != CAMERA_HZ:
            raise ValueError('v3 requires 60 Hz control and 10 Hz cameras')
        self.source = source_fingerprint(config)
        self.file = h5py.File(self.path, 'x')
        f = self.file
        f.attrs.update(schema=SCHEMA, control_hz=CONTROL_HZ, camera_hz=CAMERA_HZ,
                       camera_stride=STRIDE, action_semantics='absolute_qtarget_rad_6_binary_vacuum_1',
                       tcp_quaternion='wxyz', camera_convention='OpenGL_RUB_to_OpenCV_RDF',
                       variant=task.variant, seed=int(task.seed), count=int(task.count),
                       joint_order=json_text(JOINT_ORDER), config_json=json_text(config),
                       config_sha256=digest_config(config), source_json=json_text(self.source),
                       source_sha256=self.source['sha256'], finalized=False, success=False,
                       instruction='', videos_json=json_text({'enabled': False, 'files': {}}))
        f.create_group('observations')
        f.create_group('next_observations')
        f.create_group('cameras')
        self._groups = {'': f, 'observations': f['observations'],
                        'next_observations': f['next_observations']}
        self._row_cache = {}
        self._instruction = None
        self._finalized = False

    def _cam_group(self, name):
        key = f'cameras/{name}'
        if key not in self._groups:
            self._groups[key] = self.file['cameras'].require_group(name)
        return self._groups[key]

    def append(self, obs_before, action, next_obs_without_images):
        if self._finalized:
            raise RuntimeError('Episode already finalized')
        before, after = _state(obs_before), _state(next_obs_without_images)
        if int(before['tick']) != self.rows or int(after['tick']) != self.rows + 1:
            raise ValueError('Control ticks must start at zero and advance exactly one')
        if obs_before.get('variant') != self.task.variant:
            raise ValueError('Observation variant changed')
        if self.previous_next is not None:
            for key in before:
                if not np.array_equal(before[key], self.previous_next[key]):
                    raise ValueError(f'Previous next state differs from current {key}')
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (7,):
            raise ValueError('Action must have seven dimensions')
        _finite(action, 'action')
        if action[6] not in (0, 1):
            raise ValueError('Action vacuum must be binary')
        cameras = None
        if self.rows % STRIDE == 0:
            cameras = {name: _camera(obs_before['cameras'][name])
                       for name in camera_names(obs_before['cameras'])}
        instruction = str(obs_before['instruction'])
        if instruction != self._instruction:
            if self.rows:
                raise ValueError('Instruction changed within an episode')
            self.file.attrs['instruction'] = instruction
            self._instruction = instruction
        cache = self._row_cache
        observations = self._groups['observations']
        for key, value in before.items():
            _row(observations, key, value, cache)
        for key, value in after.items():
            _row(self._groups['next_observations'], key, value, cache)
        _row(self._groups[''], 'actions', action, cache)
        if cameras is not None:
            for name, camera in cameras.items():
                group = self._cam_group(name)
                _row(group, 'source_tick', np.int64(self.rows), cache)
                for key, value in camera.items():
                    _row(group, key, value, cache)
        _row(observations, 'camera_row', np.int64(self.rows // STRIDE), cache)
        _row(observations, 'camera_source_tick', np.int64(self.rows // STRIDE * STRIDE), cache)
        self.previous_next = after
        self.rows += 1
        # Readers see at most FLUSH_ROWS ticks behind; finalize and close flush
        # unconditionally, so only a hard kill can lose buffered rows.
        if self.rows % FLUSH_ROWS == 0:
            self.file.flush()

    def finalize(self, terminal_obs, report=None):
        if self._finalized:
            raise RuntimeError('Episode already finalized')
        state = _state(terminal_obs)
        if int(state['tick']) != self.rows:
            raise ValueError('Terminal tick does not match control length')
        if self.previous_next is not None:
            for key in state:
                if not np.array_equal(state[key], self.previous_next[key]):
                    raise ValueError(f'Terminal state differs from last next {key}')
        cameras = {name: _camera(terminal_obs['cameras'][name])
                   for name in camera_names(terminal_obs['cameras'])}
        report = json_clean(self.task.report() if report is None else report)
        terminal = self.file.create_group('terminal')
        for key, value in state.items():
            terminal.create_dataset(key, data=value)
        terminal.attrs['variant'] = self.task.variant
        terminal.attrs['instruction'] = terminal_obs['instruction']
        for name, camera in cameras.items():
            group = terminal.require_group('cameras').create_group(name)
            group.create_dataset('source_tick', data=state['tick'])
            for key, value in camera.items():
                group.create_dataset(key, data=value, compression='lzf')
        self.file.attrs['report_json'] = json_text(report)
        self.file.attrs['success'] = bool(report.get('success', False))
        self.file.attrs['finalized'] = True
        self._finalized = True
        self.file.flush()

    def close(self):
        if self.file:
            self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def export_videos(path):
    import imageio.v2 as imageio
    path = Path(path)
    info = {'enabled': True, 'files': {}}
    with h5py.File(path, 'r') as f:
        for name in sorted(f['cameras']):
            destination = path.parent / f'{name}.mp4'
            if destination.exists():
                raise FileExistsError(destination)
            rgb = f[f'cameras/{name}/rgb']
            with imageio.get_writer(destination, fps=CAMERA_HZ, codec='libx264',
                                    macro_block_size=1, ffmpeg_log_level='error') as writer:
                for frame in rgb:
                    writer.append_data(frame)
            reader = imageio.get_reader(destination, format='ffmpeg')
            try:
                count = reader.count_frames()
                for index in {0, count - 1}:
                    if reader.get_data(index).shape != rgb.shape[1:]:
                        raise ValueError(f'Video dimensions differ for {name}')
                metadata = reader.get_meta_data()
            finally:
                reader.close()
            if count != len(rgb) or abs(float(metadata['fps']) - CAMERA_HZ) > .05:
                raise ValueError(f'Video readback failed for {name}')
            info['files'][name] = {'path': destination.name, 'frames': count, 'fps': CAMERA_HZ}
    with h5py.File(path, 'r+') as f:
        f.attrs['videos_json'] = json_text(info)
    return info


def validate_episode(path, require_success=True):
    errors, summary = [], {'path': str(Path(path).absolute()), 'valid': False}
    try:
        with h5py.File(path, 'r') as f:
            def require(condition, message):
                if not condition:
                    raise ValueError(message)
            require(f.attrs['schema'] == SCHEMA, 'Schema mismatch')
            require(bool(f.attrs['finalized']), 'Episode is not finalized')
            require(f.attrs['control_hz'] == 60 and f.attrs['camera_hz'] == 10 and
                    f.attrs['camera_stride'] == 6, 'Frequency mismatch')
            require(f.attrs['action_semantics'] == 'absolute_qtarget_rad_6_binary_vacuum_1', 'Action semantics mismatch')
            require(json.loads(f.attrs['joint_order']) == list(JOINT_ORDER), 'Joint order mismatch')
            config = json.loads(f.attrs['config_json'])
            require(digest_config(config) == f.attrs['config_sha256'], 'Configuration hash mismatch')
            require(config.get('control_hz', 60) == 60 and config.get('camera_hz', 10) == 10, 'Config frequency mismatch')
            source = json.loads(f.attrs['source_json'])
            require(bool(source['files']) and hashlib.sha256(json_text(source['files']).encode()).hexdigest() ==
                    source['sha256'] == f.attrs['source_sha256'], 'Source hash mismatch')
            for digest in source['files'].values():
                require(len(digest) == 64 and all(c in '0123456789abcdef' for c in digest), 'Invalid source digest')
            report = json_clean(json.loads(f.attrs['report_json']))
            require(f.attrs['variant'] in ('T1', 'T2', 'T3', 'T4') and 0 <= int(f.attrs['seed']) < 2**31 and
                    5 <= int(f.attrs['count']) <= 20, 'Invalid task identity/count')
            require(f.attrs['camera_convention'] == 'OpenGL_RUB_to_OpenCV_RDF' and f.attrs['tcp_quaternion'] == 'wxyz', 'Coordinate convention mismatch')
            require(f['terminal'].attrs['variant'] == f.attrs['variant'] and
                    f['terminal'].attrs['instruction'] == f.attrs['instruction'] and bool(f.attrs['instruction']), 'Terminal instruction/variant mismatch')
            if require_success:
                require(bool(f.attrs['success']) and report.get('success') is True and report.get('done') is True and
                        report.get('audit', {}).get('passed') is True and not report.get('failure'), 'Terminal success/audit not passed')
            else:
                require(bool(f.attrs['finalized']) and report.get('done') is True, 'Retained failure must be terminal')
            n = len(f['actions'])
            require(n > 0 and f['actions'].shape == (n, 7) and f['actions'].dtype == np.float32, 'Empty or malformed actions')
            require(report['tick'] == n and report['variant'] == f.attrs['variant'] and
                    report['seed'] == f.attrs['seed'] and report['count'] == f.attrs['count'], 'Report identity/tick mismatch')
            for group_name in ('observations', 'next_observations'):
                group = f[group_name]
                require(group['tick'].shape == (n,), 'Tick shape mismatch')
                offset = int(group_name == 'next_observations')
                for start in range(0, n, 256):
                    end = min(start + 256, n)
                    require(np.array_equal(group['tick'][start:end], np.arange(start + offset, end + offset)), 'Non-sequential ticks')
                for key, shape in STATE_SHAPES.items():
                    require(group[key].shape == (n, *shape) and group[key].dtype == np.float32, f'Bad {group_name}/{key} shape/dtype')
            for start in range(0, n, 256):
                end = min(start + 256, n)
                actions = f['actions'][start:end]
                _finite(actions, 'actions')
                require(np.isin(actions[:, 6], (0, 1)).all(), 'Non-binary action vacuum')
                for key in STATE_SHAPES:
                    for group_name in ('observations', 'next_observations'):
                        values = f[f'{group_name}/{key}'][start:end]
                        _finite(values, f'{group_name}/{key}')
                        if key in ('vacuum', 'active_cups'):
                            require(np.isin(values, (0, 1)).all(), f'Non-binary {key}')
                        if key == 'tcp_pose':
                            require(np.allclose(np.linalg.norm(values[:, 3:], axis=1), 1., atol=1e-3), 'Non-unit TCP wxyz quaternion')
                    comparison_end = min(end, n - 1)
                    if comparison_end > start:
                        require(np.array_equal(f[f'next_observations/{key}'][start:comparison_end],
                                               f[f'observations/{key}'][start + 1:comparison_end + 1]),
                                f'Next-state alignment mismatch: {key}')
            terminal = _state({key: f[f'terminal/{key}'][()] for key in ('tick', *STATE_SHAPES)})
            for key in terminal:
                require(np.array_equal(terminal[key], f[f'next_observations/{key}'][-1]), f'Terminal mismatch: {key}')
            expected = np.arange(0, n, STRIDE)
            rows = np.arange(n) // STRIDE
            require(f['observations/camera_row'].shape == (n,) and
                    np.array_equal(f['observations/camera_row'][:], rows), 'Camera hold-last mapping mismatch')
            require(np.array_equal(f['observations/camera_source_tick'][:], rows * STRIDE), 'Future camera leakage')
            names = sorted(f['cameras'])
            require(set(CAMERAS) <= set(names), 'Required head/wrist cameras missing')
            for name in names:
                group = f[f'cameras/{name}']
                keys = camera_keys(group)
                require(np.array_equal(group['source_tick'][:], expected), 'Camera tick stride mismatch')
                for key in keys:
                    require(len(group[key]) == len(expected), f'Camera {key} row mismatch')
                if name in CAMERAS and 'camera_height' in config and 'camera_width' in config:
                    require(group['rgb'].shape[1:] == (config['camera_height'], config['camera_width'], 3), 'Image dimensions differ from configuration')
                for index in range(len(expected)):
                    _camera({key: group[key][index] for key in keys})
                t = f[f'terminal/cameras/{name}']
                require(t['source_tick'][()] == n, 'Terminal camera tick mismatch')
                require(t['rgb'].shape == group['rgb'].shape[1:], 'Terminal image dimensions mismatch')
                _camera({key: t[key][()] for key in camera_keys(t)})
            videos = json.loads(f.attrs['videos_json'])
            if videos['enabled']:
                import imageio.v2 as imageio
                for name in sorted(videos['files']):
                    entry = videos['files'][name]
                    require(entry['path'] == f'{name}.mp4' and entry['frames'] == len(expected), 'Video metadata mismatch')
                    video_path = Path(path).parent / entry['path']
                    require(not video_path.is_symlink(), 'Symlink video forbidden')
                    reader = imageio.get_reader(video_path, format='ffmpeg')
                    try:
                        count = reader.count_frames()
                        fps = float(reader.get_meta_data()['fps'])
                        require(reader.get_data(0).shape == f[f'cameras/{name}/rgb'].shape[1:], 'Video dimensions mismatch')
                    finally:
                        reader.close()
                    require(count == len(expected) and abs(fps - CAMERA_HZ) < .05, 'Video frame readback mismatch')
            summary.update(valid=True, variant=str(f.attrs['variant']), seed=int(f.attrs['seed']),
                           success=bool(f.attrs['success']),
                           control_rows=n, camera_frames=len(expected), source_sha256=source['sha256'],
                           config_sha256=str(f.attrs['config_sha256']), videos=videos)
    except Exception as exc:
        errors.append(f'{type(exc).__name__}: {exc}')
    summary['errors'] = errors
    return summary


def episode_paths(directory, variant=None):
    directory = safe_output(directory)
    manifest = directory / 'manifest.json'
    if manifest.is_symlink():
        raise ValueError('Symlink manifest forbidden')
    with manifest.open(encoding='utf-8') as stream:
        data = json.load(stream)
    if data.get('schema') != SCHEMA:
        raise ValueError('Dataset manifest schema mismatch')
    result, seen = [], set()
    for row in data.get('successes', []):
        identity = (row['variant'], row['seed'])
        if identity in seen:
            raise ValueError('Duplicate successful seed in manifest')
        seen.add(identity)
        if variant and row['variant'] != variant:
            continue
        path = directory / row['path']
        expected = directory / row['variant'] / f'seed_{row["seed"]:010d}' / 'episode.h5'
        if not path.resolve().is_relative_to(directory) or path.absolute() != path.resolve() or path != expected:
            raise ValueError('Unsafe or noncanonical episode path in manifest')
        check = validate_episode(path)
        if not check['valid']:
            raise ValueError(f'Invalid accepted episode {path}: {check["errors"]}')
        if check['source_sha256'] != data.get('source_sha256') or not manifest_config_matches(
                data, check['variant'], check['config_sha256']):
            raise ValueError('Mixed dataset provenance')
        if (check['variant'], check['seed']) != identity:
            raise ValueError('Episode identity differs from manifest')
        result.append(path)
    return sorted(result)
