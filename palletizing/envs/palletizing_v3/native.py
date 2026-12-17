"""Export audited UR5 raw episodes in RoboTwin's native collection layout.

Native actions are next camera-sample measured states (the original writer's
alignment), not the 60 Hz commanded targets preserved in the raw episodes.
No dual-arm planner caches or fictitious right-arm channels are produced.

Mission layout: native files live at data/<task_name>/<variant>/ (seed.txt,
scene_info.json, data/, video/, instruction/ — same shape as collect_data.py),
while the audited 60 Hz raw collection stays at data/<task_name>/_raw/.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ('T1', 'T2', 'T3', 'T4')
EMBODIMENT = 'ur5_suction_v3'
RAW_DIRNAME = '_raw'


def _load_dataset():
    name = 'pallet_v3_dataset'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / 'envs/palletizing_v3/dataset.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


dataset = _load_dataset()


def _native_writer():
    # Load the original, unmodified writer in a private package. Its only
    # relative dependency is images_to_video; importing envs.__init__ instead
    # would bootstrap SAPIEN and unrelated actor utilities for an offline export.
    name = '_pallet_v3_native_utils'
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = [str(ROOT / 'envs/utils')]
        sys.modules[name] = package
    module_name = name + '.pkl2hdf5'
    if module_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(module_name, ROOT / 'envs/utils/pkl2hdf5.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return sys.modules[module_name].create_xpolicylab_hdf5


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_native_frames(path):
    """Return camera-tick measured states plus the true terminal frame."""
    with h5py.File(path, 'r') as source:
        ticks = source['cameras/head/source_tick'][:]
        if not len(ticks):
            raise ValueError('At least one camera frame and one terminal frame are required')
        states = {}
        for raw_name, native_name in (('qpos', 'left_arm'), ('vacuum', 'left_gripper'),
                                      ('tcp_pose', 'left_endpose')):
            states[native_name] = np.concatenate([
                source[f'observations/{raw_name}'][ticks],
                source[f'terminal/{raw_name}'][()][None],
            ], axis=0)
        observations = {}
        raw_to_native = {'head': 'head_camera', 'wrist': 'left_camera', 'overview': 'front_camera'}
        names = sorted(source['cameras'])
        if not {'head', 'wrist'} <= set(names):
            raise ValueError('Native raw requires head/wrist cameras')
        for raw_name in names:
            native_name = raw_to_native[raw_name]
            camera = source[f'cameras/{raw_name}']
            terminal = source[f'terminal/cameras/{raw_name}']
            if not np.array_equal(camera['source_tick'][:], ticks):
                raise ValueError('Camera/state sample ticks differ')
            observation = {}
            pairs = [('rgb', 'rgb'), ('intrinsics', 'intrinsic_cv'),
                     ('world_from_camera_gl', 'cam2world_gl')]
            if 'depth_m' in camera:
                pairs.append(('depth_m', 'depth'))
            for raw_key, native_key in pairs:
                values = np.concatenate([camera[raw_key][:], terminal[raw_key][()][None]], axis=0)
                if raw_key == 'depth_m':
                    values = values * np.float32(1000.)
                    if not np.isfinite(values).all():
                        raise ValueError('Depth overflow converting metres to millimetres')
                observation[native_key] = values
            observations[native_name] = observation
        return {
            'joint_action': {k: states[k] for k in ('left_arm', 'left_gripper')},
            'endpose': {'left_endpose': states['left_endpose']},
            'observation': observations,
        }, {
            'variant': str(source.attrs['variant']), 'seed': int(source.attrs['seed']),
            'instructions': [str(source.attrs['instruction'])],
            'report': json.loads(source.attrs['report_json']),
            'config': json.loads(source.attrs['config_json']),
            'source_sha256': str(source.attrs['source_sha256']),
            'config_sha256': str(source.attrs['config_sha256']),
            'sample_ticks': [int(t) for t in ticks] + [int(source['terminal/tick'][()])],
            'instruction': str(source.attrs['instruction']),
        }


def _hdf5_digest(path):
    """Hash actual schema, attributes and values, not HDF5 allocation metadata."""
    digest = hashlib.sha256()

    def add(value):
        array = np.asarray(value)
        digest.update(dataset.json_text([array.dtype.str, list(array.shape)]).encode())
        if array.dtype.kind == 'O':
            for item in array.reshape(-1):
                if isinstance(item, bytes):
                    digest.update(dataset.json_text(item.hex()).encode())
                else:
                    digest.update(dataset.json_text(item).encode())
        else:
            digest.update(array.tobytes())

    with h5py.File(path, 'r') as source:
        def visit(name, obj):
            digest.update(dataset.json_text([name, isinstance(obj, h5py.Dataset)]).encode())
            for key in sorted(obj.attrs):
                digest.update(dataset.json_text(key).encode())
                add(obj.attrs[key])
            if isinstance(obj, h5py.Dataset):
                digest.update(dataset.json_text([obj.dtype.str, list(obj.shape)]).encode())
                if obj.ndim == 0:
                    add(obj[()])
                else:
                    for start in range(0, len(obj), 32):
                        add(obj[start:start + 32])
        visit('/', source)
        source.visititems(visit)
    return digest.hexdigest()


def _readback_native(path, data, metadata):
    from data.decode_image_bit import decode_image_bit
    rows = len(data['joint_action']['left_arm']) - 1
    with h5py.File(path, 'r') as source:
        if source['data_format_version'].asstr()[()] != 'v1.0':
            raise ValueError('Native schema version mismatch')
        if json.loads(source['instructions'].asstr()[()]) != metadata['instructions']:
            raise ValueError('Native instructions mismatch')
        if source['additional_info/frequency'][()] != dataset.CAMERA_HZ:
            raise ValueError('Native frequency mismatch')
        fields = {'left_arm_joint_states': data['joint_action']['left_arm'],
                  'left_ee_joint_states': data['joint_action']['left_gripper'],
                  'left_ee_poses': data['endpose']['left_endpose']}
        for group, offset in (('state', 0), ('action', 1)):
            if set(source[group]) != set(fields):
                raise ValueError('Native single-arm fields mismatch')
            for key, values in fields.items():
                if not np.array_equal(source[f'{group}/{key}'][:], values[offset:offset + rows]):
                    raise ValueError(f'Native state/action alignment mismatch: {group}/{key}')
        vision_of = {'head_camera': 'cam_head', 'left_camera': 'cam_left_wrist',
                     'front_camera': 'cam_third_view'}
        present = [old for old in vision_of if old in data['observation']]
        if not {'cam_head', 'cam_left_wrist'} <= set(source['vision']) or \
                set(source['vision']) != {vision_of[old] for old in present}:
            raise ValueError('Native camera fields mismatch')
        for old in present:
            new = vision_of[old]
            camera, expected = source[f'vision/{new}'], data['observation'][old]
            if camera['colors'].dtype.kind != 'S' or camera['colors'].shape != (rows,):
                raise ValueError('Native colors must be fixed-width encoded byte rows')
            if not np.array_equal(camera['shape'][:], expected['rgb'].shape[1:]):
                raise ValueError('Native RGB shape mismatch')
            for index in range(rows):
                decoded = decode_image_bit(camera['colors'][index])
                if decoded.shape != expected['rgb'][index].shape or decoded.dtype != np.uint8:
                    raise ValueError('Native JPEG readback failed')
            pairs = [('intrinsic_matrix', 'intrinsic_cv'), ('extrinsics_matrix', 'cam2world_gl')]
            if 'depths' in camera:
                pairs.insert(0, ('depths', 'depth'))
            for key, old_key in pairs:
                if not np.array_equal(camera[key][:], np.asarray(expected[old_key][:-1], dtype=camera[key].dtype)):
                    raise ValueError(f'Native camera calibration/depth mismatch: {new}/{key}')
    return rows


def _write_video(path, frames):
    import imageio.v2 as imageio
    with imageio.get_writer(str(path), fps=dataset.CAMERA_HZ, codec='libx264',
                            macro_block_size=1, ffmpeg_log_level='error',
                            ffmpeg_params=['-threads', '1']) as writer:
        for frame in frames:
            writer.append_data(frame)
    reader = imageio.get_reader(str(path), format='ffmpeg')
    try:
        if reader.count_frames() != len(frames) or abs(float(reader.get_meta_data()['fps']) - dataset.CAMERA_HZ) > .05:
            raise ValueError('Native video frame count/frequency mismatch')
        for index in (0, len(frames) - 1):
            if reader.get_data(index).shape != frames[index].shape:
                raise ValueError('Native video dimensions mismatch')
    finally:
        reader.close()


def _require_current_source(metadata):
    if dataset.source_fingerprint(metadata['config'])['sha256'] != metadata['source_sha256']:
        raise ValueError('Task/config source changed since raw collection; recollect in a new v3 directory')


def _publish_file(candidate, target, hdf5=False):
    dataset.safe_output(target)
    if target.exists():
        digest = _hdf5_digest if hdf5 else file_sha256
        if not target.is_file() or digest(target) != digest(candidate):
            raise FileExistsError(f'Existing native file differs; refusing overwrite: {target}')
        return False
    # Hard-link publication is atomic and cannot overwrite an existing path.
    os.link(candidate, target)
    return True


def _write_seed(path, seeds):
    dataset.safe_output(path)
    text = ''.join(f'{seed} ' for seed in seeds)  # original collect_data.py format
    if path.exists():
        existing = path.read_text(encoding='utf-8')
        tokens = existing.split()
        if tokens != [str(s) for s in seeds[:len(tokens)]] or not text.startswith(existing):
            raise FileExistsError(f'Existing seed list differs: {path}')
        if existing == text:
            return
    temporary = path.with_name(path.name + f'.tmp-{os.getpid()}')
    try:
        with temporary.open('x', encoding='utf-8') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_instruction(path, seed, instruction):
    """collect_data.py instruction/episode_XXXXXXX.json shape; v3 has one fixed instruction."""
    dataset.safe_output(path)
    value = {'seed': int(seed), 'seen': [instruction], 'unseen': [instruction]}
    text = dataset.json_text(value) + '\n'
    if path.exists():
        if path.read_text(encoding='utf-8') != text:
            raise FileExistsError(f'Existing instruction file differs: {path}')
        return
    temporary = path.with_name(path.name + f'.tmp-{os.getpid()}')
    try:
        with temporary.open('x', encoding='utf-8') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _export_locked(raw_root, delivery_root):
    manifest_path = raw_root / 'manifest.json'
    dataset.safe_output(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    paths = dataset.episode_paths(raw_root)
    if not paths:
        raise ValueError('No validated manifest successes to export')
    if manifest.get('namespace_sha256') != dataset.source_fingerprint({})['sha256']:
        raise ValueError('Raw collection source namespace changed')
    # Validate every accepted source before publishing any native episode.
    entries = []
    for path in paths:
        digest = file_sha256(path)
        with h5py.File(path, 'r') as source:
            metadata = {'config': json.loads(source.attrs['config_json']),
                        'source_sha256': str(source.attrs['source_sha256'])}
            _require_current_source(metadata)
            entries.append((str(source.attrs['variant']), int(source.attrs['seed']), path, digest))
    entries.sort(key=lambda row: (row[0], row[1]))
    counts = {variant: 0 for variant in VARIANTS}
    exported, reused, records = 0, 0, []
    for variant in VARIANTS:
        accepted = [row for row in entries if row[0] == variant]
        destination = dataset.safe_output(delivery_root / variant)
        if destination == raw_root or destination.is_relative_to(raw_root):
            raise ValueError('Native delivery must be outside the raw collection namespace')
        if destination.exists() and any(p.is_symlink() for p in destination.rglob('*')):
            raise ValueError('Symlinks in native delivery are forbidden')
        if not accepted:
            continue
        for subdir in ('data', 'video', 'instruction'):
            dataset.safe_output(destination / subdir).mkdir(parents=True, exist_ok=True)
        scene_path = destination / 'scene_info.json'
        scene = json.loads(scene_path.read_text(encoding='utf-8')) if scene_path.exists() else {}
        if not isinstance(scene, dict) or any(k not in {f'episode_{i}' for i in range(len(accepted))} for k in scene):
            raise ValueError('Noncanonical existing native scene_info.json')
        seeds = [row[1] for row in accepted]
        # Reject reordered/changed previously published IDs before writing files.
        seed_path = destination / 'seed.txt'
        if seed_path.exists() and seed_path.read_text(encoding='utf-8').split() != [str(s) for s in seeds[:len(seed_path.read_text(encoding='utf-8').split())]]:
            raise FileExistsError('Existing native episode seed ordering differs')
        for index, (_, seed, path, raw_digest) in enumerate(accepted):
            if file_sha256(path) != raw_digest:
                raise ValueError('Raw episode changed during export')
            data, metadata = read_native_frames(path)
            _require_current_source(metadata)
            key, basename = f'episode_{index}', f'episode_{index:07d}'
            if key in scene and scene[key] != metadata['report']:
                raise FileExistsError(f'Existing scene report differs: {scene_path}:{key}')
            hdf5_path = destination / 'data' / (basename + '.hdf5')
            video_path = destination / 'video' / (basename + '.mp4')
            with tempfile.TemporaryDirectory(prefix='.native-', dir=destination) as temporary:
                candidate_hdf5 = Path(temporary) / (basename + '.hdf5')
                candidate_video = Path(temporary) / (basename + '.mp4')
                rows = _native_writer()(data, str(candidate_hdf5), metadata['instructions'], dataset.CAMERA_HZ)
                with h5py.File(candidate_hdf5, 'r+') as source:
                    source.attrs.update(embodiment='single_ur5_suction', ee_semantics='binary_vacuum',
                                        action_alignment='next_sample_measured_state',
                                        variant=variant, seed=seed, raw_sha256=raw_digest,
                                        raw_path=f'{RAW_DIRNAME}/{path.relative_to(raw_root)}',
                                        source_sha256=metadata['source_sha256'],
                                        config_sha256=metadata['config_sha256'])
                if _readback_native(candidate_hdf5, data, metadata) != rows:
                    raise ValueError('Native row count mismatch')
                video_source = ('front_camera' if 'front_camera' in data['observation']
                                else 'head_camera')
                _write_video(candidate_video, data['observation'][video_source]['rgb'])
                if file_sha256(path) != raw_digest:
                    raise ValueError('Raw episode changed during export')
                _require_current_source(metadata)
                # Preflight both outputs so a mismatch cannot publish its peer.
                for candidate, target, hash_func in ((candidate_hdf5, hdf5_path, _hdf5_digest),
                                                       (candidate_video, video_path, file_sha256)):
                    dataset.safe_output(target)
                    if target.exists() and (not target.is_file() or hash_func(target) != hash_func(candidate)):
                        raise FileExistsError(f'Existing native file differs; refusing overwrite: {target}')
                created = _publish_file(candidate_hdf5, hdf5_path, hdf5=True)
                _publish_file(candidate_video, video_path)
                _readback_native(hdf5_path, data, metadata)
            scene[key] = metadata['report']
            dataset.atomic_json(scene_path, scene)
            _write_instruction(destination / 'instruction' / (basename + '.json'), seed, metadata['instruction'])
            _write_seed(seed_path, seeds[:index + 1] if not seed_path.exists() else seeds)
            exported += int(created)
            reused += int(not created)
            counts[variant] += 1
            records.append({'variant': variant, 'seed': seed, 'episode_index': index,
                            'hdf5': str(hdf5_path), 'video': str(video_path),
                            'samples': rows, 'video_frames': rows + 1, 'raw_sha256': raw_digest})
        _write_seed(seed_path, seeds)
    return {'format': 'RoboTwin/XPolicyLab-v1.0', 'counts': counts,
            'exported': exported, 'reused': reused, 'episodes': records,
            'raw_root': str(raw_root), 'delivery_root': str(delivery_root)}


def export_collection(raw_root, delivery_root):
    """Export only validated manifest successes, rejecting changed sources/files."""
    import fcntl
    raw_root, delivery_root = dataset.safe_output(raw_root), dataset.safe_output(delivery_root)
    if delivery_root == raw_root or delivery_root.is_relative_to(raw_root):
        raise ValueError('Native delivery must be outside the raw collection namespace')
    if not raw_root.is_dir():
        raise FileNotFoundError(raw_root)
    with dataset.collection_lock(raw_root, resume=True):
        delivery_root.mkdir(parents=True, exist_ok=True)
        lock_path = dataset.safe_output(delivery_root / '.native-export.lock')
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError('Native delivery is already locked') from exc
            return _export_locked(raw_root, delivery_root)
        finally:
            os.close(fd)
