"""Collect v3 palletizing expert trajectories in RoboTwin's native data format.

Structure follows scripts/collect_data.py: a seed-search phase records every
accepted seed in seed.txt, then a collection phase replays each seed through
the deterministic expert while caching per-sample pkl rows, merges them with
the ORIGINAL envs/utils/pkl2hdf5.py writer into data/episode_XXXXXXX.hdf5 plus
video/episode_XXXXXXX.mp4, and writes scene_info.json and instruction/.

Mission layout (task_type = variant):
    data/<task_name>/<variant>/seed.txt
    data/<task_name>/<variant>/scene_info.json
    data/<task_name>/<variant>/instruction/episode_XXXXXXX.json
    data/<task_name>/<variant>/data/episode_XXXXXXX.hdf5
    data/<task_name>/<variant>/video/episode_XXXXXXX.mp4
The audited 60 Hz raw collection (BC training source) is kept alongside at
    data/<task_name>/_raw/<variant>/seed_XXXXXXXXXX/episode.h5
and every accepted episode is read back and validated before publication.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from uuid import uuid4

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location('pallet_v3_dataset', ROOT / 'envs/palletizing_v3/dataset.py')
dataset = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = dataset
_spec.loader.exec_module(dataset)
_io_spec = importlib.util.spec_from_file_location('pallet_v3_native_io', ROOT / 'envs/palletizing_v3/native_io.py')
native_io = importlib.util.module_from_spec(_io_spec)
sys.modules[_io_spec.name] = native_io
_io_spec.loader.exec_module(native_io)
VARIANTS = ('T1', 'T2', 'T3', 'T4')
TASK_NAME = 'palletizing_v3'
RAW_DIRNAME = '_raw'
# Only genuine physical task failures are retained as RL negative samples.
# Expert/planner/validation errors (expert_motion_failed, motion_collision,
# terminal_validation_failed, time_limit, ...) are program-side artifacts and
# must never be published as episode_XXXXXXX_failed.* delivery data.
PHYSICAL_FAILURE_CODES = frozenset({'suction_seal_lost', 'source_stack_displacement'})


def _is_physical_failure(report):
    """A retainable RL failure is caused by task physics, not a program bug.

    Weak-suction grip failure surfaces as expert_motion_failed with the
    'Suction contact did not seal' message; that is a physical suction failure
    and is retained. Conveyor stalls, planner collisions, settle/validation
    artifacts are excluded.
    """
    failure = report.get('failure') or {}
    code = failure.get('code')
    if code in PHYSICAL_FAILURE_CODES:
        return True
    return code == 'expert_motion_failed' and 'did not seal' in (failure.get('message') or '')


def make_task(**kwargs):
    from demo.palletizing_v3.runtime import prepare
    prepare()
    from envs.palletizing_v3.task import PalletTaskV3
    task = PalletTaskV3()
    try:
        return task.setup_demo(**kwargs)
    except Exception:
        task.close_env()
        raise


def _writer_module():
    # Load the original, unmodified writer in a private package so importing
    # envs.__init__ (SAPIEN bootstrap) is never required for the merge step.
    import types
    name = '_pallet_v3_collect_utils'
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
    return sys.modules[module_name]


def _merge_native_frames(samples, hdf5_path, video_path, instruction):
    """Merge the streamed camera frames straight into the native episode.

    A pkl cache round trip costs tens of GB of reads per episode, so the merge
    consumes the frames already held in memory.
    """
    writer = _writer_module()
    first = native_io.native_frame(samples[0])
    data_list = writer.parse_dict_structure(first)
    writer.append_data_to_structure(data_list, first)
    for index in range(1, len(samples)):
        writer.append_data_to_structure(data_list, native_io.native_frame(samples[index]))
    observation = data_list['observation']
    video_source = 'front_camera' if 'front_camera' in observation else 'head_camera'
    writer.images_to_video(np.array(observation[video_source]['rgb']), out_path=video_path)
    return writer.create_xpolicylab_hdf5(data_list, hdf5_path, [instruction], dataset.CAMERA_HZ)


def _is_lock_file(name):
    return name == '.manifest.lock' or (name.startswith('.collect') and name.endswith('.lock'))


def _resumable(output, resume):
    if not output.exists():
        return True
    if not resume:
        return False
    path = output / 'manifest.json'
    if not path.exists():
        return not any(not _is_lock_file(p.name) for p in output.iterdir())
    try:
        with path.open(encoding='utf-8') as stream:
            manifest = json.load(stream)
    except (OSError, ValueError):
        return False
    return (manifest.get('schema') == dataset.SCHEMA and
            manifest.get('namespace_sha256') == dataset.source_fingerprint({})['sha256'])


def _next_output(output):
    index = 1
    while True:
        candidate = output.with_name(f'{output.name}_{index:06d}')
        if not candidate.exists():
            return candidate
        index += 1


def _read_manifest(output, resume):
    path = output / 'manifest.json'
    namespace = dataset.source_fingerprint({})['sha256']
    with dataset.manifest_lock(output):
        if path.exists():
            with path.open(encoding='utf-8') as stream:
                manifest = json.load(stream)
            if not resume or manifest.get('schema') != dataset.SCHEMA:
                raise ValueError('Existing manifest requires --resume and matching v3 schema')
            if manifest.get('namespace_sha256') != namespace:
                raise ValueError('Task/config source changed; use a new v3 output directory')
        else:
            if any(not _is_lock_file(p.name) for p in output.iterdir()):
                raise ValueError('Nonempty output without a v3 manifest cannot be resumed')
            manifest = {'schema': dataset.SCHEMA, 'namespace_sha256': namespace,
                        'source_sha256': None, 'config_sha256': None,
                        'successes': [], 'failures': []}
            dataset.atomic_json(path, manifest)
    return manifest


def _update_manifest(output, mutate):
    """Locked read-modify-write so concurrent variant collectors never lose entries."""
    with dataset.manifest_lock(output):
        with (output / 'manifest.json').open(encoding='utf-8') as stream:
            manifest = json.load(stream)
        mutate(manifest)
        dataset.atomic_json(output / 'manifest.json', manifest)
    return manifest


def _canonical_config_digest(variant, config_path=None):
    """Digest of the source config with the variant's max_ticks resolution applied.

    T2 legitimately resolves a different tick budget; a new variant whose config
    matches this canonical resolution may join a nonempty dataset.
    """
    name = '_pallet_v3_canon_config'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / 'envs/palletizing_v3/config.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    config = sys.modules[name].load_config(config_path)
    limits = config['limits']
    limits['max_ticks'] = limits.get('max_ticks_by_variant', {}).get(variant, limits['max_ticks'])
    return dataset.digest_config(config)


def _bind_provenance(manifest, task, config_path=None):
    source = dataset.source_fingerprint(task.config)['sha256']
    config = dataset.digest_config(task.config)
    if manifest['source_sha256'] is None:
        manifest['source_sha256'], manifest['config_sha256'] = source, config
    elif source != manifest['source_sha256']:
        raise ValueError('Source hash differs from dataset; mixing is forbidden')
    elif not dataset.manifest_config_matches(manifest, task.variant, config):
        if manifest['successes'] or manifest['failures']:
            if config != _canonical_config_digest(task.variant, config_path):
                raise ValueError('Config hash differs from dataset; mixing is forbidden')
    manifest.setdefault('config_sha256_by_variant', {})[task.variant] = config


def _stage_root(output, variant):
    # EpisodeWriter flushes the h5 every 60 Hz control tick; on NFS each flush is
    # a network round trip and dominates wall clock. Stage on local disk and move
    # the finished episode to the NAS raw root once per episode.
    # Shard deliveries each own a raw root named '_raw', so the basename alone
    # collides and startup rmtree would delete a concurrent line's staging.
    key = hashlib.sha256(str(Path(output).resolve()).encode()).hexdigest()[:12]
    return (Path(os.environ.get('PALLET_V3_STAGE_DIR', '/tmp')) / 'pallet_v3_pending'
            / f'{output.name}-{key}' / variant)


def _record_failure(output, manifest, variant, seed, directory, report, error):
    failed = output / 'failed' / variant / f'seed_{seed:010d}'
    failed.parent.mkdir(parents=True, exist_ok=True)
    if failed.exists():
        raise FileExistsError(f'Failed seed already exists: {failed}')
    if directory.exists():
        # The pkl cache is only needed for native publication (already done from
        # local staging); never ship tens of GB of cache to the NAS audit tree.
        shutil.rmtree(directory / '.cache', ignore_errors=True)
        # Copy under a dot-name then rename atomically: a kill mid-copy must not
        # leave a partial seed_* dir that resume validation would reject.
        tmp = failed.with_name(f'.incoming-{failed.name}')
        shutil.copytree(directory, tmp)
        os.rename(tmp, failed)
        shutil.rmtree(directory, ignore_errors=True)
    else:
        failed.mkdir()
    try:
        clean_report = dataset.json_clean(report)
    except (ValueError, TypeError) as exc:
        clean_report = {'success': False, 'error': f'Invalid report serialization: {exc}'}
    entry = {'variant': variant, 'seed': seed, 'success': False,
             'error': str(error), 'report': clean_report}
    dataset.atomic_json(failed / 'report.json', entry)
    entry['path'] = str(failed.relative_to(output))
    _update_manifest(output, lambda m: m['failures'].append(entry))
    return failed


def _recover(output, manifest, tasks):
    known = {(e['variant'], e['seed']) for e in manifest['successes']}
    if len(known) != len(manifest['successes']):
        raise ValueError('Duplicate accepted seeds in manifest')
    for entry in manifest['successes']:
        path = output / entry['path']
        expected = output / entry['variant'] / f'seed_{entry["seed"]:010d}' / 'episode.h5'
        if path.resolve() != path.absolute() or path != expected:
            raise ValueError('Unsafe or noncanonical accepted path')
        # Accepted episodes were fully read back at acceptance time; re-reading
        # multi-GB files on every resume makes startup O(dataset). Check identity
        # and provenance from attrs only.
        try:
            with h5py.File(path, 'r') as f:
                finalized = bool(f.attrs['finalized'])
                identity = (str(f.attrs['variant']), int(f.attrs['seed']))
                source_sha = str(f.attrs['source_sha256'])
                config_sha = str(f.attrs['config_sha256'])
        except OSError as exc:
            raise ValueError(f'Accepted episode unreadable: {path}: {exc}') from exc
        if not finalized or identity != (entry['variant'], entry['seed']):
            raise ValueError(f'Previously accepted episode identity mismatch: {path}')
        if source_sha != manifest['source_sha256'] or not dataset.manifest_config_matches(
                manifest, entry['variant'], config_sha):
            raise ValueError('Existing episode provenance mismatch')
    adopted = []
    for variant in tasks:
        parent = output / variant
        if parent.exists():
            for directory in sorted(parent.iterdir()):
                path = directory / 'episode.h5'
                with h5py.File(path, 'r') as source:
                    identity = (str(source.attrs['variant']), int(source.attrs['seed']))
                    finalized = bool(source.attrs['finalized'])
                    source_sha = str(source.attrs['source_sha256'])
                    config_sha = str(source.attrs['config_sha256'])
                if identity[0] != variant or directory.name != f'seed_{identity[1]:010d}':
                    raise ValueError('Success directory identity mismatch')
                if source_sha != manifest['source_sha256'] or not dataset.manifest_config_matches(
                        manifest, variant, config_sha):
                    raise ValueError('Orphan episode provenance mismatch')
                if identity in known:
                    # Accepted episodes were read back in full at acceptance time;
                    # repeating that per resume makes startup O(dataset) over NFS.
                    if not finalized:
                        raise ValueError(f'Accepted episode not finalized: {path}')
                    continue
                result = dataset.validate_episode(path)
                if not result['valid']:
                    raise ValueError(f'Unaccepted success directory: {directory}: {result["errors"]}')
                adopted.append({**result, 'path': str(path.relative_to(output))})
                known.add(identity)
    pending = output / '.pending'
    if pending.exists():
        for directory in sorted(pending.iterdir()):
            variant, seed_text = directory.name.split('_seed_')
            if variant not in tasks:
                continue
            _record_failure(output, manifest, variant, int(seed_text), directory,
                            {'success': False, 'done': False}, 'Interrupted collection quarantined on resume')
    recovered_failures = []
    failure_ids = {(e['variant'], e['seed']) for e in manifest['failures']}
    failed = output / 'failed'
    if failed.exists():
        for directory in sorted(failed.glob('T*/seed_*')):
            if directory.parent.name not in tasks:
                continue
            path = directory / 'report.json'
            if path.exists():
                with path.open(encoding='utf-8') as stream:
                    entry = json.load(stream)
            else:
                entry = {'variant': directory.parent.name, 'seed': int(directory.name[5:]),
                         'success': False, 'error': 'Interrupted failure report recovered',
                         'report': {'success': False, 'done': False}}
                dataset.atomic_json(path, entry)
            identity = (entry['variant'], entry['seed'])
            if identity not in failure_ids:
                entry['path'] = str(directory.relative_to(output))
                recovered_failures.append(entry)
                failure_ids.add(identity)

    def _apply(m):
        ids = {(e['variant'], e['seed']) for e in m['successes']}
        for entry in adopted:
            identity = (entry['variant'], entry['seed'])
            if identity not in ids:
                m['successes'].append(entry)
                ids.add(identity)
        fids = {(e['variant'], e['seed']) for e in m['failures']}
        for entry in recovered_failures:
            identity = (entry['variant'], entry['seed'])
            if identity not in fids:
                m['failures'].append(entry)
                fids.add(identity)

    return _update_manifest(output, _apply)


def _run_episode(task, writer, samples):
    """Deterministic expert replay: raw audit rows plus the streamed camera frames."""
    limit = int(task.config.get('limits', {}).get('max_ticks', 60000)) + 2
    include_depth = getattr(task, 'collect_include_depth', True)
    include_overview = getattr(task, 'collect_include_overview', False)
    for _ in range(limit):
        if task.done:
            break
        sampled = task.ticks % dataset.STRIDE == 0
        before = task.get_obs(include_images=sampled, include_depth=include_depth,
                              include_overview=include_overview)
        if sampled:
            samples.append(before)
        previous_tick = task.ticks
        task.expert_step()
        if task.ticks == previous_tick + 1:
            writer.append(before, task.last_action, task.get_obs(include_images=False))
        elif task.ticks != previous_tick or not task.done:
            raise RuntimeError('expert_step did not advance one tick or terminate')
    report = task.report()
    if not task.done:
        raise RuntimeError('Bounded control-tick budget exhausted')
    terminal = task.get_obs(include_images=True, include_depth=include_depth,
                            include_overview=include_overview)
    writer.finalize(terminal, report)
    # A motion failure can terminate without advancing the tick; if that tick
    # was just sampled, the terminal frame would duplicate its tick.
    if samples and int(samples[-1]['tick']) == int(terminal['tick']):
        samples.pop()
    samples.append(terminal)
    return report, samples


def _publish_native(raw_path, delivery, variant, index, seed, samples, report, instruction,
                    failed=False, raw_rel=None):
    """Merge the streamed frames with the original writer; validate; publish atomically.

    failed=True publishes a retained RL failure trajectory under the
    episode_XXXXXXX_failed.* naming; seed.txt tracks every published seed
    (success and failure) in ascending order.
    """
    from scripts.export_pallet_v3_native import native
    base = dataset.safe_output(delivery / variant)
    if base.exists() and any(p.is_symlink() for p in base.rglob('*')):
        raise ValueError('Symlinks in native delivery are forbidden')
    for subdir in ('data', 'video', 'instruction'):
        dataset.safe_output(base / subdir).mkdir(parents=True, exist_ok=True)
    basename = f'episode_{index:07d}' + ('_failed' if failed else '')
    hdf5_path = base / 'data' / (basename + '.hdf5')
    video_path = base / 'video' / (basename + '.mp4')
    instruction_path = base / 'instruction' / (basename + '.json')
    scene_path = base / 'scene_info.json'
    seed_path = base / 'seed.txt'
    scene = json.loads(scene_path.read_text(encoding='utf-8')) if scene_path.exists() else {}
    key = f'episode_{index}'
    if key in scene and scene[key] != report:
        raise FileExistsError(f'Existing scene report differs: {scene_path}:{key}')
    seeds = [int(token) for token in seed_path.read_text(encoding='utf-8').split()] if seed_path.exists() else []
    if seeds != sorted(seeds) or seed in seeds:
        raise FileExistsError(f'Existing native seed list conflicts: {seed_path}')
    if seeds and seed < seeds[-1]:
        raise FileExistsError('Native episode indices must follow ascending seed order; collect with increasing seeds')
    raw_digest = native.file_sha256(raw_path)
    with h5py.File(raw_path, 'r') as source:
        if str(source.attrs['instruction']) != instruction:
            raise ValueError('Raw instruction differs from requested instruction')
    staging = base / f'.native-{uuid4().hex}'
    staging.mkdir()
    try:
        candidate_hdf5 = staging / (basename + '.hdf5')
        candidate_video = staging / (basename + '.mp4')
        rows = _merge_native_frames(samples, str(candidate_hdf5), str(candidate_video), instruction)
        with h5py.File(candidate_hdf5, 'r+') as target, h5py.File(raw_path, 'r') as source:
            target.attrs.update(embodiment='single_ur5_suction', ee_semantics='binary_vacuum',
                                action_alignment='next_sample_measured_state',
                                variant=variant, seed=seed, raw_sha256=raw_digest,
                                raw_path=raw_rel or f'{RAW_DIRNAME}/{variant}/seed_{seed:010d}/episode.h5',
                                success=bool(report.get('success')),
                                source_sha256=str(source.attrs['source_sha256']),
                                config_sha256=str(source.attrs['config_sha256']))
        check = native_io.validate_native(candidate_hdf5, samples, report, instruction,
                                          require_success=not failed)
        if not check['valid'] or check['rows'] != rows:
            raise ValueError(f'Native readback rejected: {check["errors"]}')
        if native.file_sha256(raw_path) != raw_digest:
            raise ValueError('Raw episode changed during native merge')
        for candidate, target, hash_func in ((candidate_hdf5, hdf5_path, native._hdf5_digest),
                                             (candidate_video, video_path, native.file_sha256)):
            dataset.safe_output(target)
            if target.exists() and (not target.is_file() or hash_func(target) != hash_func(candidate)):
                raise FileExistsError(f'Existing native file differs; refusing overwrite: {target}')
        published = ((candidate_hdf5, hdf5_path, native._publish_file(candidate_hdf5, hdf5_path, hdf5=True)),
                     (candidate_video, video_path, native._publish_file(candidate_video, video_path)))
        # A fresh publication is a hard link to the validated candidate, so byte
        # identity is proven by the inode; re-reading tens of GB over NFS is not.
        for candidate, target, created in published:
            if created:
                source_stat, target_stat = candidate.stat(), target.stat()
                if (source_stat.st_dev, source_stat.st_ino) != (target_stat.st_dev, target_stat.st_ino):
                    raise ValueError(f'Published native file is not the validated candidate: {target}')
        native._write_instruction(instruction_path, seed, instruction)
        scene[key] = report
        dataset.atomic_json(scene_path, scene)
        native._write_seed(seed_path, seeds + [seed])
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        # The demo collector rebuilds a pkl cache here; collect streams frames instead.
        shutil.rmtree(raw_path.parent / '.cache', ignore_errors=True)
    return {'hdf5': str(hdf5_path), 'video': str(video_path), 'samples': rows}


def collect(output, tasks=VARIANTS, episodes=50, start_seed=0, max_attempts=150,
            resume=True, video=True, task_factory=make_task, config_path=None,
            delivery=None, task_name=TASK_NAME, seeds=None, count=None, sku=None,
            specs=None, include_depth=True, include_overview=False):
    """Seed-search + replay collection into the mission data layout.

    Existing datasets are appended by default (resume semantics): accepted
    seeds are skipped and native episode indices increment per variant on top
    of the existing files. An output that cannot be appended (missing/incompatible
    manifest, changed source fingerprint, or resume disabled) is never fatal:
    collection moves to the next free numbered sibling, e.g. _raw_000001.

    output is the audited raw root (data/<task_name>/_raw by default); delivery
    is data/<task_name>, whose per-variant subdirectories receive the native
    seed.txt / scene_info.json / instruction / data / video files.

    seeds: exact seed list (no search); count: carton count 5–20; sku: S/M/L
    for regular T1/T3, ignored for mixed T2/T4. specs: per-seed dicts
    {'seed', 'count'?, 'sku'?, 'mix'?, 'stress'?} overriding the scalar
    count/sku (overrides seeds). mix: T2/T4 S/M/L composition summing to
    count; stress: 0–5 jitter amplitude multiplier for failure induction.
    Unspecified defaults stay deterministic per seed: count is drawn from the
    seed RNG and sku rotates S/M/L with seed % 3. Physical failures are
    retained for RL: the finalized trajectory stays in failed/<variant>/ and
    is published natively as episode_XXXXXXX_failed.*; seed.txt lists every
    published seed (success and failure) in ascending order. Single-variant
    calls take a per-variant lock, so different variants can collect
    concurrently.
    """
    if episodes < 1 or max_attempts < 1 or not 0 <= start_seed < 2**31:
        raise ValueError('episodes/max-attempts must be positive and seed must be 31-bit')
    if not tasks or any(t not in VARIANTS for t in tasks):
        raise ValueError('Unknown task variant')
    if seeds is not None:
        seeds = tuple(seeds)
        if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or not 0 <= s < 2**31 for s in seeds):
            raise ValueError('seeds must be unique non-negative 31-bit integers')
    if count is not None and (type(count) is not int or not 5 <= count <= 20):
        raise ValueError('count must be an integer in 5-20')
    if sku is not None and sku not in ('S', 'M', 'L'):
        raise ValueError('sku must be S/M/L')
    if specs is not None:
        specs = tuple(specs)
        if not specs:
            raise ValueError('specs must be nonempty')
        seen = set()
        for spec in specs:
            if not isinstance(spec, dict) or type(spec.get('seed')) is not int or not 0 <= spec['seed'] < 2**31:
                raise ValueError('each spec needs a non-negative 31-bit integer seed')
            if spec['seed'] in seen:
                raise ValueError('spec seeds must be unique')
            seen.add(spec['seed'])
            spec_count, spec_sku = spec.get('count'), spec.get('sku')
            if spec_count is not None and (type(spec_count) is not int or not 5 <= spec_count <= 20):
                raise ValueError('spec count must be an integer in 5-20')
            if spec_sku is not None and spec_sku not in ('S', 'M', 'L'):
                raise ValueError('spec sku must be S/M/L')
            spec_mix = spec.get('mix')
            if spec_mix is not None:
                if (not isinstance(spec_mix, dict) or set(spec_mix) != {'S', 'M', 'L'}
                        or any(type(v) is not int or v < 0 for v in spec_mix.values())):
                    raise ValueError('spec mix must map S/M/L to nonnegative integers')
                if spec_count is not None and sum(spec_mix.values()) != spec_count:
                    raise ValueError('spec mix must sum to spec count')
            spec_stress = spec.get('stress')
            if spec_stress is not None and (type(spec_stress) not in (int, float)
                                            or not 0 <= spec_stress <= 5):
                raise ValueError('spec stress must be a number in 0-5')
            spec_suction = spec.get('suction_scale')
            if spec_suction is not None and (type(spec_suction) not in (int, float)
                                             or not 0 < spec_suction <= 1):
                raise ValueError('spec suction_scale must be a number in (0, 1]')
        specs = tuple(sorted(specs, key=lambda s: s['seed']))
        seeds = tuple(spec['seed'] for spec in specs)
    output = dataset.safe_output(output)
    if not _resumable(output, resume):
        raw_named = output.name == RAW_DIRNAME or output.name.startswith(RAW_DIRNAME + '_')
        if delivery is None and raw_named and output.parent != dataset.ROOT / 'data':
            # Incompatible dataset: bump the whole namespace so native delivery
            # never mixes episodes from different source/config fingerprints.
            bumped = dataset.safe_output(_next_output(output.parent)) / output.name
        else:
            bumped = dataset.safe_output(_next_output(output))
        print(f'Output {output} cannot be appended; collecting into {bumped}', flush=True)
        output = bumped
    if delivery is None:
        delivery = output.parent if output.name == RAW_DIRNAME or output.name.startswith(RAW_DIRNAME + '_') else output / 'native'
    delivery = dataset.safe_output(delivery)
    if delivery == output or delivery.is_relative_to(output):
        raise ValueError('Native delivery must not sit inside the raw collection namespace')
    if not str(task_name).replace('_', '').isalnum() or task_name in ('palletizing', 'palletizing_v2', 'v2'):
        raise ValueError('task-name must be a safe new task namespace')
    with dataset.collection_lock(output, resume, variant=tasks[0] if len(tasks) == 1 else None) as output:
        if any(p.is_symlink() for p in output.rglob('*')):
            raise ValueError('Symlinks anywhere in collection output are forbidden')
        manifest = _read_manifest(output, resume)
        manifest = _recover(output, manifest, tasks)
        import fcntl
        import itertools
        delivery.mkdir(parents=True, exist_ok=True)
        spec_map = {s['seed']: s for s in specs} if specs is not None else {}
        for variant in tasks:
            native_lock = delivery / f'.native-export-{variant}.lock'
            lock_fd = os.open(native_lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            try:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise RuntimeError(f'Native delivery is already locked: {delivery} ({variant})') from exc
                stage = _stage_root(output, variant)
                shutil.rmtree(stage, ignore_errors=True)
                stage.mkdir(parents=True, exist_ok=True)
                for parent in (output / variant, output / 'failed' / variant):
                    for leftover in parent.glob('.incoming-*'):
                        shutil.rmtree(leftover, ignore_errors=True)
                # A killed publisher leaves its multi-GB native staging behind.
                for leftover in (delivery / variant).glob('.native-*'):
                    shutil.rmtree(leftover, ignore_errors=True)
                accepted = sum(e['variant'] == variant for e in manifest['successes'])
                retained = sum(e['variant'] == variant and bool(e.get('retained')) for e in manifest['failures'])
                # Explicit seed lists are incremental work orders: the namespace may
                # already hold successes, so cap at start + len(seeds), not len(seeds).
                goal = accepted + len(seeds) if seeds is not None else episodes
                candidates = iter(seeds) if seeds is not None else itertools.count(start_seed)
                attempts = 0
                for seed in candidates:
                    if accepted >= goal or seed >= 2**31 or (seeds is None and attempts >= max_attempts):
                        break
                    name = f'seed_{seed:010d}'
                    pending = stage / name
                    target = output / variant / name
                    failed = output / 'failed' / variant / name
                    if target.exists() or failed.exists() or pending.exists():
                        print(f'{variant} seed={seed}: skipped (seed already collected or failed)', flush=True)
                        continue
                    pending.parent.mkdir(parents=True, exist_ok=True)
                    pending.mkdir()
                    task, writer, report = None, None, {'success': False, 'done': False}
                    samples, instruction, fatal, recorded = [], None, False, False
                    try:
                        spec = spec_map.get(seed, {})
                        extra = {}
                        if variant in ('T2', 'T4') and spec.get('mix') is not None:
                            extra['mix'] = spec['mix']
                        if spec.get('stress') is not None:
                            extra['stress'] = spec['stress']
                        if spec.get('suction_scale') is not None:
                            extra['suction_scale'] = spec['suction_scale']
                        task = task_factory(variant=variant, seed=seed, render=True, config_path=config_path,
                                            count=spec.get('count', count),
                                            sku=spec.get('sku', sku) if variant in ('T1', 'T3') else None,
                                            **extra)
                        task.collect_include_depth = include_depth
                        task.collect_include_overview = include_overview
                        try:
                            manifest = _update_manifest(output, lambda m: _bind_provenance(m, task, config_path))
                        except ValueError:
                            fatal = True
                            raise
                        writer = dataset.EpisodeWriter(pending / 'episode.h5', task)
                        report, samples = _run_episode(task, writer, samples)
                        writer.close()
                        writer = None
                        success = bool(report.get('success')) and report.get('audit', {}).get('passed')
                        if video:
                            dataset.export_videos(pending / 'episode.h5')
                        result = dataset.validate_episode(pending / 'episode.h5', require_success=success)
                        if not result['valid']:
                            raise ValueError(f'Episode readback rejected: {result["errors"]}')
                        if result['source_sha256'] != manifest['source_sha256'] or not dataset.manifest_config_matches(
                                manifest, variant, result['config_sha256']):
                            fatal = True
                            raise ValueError('Episode source/config changed during collection')
                        dataset.atomic_json(pending / 'report.json', {'report': report, 'validation': result})
                        instruction = samples[0]['instruction']
                        native_data = delivery / variant / 'data'
                        existing_indices = ([int(p.stem.split('_')[1]) for p in native_data.glob('episode_*.hdf5')]
                                            if native_data.exists() else [])
                        native_index = max(existing_indices, default=-1) + 1
                        if success:
                            target.parent.mkdir(parents=True, exist_ok=True)
                            # Copy raw to NAS under a dot-name, rename atomically, then
                            # publish from the LOCAL pending so the multi-GB merge
                            # inputs never come back over NFS.
                            tmp = target.with_name(f'.incoming-{name}')
                            shutil.copytree(pending, tmp)
                            os.rename(tmp, target)
                            result['path'] = str((target / 'episode.h5').relative_to(output))
                            published = _publish_native(pending / 'episode.h5', delivery, variant, native_index,
                                                        seed, samples, report, instruction,
                                                        raw_rel=f'{output.name}/{result["path"]}')
                            result['native'] = published
                            manifest = _update_manifest(output, lambda m: m['successes'].append(result))
                            accepted += 1
                            print(f'{variant} seed={seed}: accepted {accepted}/{goal}', flush=True)
                        else:
                            failure_code = (report.get('failure') or {}).get('code')
                            if not _is_physical_failure(report):
                                # Program/expert/validation artifact: quarantine in raw
                                # failed/ for audit but never publish as RL failure data.
                                _record_failure(output, manifest, variant, seed, pending, report,
                                                f'Non-physical failure not retained: {failure_code}')
                                recorded = True
                                print(f'{variant} seed={seed}: FAILED-NOT-RETAINED code={failure_code} '
                                      '(program/expert artifact, excluded from delivery)', file=sys.stderr, flush=True)
                            else:
                                # Retained RL failure: publish from LOCAL pending, then
                                # quarantine the raw episode.
                                raw_rel = f'{output.name}/failed/{variant}/{name}/episode.h5'
                                published = _publish_native(pending / 'episode.h5', delivery, variant, native_index,
                                                            seed, samples, report, instruction,
                                                            failed=True, raw_rel=raw_rel)
                                failed_dir = _record_failure(output, manifest, variant, seed, pending, report,
                                                             f'Physical task rejected: {report.get("failure")}')
                                recorded = True

                                def _attach(m):
                                    for entry in reversed(m['failures']):
                                        if entry['variant'] == variant and entry['seed'] == seed:
                                            entry['native'] = published
                                            entry['retained'] = True
                                            break

                                manifest = _update_manifest(output, _attach)
                                retained += 1
                                print(f'{variant} seed={seed}: FAILED-RETAINED {retained} (kept for RL)', flush=True)
                    except Exception as exc:
                        if writer is not None:
                            writer.close()
                        if task is not None:
                            try:
                                report = task.report()
                            except Exception as report_error:
                                report = {'success': False, 'report_error': str(report_error)}
                        if target.exists():
                            raise RuntimeError('Episode published but manifest update failed; resume to recover') from exc
                        if not recorded:
                            _record_failure(output, manifest, variant, seed, pending, report,
                                            f'{type(exc).__name__}: {exc}')
                        print(f'{variant} seed={seed}: FAILED {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
                        if fatal:
                            raise
                    finally:
                        if task is not None:
                            try:
                                task.close_env()
                            except Exception as exc:
                                print(f'close_env failed for {variant}/{seed}: {exc}', file=sys.stderr)
                        if pending.exists():
                            shutil.rmtree(pending, ignore_errors=True)
                    attempts += 1
            finally:
                os.close(lock_fd)
        with (output / 'manifest.json').open(encoding='utf-8') as stream:
            manifest = json.load(stream)
        counts = {v: sum(e['variant'] == v for e in manifest['successes']) for v in tasks}
        retained_counts = {v: sum(e['variant'] == v and bool(e.get('retained')) for e in manifest['failures'])
                           for v in tasks}
        goal = len(seeds) if seeds is not None else episodes
        return {'schema': dataset.SCHEMA, 'counts': counts, 'retained_failures': retained_counts,
                'complete': all(counts[v] >= goal for v in tasks), 'failures': len(manifest['failures']),
                'raw_root': str(output), 'delivery_root': str(delivery)}


def main():
    parser = argparse.ArgumentParser(description='Collect v3 UR5 expert episodes into data/<task_name>/<variant>/ (RoboTwin native format)')
    parser.add_argument('--task', choices=(*VARIANTS, 'all'), default='all', help='task_type: T1–T4 variant')
    parser.add_argument('--task-name', default=TASK_NAME)
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--start-seed', type=int, default=0)
    parser.add_argument('--max-attempts', type=int, default=150)
    parser.add_argument('--data-root', default=str(ROOT / 'data'), help='Mission data root; native files go to <data-root>/<task-name>/<variant>/')
    parser.add_argument('--output', default=None, help='Audited raw root (default <data-root>/<task-name>/_raw)')
    parser.add_argument('--delivery-root', default=None, help='Native delivery root (default <data-root>/<task-name>)')
    parser.add_argument('--resume', action='store_true', default=True,
                        help='append to an existing dataset (default behaviour; kept for compatibility)')
    parser.add_argument('--no-video', action='store_true')
    parser.add_argument('--no-depth', action='store_true',
                        help='Skip depth capture/storage (RGB-only native); convert then runs RGB-only')
    parser.add_argument('--overview', action='store_true',
                        help='Also capture the overview camera into native hdf5 (cam_third_view) and overview mp4')
    parser.add_argument('--config-path')
    parser.add_argument('--seed', default=None,
                        help='Explicit comma-separated seeds, e.g. 0,3,7 (exact replay, no search; overrides --episodes/--start-seed)')
    parser.add_argument('--count', type=int, default=None,
                        help='Carton count 5-20 for every episode (default: deterministic random per seed; mixed T2/T4 layouts cap at 12)')
    parser.add_argument('--sku', choices=('S', 'M', 'L'), default=None,
                        help='Regular T1/T3 carton SKU (default: rotates S/M/L with seed %% 3); ignored for mixed T2/T4')
    args = parser.parse_args()
    seeds = tuple(int(token) for token in args.seed.split(',')) if args.seed else None
    data_root = Path(args.data_root)
    delivery = Path(args.delivery_root) if args.delivery_root else data_root / args.task_name
    output = Path(args.output) if args.output else delivery / RAW_DIRNAME
    try:
        result = collect(output, VARIANTS if args.task == 'all' else (args.task,), args.episodes,
                         args.start_seed, args.max_attempts, args.resume, not args.no_video,
                         config_path=args.config_path, delivery=delivery, task_name=args.task_name,
                         seeds=seeds, count=args.count, sku=args.sku,
                         include_depth=not args.no_depth, include_overview=args.overview)
        print(dataset.json_text(result))
        return 0 if result['complete'] else 2
    except Exception as exc:
        parser.exit(2, f'Collection error: {type(exc).__name__}: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())