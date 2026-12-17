"""Opt-in expert-trajectory collection inside the demo, in the script's format.

Mirrors scripts/collect_pallet_v3.py: streaming 60 Hz raw audit rows through
dataset.EpisodeWriter, then the reference pkl merge into the native delivery.
The pkl cache is rebuilt from the finished raw h5 in a separate publish
process, so the demo server never holds a whole episode of images in RAM.
"""

import contextlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import traceback

import h5py

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import collect_pallet_v3 as collect_script

dataset = collect_script.dataset
native_io = collect_script.native_io


class CollectionError(RuntimeError):
    pass


class _LazySamples:
    """raw-h5-backed observation sequence so validate_native stays memory-bounded."""

    def __init__(self, raw_path, count):
        self._source = h5py.File(raw_path, 'r')
        self._count = count
        # Terminal tick is the true action-row count, not (count-1)*STRIDE:
        # episodes can end between camera ticks or stall on a sampled tick.
        self._rows = len(self._source['actions'])

    def __len__(self):
        return self._count

    def __getitem__(self, index):
        if not 0 <= index < self._count:
            raise IndexError(index)
        if index == self._count - 1:
            return _observation(self._source, self._rows, index, terminal=True)
        return _observation(self._source, index * dataset.STRIDE, index)

    def close(self):
        self._source.close()


def _observation(source, tick, row, terminal=False):
    group = 'terminal' if terminal else 'observations'
    obs = {'tick': tick, 'instruction': str(source.attrs['instruction']),
           'variant': str(source.attrs['variant'])}
    for key in ('qpos', 'vacuum', 'tcp_pose'):
        obs[key] = source[f'{group}/{key}'][()] if terminal else source[f'{group}/{key}'][tick]
    obs['cameras'] = {}
    for name in dataset.CAMERAS:
        camera = source[f'terminal/cameras/{name}'] if terminal else source[f'cameras/{name}']
        obs['cameras'][name] = {key: (camera[key][()] if terminal else camera[key][row])
                                for key in ('rgb', 'depth_m', 'intrinsics',
                                            'world_from_camera_gl', 'camera_from_world_cv')}
    return obs


def rebuild_cache(raw_path):
    """Regenerate the reference pkl rows losslessly from the audited raw h5."""
    cache = Path(raw_path).parent / '.cache'
    cache.mkdir(exist_ok=True)
    with h5py.File(raw_path, 'r') as source:
        rows = len(source['actions'])
        count = 0
        for row, tick in enumerate(range(0, rows, dataset.STRIDE)):
            obs = _observation(source, tick, row)
            with (cache / f'{count:07d}.pkl').open('xb') as stream:
                pickle.dump(native_io.native_frame(obs), stream)
            count += 1
        terminal = _observation(source, rows, count, terminal=True)
        with (cache / f'{count:07d}.pkl').open('xb') as stream:
            pickle.dump(native_io.native_frame(terminal), stream)
    return cache, count + 1


def publish_main(argv):
    raw_path, delivery, variant, index, seed, instruction = argv
    raw_path = Path(raw_path)
    delivery = dataset.safe_output(delivery)
    cache, count = rebuild_cache(raw_path)
    samples = _LazySamples(raw_path, count)
    with h5py.File(raw_path, 'r') as source:
        report = json.loads(str(source.attrs['report_json']))
    lock_path = delivery / '.native-export.lock'
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        import fcntl
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Native delivery is already locked: {delivery}') from exc
        published = collect_script._publish_native(raw_path, delivery, variant, int(index),
                                                   int(seed), samples, report, instruction)
        dataset.atomic_json(raw_path.parent / 'native-publish.json', published)
    finally:
        samples.close()
        os.close(fd)
    return 0


class TrajectoryCollector:
    def __init__(self, task, delivery, run_id):
        self.run_id = run_id
        self.variant, self.seed, self.count = task.variant, int(task.seed), int(task.count)
        self.status, self.error, self.reason = 'idle', None, None
        self.rows, self.index, self.native, self.suggested_seed = 0, None, None, None
        self._writer = self._stack = self._child = self._log = None
        self._pending = self._target = self._manifest = self._result = None
        self._output = self._delivery = None
        try:
            self._start(task, delivery)
        except Exception as exc:
            self._fail(exc)

    def _start(self, task, delivery):
        self._delivery = dataset.safe_output(delivery)
        self._output = self._delivery / collect_script.RAW_DIRNAME
        self._stack = contextlib.ExitStack()
        self._stack.enter_context(dataset.collection_lock(self._output, resume=True))
        manifest = collect_script._read_manifest(self._output, True)
        # Bind before quarantining residue: an empty dataset may rebind, but
        # quarantine entries would otherwise make it look non-empty.
        collect_script._bind_provenance(manifest, task)
        dataset.atomic_json(self._output / 'manifest.json', manifest)
        pending_root = self._output / '.pending'
        if pending_root.exists():
            for directory in sorted(pending_root.iterdir()):
                variant, seed_text = directory.name.split('_seed_')
                collect_script._record_failure(self._output, manifest, variant, int(seed_text),
                                               directory, {'success': False, 'done': False},
                                               'Interrupted collection quarantined on resume')
        known = {(e['variant'], e['seed']) for e in manifest['successes']}
        if len(known) != len(manifest['successes']):
            raise CollectionError('Duplicate accepted seeds in manifest')
        used = known | {(e['variant'], e['seed']) for e in manifest['failures']}
        name = f'seed_{self.seed:010d}'
        if ((self.variant, self.seed) in used or (self._output / self.variant / name).exists()
                or (self._output / 'failed' / self.variant / name).exists()
                or (pending_root / f'{self.variant}_{name}').exists()):
            self.suggested_seed = max([s for v, s in used if v == self.variant] + [self.seed]) + 1
            raise CollectionError(f'seed {self.seed} is already used for {self.variant}; '
                                  f'collect with seed {self.suggested_seed} or higher')
        seed_path = self._delivery / self.variant / 'seed.txt'
        seeds = ([int(t) for t in seed_path.read_text(encoding='utf-8').split()]
                 if seed_path.exists() else [])
        if seeds and (self.seed in seeds or self.seed < seeds[-1]):
            self.suggested_seed = seeds[-1] + 1
            raise CollectionError(f'native seeds must increase; next free seed is {self.suggested_seed}')
        self.index = sum(e['variant'] == self.variant for e in manifest['successes'])
        self._manifest = manifest
        self._pending = pending_root / f'{self.variant}_{name}'
        self._pending.parent.mkdir(parents=True, exist_ok=True)
        self._pending.mkdir()
        self._target = self._output / self.variant / name
        self._writer = dataset.EpisodeWriter(self._pending / 'episode.h5', task)
        self.status = 'collecting'

    def append_tick(self, task):
        if self.status != 'collecting':
            raise CollectionError('Collector is not active')
        sampled = task.ticks % dataset.STRIDE == 0
        before = task.get_obs(include_images=sampled)
        previous = task.ticks
        task.expert_step()
        if task.ticks == previous + 1:
            self._writer.append(before, task.last_action, task.get_obs(include_images=False))
            self.rows = self._writer.rows
        elif task.ticks != previous or not task.done:
            raise RuntimeError('expert_step did not advance one tick or terminate')

    def finish(self, task, reason):
        if self.status != 'collecting':
            return
        self.reason = str(reason)
        try:
            terminal = task.get_obs(include_images=True)
            report = task.report()
            self._writer.finalize(terminal, report)
            self._writer.close()
            self._writer = None
            if not (reason == 'complete' and report.get('success')
                    and report.get('audit', {}).get('passed') is True):
                message = report.get('failure') or f'interrupted:{reason}'
                collect_script._record_failure(self._output, self._manifest, self.variant,
                                               self.seed, self._pending, report,
                                               f'{reason}: {message}')
                self.status = 'partial'
                self._release()
                return
            dataset.export_videos(self._pending / 'episode.h5')
            result = dataset.validate_episode(self._pending / 'episode.h5')
            if not result['valid']:
                raise CollectionError(f'Episode readback rejected: {result["errors"]}')
            if (result['source_sha256'] != self._manifest['source_sha256']
                    or not dataset.manifest_config_matches(self._manifest, self.variant,
                                                           result['config_sha256'])):
                raise CollectionError('Episode source/config changed during collection')
            dataset.atomic_json(self._pending / 'report.json', {'report': report, 'validation': result})
            self._target.parent.mkdir(parents=True, exist_ok=True)
            os.rename(self._pending, self._target)
            result['path'] = str((self._target / 'episode.h5').relative_to(self._output))
            self._result = result
            self._manifest['successes'].append(result)
            dataset.atomic_json(self._output / 'manifest.json', self._manifest)
            self._log = (self._target / 'native-publish.log').open('wb')
            self._child = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), '--publish',
                 str(self._target / 'episode.h5'), str(self._delivery), self.variant,
                 str(self.index), str(self.seed), str(terminal['instruction'])],
                stdout=self._log, stderr=subprocess.STDOUT, start_new_session=True)
            self.status = 'publishing'
        except Exception as exc:
            self._fail(exc, task)

    def poll(self):
        if self.status != 'publishing' or self._child is None:
            return
        code = self._child.poll()
        if code is None:
            return
        self._child = None
        if self._log is not None:
            self._log.close()
            self._log = None
        result_path = self._target / 'native-publish.json'
        if code == 0 and result_path.exists():
            self.native = json.loads(result_path.read_text(encoding='utf-8'))
            self._result['native'] = self.native
            dataset.atomic_json(self._output / 'manifest.json', self._manifest)
            self.status = 'ready'
        else:
            self.error = (f'Native publish exited {code}; raw episode is kept, see '
                          f'native-publish.log and scripts/export_pallet_v3_native.py')
            self.status = 'error'
        self._release()

    def _fail(self, exc, task=None):
        self.error = f'{type(exc).__name__}: {exc}'
        if self._writer is not None:
            try:
                self._writer.close()
            except Exception:
                pass
            self._writer = None
        if self._pending is not None and self._pending.exists() and self._manifest is not None:
            try:
                report = task.report() if task is not None else {'success': False, 'done': False}
            except Exception:
                report = {'success': False, 'done': False}
            try:
                collect_script._record_failure(self._output, self._manifest, self.variant,
                                               self.seed, self._pending, report, self.error)
            except Exception:
                pass
        self.status = 'error'
        self._release()

    def _release(self):
        if self._stack is not None:
            try:
                self._stack.close()
            except Exception:
                pass
            self._stack = None

    def snapshot(self):
        return {'status': self.status, 'error': self.error, 'run_id': self.run_id,
                'variant': self.variant, 'seed': self.seed, 'index': self.index,
                'rows': self.rows, 'camera_frames': self.rows // dataset.STRIDE + 1 if self.rows else 0,
                'reason': self.reason, 'suggested_seed': self.suggested_seed,
                'partial': self.reason is not None and self.reason != 'complete',
                'raw_path': str(self._target / 'episode.h5') if self._target and self._target.exists()
                else (str(self._pending / 'episode.h5') if self._pending else None),
                'native': self.native}

    def __del__(self):
        if getattr(self, 'status', None) in ('collecting', 'publishing'):
            if getattr(self, '_writer', None) is not None:
                try:
                    self._writer.close()
                except Exception:
                    pass
            self._release()


if __name__ == '__main__':
    if len(sys.argv) == 8 and sys.argv[1] == '--publish':
        try:
            raise SystemExit(publish_main(sys.argv[2:]))
        except SystemExit:
            raise
        except Exception:
            traceback.print_exc()
            raise SystemExit(1)
    raise SystemExit('usage: collection.py --publish RAW DELIVERY VARIANT INDEX SEED INSTRUCTION')