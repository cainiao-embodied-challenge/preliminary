"""Append a disjoint-seed-band shard delivery into the main palletizing_v3 delivery.

One variant quota can be filled by two concurrent lines that own disjoint seed
bands and separate delivery/raw roots. When the shard band lies entirely above
the main band the merge is a pure append: main episodes keep their indices and
only shard files are renamed. Episode bytes are never rewritten. The shard raw
root moves into a free main namespace and the natives' raw_path attrs follow it,
because those attrs are relative to the delivery root, not to the shard.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

import h5py

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location('pallet_v3_merge_dataset', ROOT / 'envs/palletizing_v3/dataset.py')
dataset = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = dataset
_spec.loader.exec_module(dataset)

SUBDIRS = (('data', '.hdf5'), ('video', '.mp4'), ('instruction', '.json'))


def _read(base):
    seeds = [int(t) for t in (base / 'seed.txt').read_text(encoding='utf-8').split()]
    scene = json.loads((base / 'scene_info.json').read_text(encoding='utf-8'))
    files = sorted((base / 'data').glob('episode_*.hdf5'))
    stems = [p.stem for p in files]
    indices = [int(s.split('_')[1]) for s in stems]
    if indices != list(range(len(files))):
        raise ValueError(f'Episode indices are not contiguous: {base}')
    if seeds != sorted(set(seeds)) or len(seeds) != len(files):
        raise ValueError(f'Seed list is not ascending/unique/complete: {base}')
    if set(scene) != {f'episode_{i}' for i in indices}:
        raise ValueError(f'scene_info keys do not match episodes: {base}')
    for i, stem in enumerate(stems):
        failed = stem.endswith('_failed')
        if bool(scene[f'episode_{i}'].get('success')) == failed:
            raise ValueError(f'success flag disagrees with _failed naming: {base}/{stem}')
        if int(scene[f'episode_{i}']['seed']) != seeds[i]:
            raise ValueError(f'scene_info seed disagrees with seed.txt: {base}/{stem}')
        for sub, ext in SUBDIRS:
            if not (base / sub / (stem + ext)).is_file():
                raise ValueError(f'Missing {sub} file: {base}/{stem}{ext}')
    return {'seeds': seeds, 'scene': scene, 'stems': stems, 'files': files}


def _audit(base, expected):
    state = _read(base)
    if state['seeds'] != expected:
        raise ValueError(f'Merged seed list differs from plan: {base}')
    for i, seed in enumerate(expected):
        stem = state['stems'][i]
        with h5py.File(base / 'data' / (stem + '.hdf5'), 'r') as source:
            if int(source.attrs['seed']) != seed:
                raise ValueError(f'Native seed attr mismatch after merge: {stem}')
    return state


def merge(main_base, shard_base, variant, dry_run=False):
    main, shard = main_base / variant, shard_base / variant
    target, source = _read(main), _read(shard)
    if not source['seeds']:
        raise ValueError('Shard delivery is empty; nothing to merge')
    if target['seeds'] and max(target['seeds']) >= min(source['seeds']):
        raise ValueError('Shard seed band must lie entirely above the main band for an append merge')
    offset = len(target['seeds'])
    plan = []
    for j, stem in enumerate(source['stems']):
        suffix = '_failed' if stem.endswith('_failed') else ''
        new_stem = f'episode_{offset + j:07d}{suffix}'
        for sub, ext in SUBDIRS:
            destination = main / sub / (new_stem + ext)
            if destination.exists():
                raise FileExistsError(f'Merge destination already exists: {destination}')
        plan.append((stem, new_stem, offset + j, source['seeds'][j]))
    raw_source = shard_base / '_raw'
    namespace, raw_paths = None, {}
    if raw_source.is_dir():
        index = 1
        while (main_base / f'_raw_{index:06d}').exists():
            index += 1
        namespace = f'_raw_{index:06d}'
        for stem, _, _, _ in plan:
            with h5py.File(shard / 'data' / (stem + '.hdf5'), 'r') as source_h5:
                raw_path = str(source_h5.attrs['raw_path'])
            if not raw_path.startswith('_raw/') or not (raw_source / raw_path[5:]).is_file():
                raise ValueError(f'Shard raw episode missing for provenance: {stem}: {raw_path}')
            raw_paths[stem] = raw_path[5:]
    merged_seeds = target['seeds'] + source['seeds']
    seed_path = main / 'seed.txt'
    scene_path = main / 'scene_info.json'
    # Preflight every metadata write before touching a single episode file, so a
    # rejected path can never leave half-renamed episodes behind.
    dataset.safe_output(seed_path)
    dataset.safe_output(scene_path)
    scene = dict(target['scene'])
    for stem, new_stem, index, seed in plan:
        scene[f'episode_{index}'] = source['scene'][f'episode_{index - offset}']
    print(json.dumps({'variant': variant, 'main': len(target['seeds']), 'shard': len(plan),
                      'offset': offset, 'total': len(merged_seeds), 'raw_namespace': namespace,
                      'dry_run': dry_run}, sort_keys=True))
    if dry_run:
        for stem, new_stem, index, seed in plan:
            print(f'  {stem} -> {new_stem} (seed {seed})')
        return {'merged': 0, 'total': len(target['seeds'])}
    for stem, new_stem, index, seed in plan:
        for sub, ext in SUBDIRS:
            os.rename(shard / sub / (stem + ext), main / sub / (new_stem + ext))
    if namespace:
        os.rename(raw_source, main_base / namespace)
        for stem, new_stem, _, _ in plan:
            path = main / 'data' / (new_stem + '.hdf5')
            with h5py.File(path, 'r+') as handle:
                handle.attrs['raw_path'] = f'{namespace}/{raw_paths[stem]}'
            if not (main_base / f'{namespace}/{raw_paths[stem]}').is_file():
                raise ValueError(f'Relocated raw episode unreadable: {new_stem}')
    temporary = seed_path.with_name(seed_path.name + f'.tmp-{os.getpid()}')
    temporary.write_text(''.join(f'{seed} ' for seed in merged_seeds), encoding='utf-8')
    os.replace(temporary, seed_path)
    dataset.atomic_json(scene_path, scene)
    state = _audit(main, merged_seeds)
    failed = sum(s.endswith('_failed') for s in state['stems'])
    print(json.dumps({'merged': len(plan), 'total': len(state['seeds']),
                      'success': len(state['seeds']) - failed, 'failed': failed}, sort_keys=True))
    return {'merged': len(plan), 'total': len(state['seeds'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--main', default=str(ROOT / 'data/palletizing_v3'))
    parser.add_argument('--shard', default=str(ROOT / 'data/_shardB/palletizing_v3'))
    parser.add_argument('--variant', default='T2')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    merge(Path(args.main), Path(args.shard), args.variant, dry_run=args.dry_run)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())