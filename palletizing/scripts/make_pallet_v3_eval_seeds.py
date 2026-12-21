#!/usr/bin/env python
"""Extract the per-variant training-seed union and canonical scene specs for the
new palletizing_v3 evaluation contract (5 fixed + 5 random per T1..T4).

Reads only on-disk conversion.json records plus the task config -- no simulation,
no GPU. Run with the RoboTwin_py310 interpreter. This replaces the archived
102-episode manifest builder (eval_script_backup_20261216/).

Fixed scenes are an equidistant draw from the clean (stress==1.0, suction==1.0)
training-seed union; random scenes are generated on site by the eval entry and
are NOT enumerated here. The seed union also feeds the random-exclusion set.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# collect_pallet_v3 loads dataset.py privately (importlib), so importing it does
# not trigger the envs.__init__ SAPIEN bootstrap -- same path the old builder used.
from scripts.collect_pallet_v3 import dataset, VARIANTS

DATA = ROOT / 'lerobot_data'
TRAINING_DATA = DATA / 'palletizing_v1216_nodepth_overview'
SEEDS = ROOT / 'seeds'

# Priority order: base first, then dagger, then ext. Used both as the dedupe
# tiebreak and as provenance. Every source carries all four variants.
SOURCES = (
    'palletizing_v3_ndov',
    'palletizing_v3_dagger_d005_ndov',
    'palletizing_v3_dagger_d010_ndov',
    'palletizing_v3_dagger_d015_ndov',
    'palletizing_v3_ext_d025_ndov',
    'palletizing_v3_ext_d040_ndov',
    'palletizing_v3_ext_s20_ndov',
    'palletizing_v3_ext_s30_ndov',
)

FIXED_PER_VARIANT = 5
EXPECTED_UNION = {'T1': 51, 'T2': 52, 'T3': 59, 'T4': 46}


def live_fingerprint(config_path=None):
    from envs.palletizing_v3.config import load_config
    config = load_config(config_path)
    return dataset.source_fingerprint(config)['sha256']


def is_clean(report):
    return report.get('stress') == 1.0 and report.get('suction_scale') == 1.0


def spec_from_report(episode, source):
    """Canonical scene spec, mirroring the archived builder's _spec_from_report.

    The dict drives make_task(variant=..., **spec) verbatim (seed/count/sku|mix/
    stress/suction_scale); the expected_* / raw_audit / source fields are
    provenance for the fixed-scene reproduction gate.
    """
    report = episode['report']
    attributes = episode.get('attributes') or {}
    variant = report['variant']
    spec = {
        'variant': variant,
        'seed': int(episode['seed']),
        'count': int(report['count']),
        'stress': float(report['stress']),
        'suction_scale': float(report['suction_scale']),
        'expected_counts': report['counts'],
        'expected_jitter': report.get('jitter'),
        'expected_source_sha256': attributes.get('source_sha256'),
        'raw_audit': attributes.get('raw_path'),
        'source': source,
        'fixed_eligible': is_clean(report),
    }
    if variant in ('T1', 'T3'):
        nonzero = [k for k, v in report['counts'].items() if v]
        if len(nonzero) != 1:
            raise ValueError(f'{variant} seed={spec["seed"]} counts are not single-SKU: {report["counts"]}')
        spec['sku'] = nonzero[0]
    else:
        spec['mix'] = {k: int(report['counts'][k]) for k in ('S', 'M', 'L')}
    return spec


def canonical_key(candidate):
    """Prefer the base source, then a clean (un-induced) row, then source order."""
    source, episode = candidate
    return (
        0 if source == SOURCES[0] else 1,
        0 if is_clean(episode['report']) else 1,
        SOURCES.index(source),
    )


def fixed_indices(n, want=FIXED_PER_VARIANT):
    if n < want:
        raise ValueError(f'Only {n} eligible seeds, need {want}')
    return [round(i * (n - 1) / (want - 1)) for i in range(want)]


def build(config_path=None, fixed_per_variant=FIXED_PER_VARIANT):
    live = live_fingerprint(config_path)

    # variant -> seed -> [(source, episode), ...]
    rows = {v: {} for v in VARIANTS}
    fingerprints = set()
    source_counts = {s: {v: 0 for v in VARIANTS} for s in SOURCES}
    for source in SOURCES:
        for variant in VARIANTS:
            path = DATA / source / variant / 'conversion.json'
            if not path.exists():
                raise FileNotFoundError(f'Missing conversion source: {path}')
            conv = json.loads(path.read_text(encoding='utf-8'))
            for episode in conv['episodes']:
                attributes = episode.get('attributes') or {}
                fingerprints.add(attributes.get('source_sha256'))
                seed = int(episode['seed'])
                rows[variant].setdefault(seed, []).append((source, episode))
                source_counts[source][variant] += 1

    # Fingerprint gate: every row must carry the live sacred-source fingerprint,
    # otherwise the retained scenes can no longer be reproduced bit-exactly.
    if fingerprints != {live}:
        raise ValueError(
            f'Fingerprint gate failed: data source_sha256={sorted(fingerprints)} '
            f'!= live={live}; the sacred env/config sources have drifted')

    specs, provenance_variants = {}, {}
    for variant in VARIANTS:
        canonical = {}
        for seed, candidates in rows[variant].items():
            best = min(candidates, key=canonical_key)
            canonical[seed] = spec_from_report(best[1], best[0])
        union = sorted(canonical)
        if len(union) != EXPECTED_UNION[variant]:
            raise ValueError(f'{variant} union={len(union)} != expected {EXPECTED_UNION[variant]}')

        eligible = [s for s in union if canonical[s]['fixed_eligible']]
        idx = fixed_indices(len(eligible), fixed_per_variant)
        fixed_seeds = [eligible[i] for i in idx]
        for s in fixed_seeds:
            spec = canonical[s]
            if not (spec['stress'] == 1.0 and spec['suction_scale'] == 1.0):
                raise ValueError(f'{variant} fixed seed={s} is not clean: {spec}')

        specs[variant] = {str(s): canonical[s] for s in union}
        provenance_variants[variant] = {
            'union_count': len(union),
            'clean_count': len(eligible),
            'fixed_rule': 'equidistant over ascending clean-eligible seed union',
            'fixed_indices': idx,
            'fixed_seeds': fixed_seeds,
        }

    provenance = {
        'schema': 'pallet_v3_eval_seeds/v1',
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'training_data': str(TRAINING_DATA.relative_to(ROOT)),
        'source_fingerprint': live,
        'sources': list(SOURCES),
        'source_episode_counts': source_counts,
        'fixed_per_variant': fixed_per_variant,
        'variants': provenance_variants,
    }
    return specs, provenance


def write_outputs(specs, provenance, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for variant in VARIANTS:
        union = sorted(int(s) for s in specs[variant])
        (out_dir / f'{variant}_seed.txt').write_text(
            '\n'.join(str(s) for s in union) + '\n', encoding='utf-8')
        (out_dir / f'{variant}_specs.json').write_text(
            json.dumps(specs[variant], indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    (out_dir / 'provenance.json').write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-path', default=None, help='Sacred task config (default: load_config(None))')
    parser.add_argument('--out', default=str(SEEDS), help='Output directory (default: <root>/seeds)')
    parser.add_argument('--fixed-per-variant', type=int, default=FIXED_PER_VARIANT)
    args = parser.parse_args()

    specs, provenance = build(args.config_path, args.fixed_per_variant)
    out_dir = Path(args.out)
    write_outputs(specs, provenance, out_dir)

    print(f'live source_fingerprint: {provenance["source_fingerprint"]}')
    for variant in VARIANTS:
        pv = provenance['variants'][variant]
        print(f'{variant}: union={pv["union_count"]} clean={pv["clean_count"]} '
              f'fixed_seeds={pv["fixed_seeds"]}')
    print(f'wrote {out_dir}/T*_seed.txt, T*_specs.json, provenance.json')


if __name__ == '__main__':
    main()