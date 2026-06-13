"""
Aggregate the 5-variant ablation into journal-ready tables (Paper 2).

Supports BOTH layouts produced by scripts/run_5variant_ablation.py:
  - Single-seed (legacy/flat): {OUTPUT_ROOT}/{variant}/*.json
  - Multi-seed (nested):       {OUTPUT_ROOT}/{variant}/seed{N}/*.json

Per run it reads:
    standard_eval.json    (train_fusion_model.py)
    hard_split.json       (evaluate_hard_split.py)
    acl_icwsm.json        (evaluate_acl_icwsm.py)
    joplin_tornado.json   (evaluate_joplin_tornado.py)
    wildfire_stress.json  (eval_wildfire_stress.py)
    models/ssl/retrieval_results.json   (eval_retrieval.py — V4, single Crisis-CLIP ckpt)

For multi-seed runs it reports mean +/- std across seeds and runs paired
t-tests (scipy.stats.ttest_rel) for the headline contrasts on hard-split
accuracy and macro-F1: V2-V0, V3-V2, V4-V3, V3-V0, V4-V0.

Emits:
    {OUTPUT_ROOT}/ablation_table.md       Markdown summary (mean +/- std)
    {OUTPUT_ROOT}/ablation_table.csv      CSV (mean + std columns)
    {OUTPUT_ROOT}/ablation_full.json      Full per-seed + aggregated data
    {OUTPUT_ROOT}/significance_tests.json p-values for headline contrasts

Usage:
    python scripts/aggregate_ablation_results.py
    python scripts/aggregate_ablation_results.py --config config/config_v2_ssl.yaml
"""

import argparse
import csv
import json
import math
import os
import re
from pathlib import Path

import yaml

VARIANTS = ['V0', 'V1', 'V2', 'V3', 'V4']

VARIANT_DESCRIPTIONS = {
    'V0': 'DistilBERT base + ImageNet EffNet (control)',
    'V1': 'TAPT + Incidents1M-supervised (Paper 1 anchor)',
    'V2': 'DistilBERT base + BYOL (image-SSL only)',
    'V3': 'TAPT + BYOL (both unimodal SSL)',
    'V4': 'Crisis-CLIP both towers (full joint SSL)',
}

# Headline paired contrasts (each isolates one pretraining stage).
CONTRASTS = [
    ('V2', 'V0', 'BYOL image-SSL effect'),
    ('V3', 'V2', 'TAPT text effect (over image-SSL)'),
    ('V4', 'V3', 'Crisis-CLIP joint alignment effect'),
    ('V3', 'V0', 'Both unimodal SSL vs control'),
    ('V4', 'V0', 'Full joint SSL vs control'),
]


# ── single-JSON loaders ──────────────────────────────────────────────────────

def _safe_get(d: dict, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k, default)
        if d is None:
            return default
    return d


def _read(path: Path):
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def load_standard_eval(path: Path) -> dict:
    data = _read(path)
    if data is None:
        return {}
    return {
        'std_acc':  _safe_get(data, 'accuracy'),
        'std_f1w':  _safe_get(data, 'f1_weighted'),
        'std_f1m':  _safe_get(data, 'f1_macro'),
    }


def load_hard_split(path: Path) -> dict:
    data = _read(path)
    if data is None:
        return {}
    r = _safe_get(data, 'results', 'fusion_stripped', default={})
    return {
        'hard_acc':       _safe_get(r, 'accuracy'),
        'hard_f1m':       _safe_get(r, 'f1_macro'),
        'hard_img_delta': _safe_get(data, 'deltas', 'image_branch_contribution_stripped'),
    }


def load_acl_icwsm(path: Path) -> dict:
    data = _read(path)
    if data is None:
        return {}
    accs, f1s = [], []
    for v in data.values():
        if isinstance(v, dict) and 'accuracy' in v:
            accs.append(v['accuracy'])
            f1s.append(v.get('f1_macro', 0.0))
    if not accs:
        return {}
    return {
        'acl_acc':  round(sum(accs) / len(accs), 4),
        'acl_f1m':  round(sum(f1s) / len(f1s), 4),
    }


def load_joplin(path: Path) -> dict:
    data = _read(path)
    if data is None:
        return {}
    return {
        'joplin_acc':  _safe_get(data, 'accuracy'),
        'joplin_f1m':  _safe_get(data, 'f1_macro'),
    }


def load_wildfire_stress(path: Path) -> dict:
    data = _read(path)
    if data is None:
        return {}
    return {
        'wf_acc':  _safe_get(data, 'accuracy'),
        'wf_f1':   _safe_get(data, 'wildfire_f1'),
        'wf_gate': _safe_get(data, 'gate_passed'),
    }


def load_retrieval(path: Path) -> dict:
    data = _read(path)
    if data is None:
        return {}
    return {
        'i2t_R1': _safe_get(data, 'i2t_R@1'),
        'i2t_R5': _safe_get(data, 'i2t_R@5'),
        't2i_R1': _safe_get(data, 't2i_R@1'),
        't2i_R5': _safe_get(data, 't2i_R@5'),
        'gate':   _safe_get(data, 'gate_passed'),
    }


def load_run(run_dir: Path) -> dict:
    """All scalar metrics from one (variant, seed) run dir, flattened."""
    m = {}
    m.update(load_standard_eval(run_dir / 'standard_eval.json'))
    m.update(load_hard_split(run_dir / 'hard_split.json'))
    m.update(load_acl_icwsm(run_dir / 'acl_icwsm.json'))
    m.update(load_joplin(run_dir / 'joplin_tornado.json'))
    m.update(load_wildfire_stress(run_dir / 'wildfire_stress.json'))
    return m


# ── run discovery (handles both layouts) ─────────────────────────────────────

def discover_runs(output_root: Path, variant: str) -> list[tuple[int, Path]]:
    """Return [(seed, run_dir), ...] for a variant.

    Multi-seed: {root}/{variant}/seed{N}/ subdirs.
    Single-seed: {root}/{variant}/ (seed reported as -1 / unknown).
    """
    vdir = output_root / variant
    if not vdir.exists():
        return []
    seed_dirs = sorted(
        [d for d in vdir.iterdir() if d.is_dir() and re.fullmatch(r'seed\d+', d.name)],
        key=lambda d: int(d.name[4:]),
    )
    if seed_dirs:
        return [(int(d.name[4:]), d) for d in seed_dirs]
    # flat layout
    if (vdir / 'standard_eval.json').exists() or any(vdir.glob('*.json')):
        return [(-1, vdir)]
    return []


# ── aggregation ──────────────────────────────────────────────────────────────

METRIC_KEYS = [
    'std_acc', 'std_f1w', 'std_f1m',
    'hard_acc', 'hard_f1m', 'hard_img_delta',
    'acl_acc', 'acl_f1m',
    'joplin_acc', 'joplin_f1m',
    'wf_acc', 'wf_f1',
]


def _mean_std(values: list) -> tuple:
    vals = [v for v in values if isinstance(v, (int, float))]
    if not vals:
        return (None, None, 0)
    mean = sum(vals) / len(vals)
    if len(vals) == 1:
        return (mean, 0.0, 1)
    var = sum((x - mean) ** 2 for x in vals) / (len(vals) - 1)  # sample std
    return (mean, math.sqrt(var), len(vals))


def aggregate_variant(runs: list[tuple[int, Path]]) -> dict:
    """Aggregate one variant's runs → per-metric mean/std/n + raw per-seed."""
    per_seed = []
    for seed, rdir in runs:
        m = load_run(rdir)
        m['_seed'] = seed
        per_seed.append(m)

    agg = {}
    for key in METRIC_KEYS:
        values = [m.get(key) for m in per_seed]
        mean, std, n = _mean_std(values)
        agg[key] = {'mean': mean, 'std': std, 'n': n}
    # keep a representative gate flag (from first run that has it)
    for m in per_seed:
        if 'wf_gate' in m:
            agg['wf_gate'] = m['wf_gate']
            break
    return {'aggregate': agg, 'per_seed': per_seed}


def run_significance(variant_data: dict) -> dict:
    """Paired t-tests across seeds for headline contrasts.

    Pairs runs by seed; requires >=2 shared seeds. Uses scipy if available,
    otherwise records that the test was skipped.
    """
    try:
        from scipy import stats
        have_scipy = True
    except ImportError:
        have_scipy = False

    out = {'available': have_scipy, 'contrasts': []}
    if not have_scipy:
        out['note'] = 'scipy not installed; install scipy to enable paired t-tests.'
        return out

    def seed_map(variant, metric):
        d = {}
        for m in variant_data.get(variant, {}).get('per_seed', []):
            if isinstance(m.get(metric), (int, float)) and m.get('_seed', -1) >= 0:
                d[m['_seed']] = m[metric]
        return d

    for a, b, label in CONTRASTS:
        entry = {'contrast': f'{a}-{b}', 'label': label}
        for metric in ('hard_acc', 'hard_f1m'):
            ma, mb = seed_map(a, metric), seed_map(b, metric)
            shared = sorted(set(ma) & set(mb))
            if len(shared) >= 2:
                xa = [ma[s] for s in shared]
                xb = [mb[s] for s in shared]
                t, p = stats.ttest_rel(xa, xb)
                mean_diff = sum(x - y for x, y in zip(xa, xb)) / len(shared)
                entry[metric] = {
                    'n_pairs': len(shared),
                    'mean_diff': round(mean_diff, 5),
                    't_stat': round(float(t), 4),
                    'p_value': round(float(p), 5),
                    'significant_0.05': bool(p < 0.05),
                }
            else:
                entry[metric] = {'n_pairs': len(shared), 'note': 'need >=2 shared seeds'}
        out['contrasts'].append(entry)
    return out


# ── formatting ───────────────────────────────────────────────────────────────

def _ms_pct(stat: dict) -> str:
    """mean +/- std as percentages."""
    if not stat or stat.get('mean') is None:
        return '  —  '
    mean = stat['mean'] * 100
    if stat.get('n', 0) > 1 and stat.get('std') is not None:
        return f'{mean:.2f} ± {stat["std"]*100:.2f}'
    return f'{mean:.2f}'


def _ms_val(stat: dict, decimals=4) -> str:
    if not stat or stat.get('mean') is None:
        return '  —  '
    mean = stat['mean']
    if stat.get('n', 0) > 1 and stat.get('std') is not None:
        return f'{mean:.{decimals}f} ± {stat["std"]:.{decimals}f}'
    return f'{mean:.{decimals}f}'


def _pct1(v) -> str:
    return '—' if v is None else f'{v*100:.2f}%'


def build_markdown(variant_data: dict, retrieval: dict, sig: dict, seeds_note: str) -> str:
    L = ['# MultiDisasterNet v2-SSL — 5-Variant Ablation Results\n']
    L.append(f'_{seeds_note}_\n')
    L.append('## Summary (mean ± std across seeds)\n')
    L.append('| Var | Description | Std Acc | Std F1w | Hard Acc | Hard F1m | Img-Δ | '
             'Nepal+QLD | Joplin | WF F1 | t2i R@5 |')
    L.append('|---|---|---|---|---|---|---|---|---|---|---|')
    for v in VARIANTS:
        a = variant_data.get(v, {}).get('aggregate', {})
        t2i = _pct1(retrieval.get('t2i_R5')) if v == 'V4' else '—'
        L.append(
            f'| {v} | {VARIANT_DESCRIPTIONS[v]} | '
            f'{_ms_pct(a.get("std_acc"))} | {_ms_val(a.get("std_f1w"))} | '
            f'{_ms_pct(a.get("hard_acc"))} | {_ms_val(a.get("hard_f1m"))} | '
            f'{_ms_val(a.get("hard_img_delta"), 3)} | '
            f'{_ms_pct(a.get("acl_acc"))} | {_ms_pct(a.get("joplin_acc"))} | '
            f'{_ms_val(a.get("wf_f1"))} | {t2i} |'
        )
    L.append('')
    L.append('> Img-Δ: image-branch accuracy lift on keyword-stripped text (fusion − text-only).')
    L.append('> WF F1: wildfire-class F1 under image-only stress (text = "").')
    L.append('> t2i R@5: Crisis-CLIP text→image recall@5 (V4 / single Crisis-CLIP ckpt).\n')

    # ── significance ────────────────────────────────────────────────────────
    L.append('## Paired t-tests (headline contrasts)\n')
    if not sig.get('available'):
        L.append(f'_{sig.get("note", "significance unavailable")}_\n')
    else:
        L.append('| Contrast | Effect | Metric | Δ (mean) | t | p | sig@0.05 |')
        L.append('|---|---|---|---|---|---|---|')
        for c in sig['contrasts']:
            for metric in ('hard_acc', 'hard_f1m'):
                e = c.get(metric, {})
                if 'p_value' in e:
                    L.append(
                        f'| {c["contrast"]} | {c["label"]} | {metric} | '
                        f'{e["mean_diff"]:+.4f} | {e["t_stat"]} | {e["p_value"]} | '
                        f'{"YES" if e["significant_0.05"] else "no"} |'
                    )
                else:
                    L.append(f'| {c["contrast"]} | {c["label"]} | {metric} | '
                             f'— | — | — | {e.get("note","")} |')
        L.append('')

    # ── retrieval detail ──────────────────────────────────────────────────────
    if retrieval:
        L.append('## Crisis-CLIP Retrieval (V4)\n')
        L.append(f'- t2i: R@1 {_pct1(retrieval.get("t2i_R1"))}  '
                 f'R@5 {_pct1(retrieval.get("t2i_R5"))}')
        L.append(f'- i2t: R@1 {_pct1(retrieval.get("i2t_R1"))}  '
                 f'R@5 {_pct1(retrieval.get("i2t_R5"))}')
        L.append(f'- Gate (t2i R@5 ≥ 40%): {retrieval.get("gate")}\n')

    return '\n'.join(L)


def build_csv(variant_data: dict, retrieval: dict) -> list[list]:
    header = ['variant', 'description', 'n_seeds']
    for k in METRIC_KEYS:
        header += [f'{k}_mean', f'{k}_std']
    header += ['t2i_R5', 'i2t_R5']
    rows = [header]
    for v in VARIANTS:
        a = variant_data.get(v, {}).get('aggregate', {})
        n = a.get('std_acc', {}).get('n', 0)
        row = [v, VARIANT_DESCRIPTIONS[v], n]
        for k in METRIC_KEYS:
            st = a.get(k, {})
            row += ['' if st.get('mean') is None else st['mean'],
                    '' if st.get('std') is None else st['std']]
        if v == 'V4':
            row += [retrieval.get('t2i_R5', ''), retrieval.get('i2t_R5', '')]
        else:
            row += ['', '']
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description='Aggregate ablation results (multi-seed)')
    parser.add_argument('--config',      default='config/config_v2_ssl.yaml')
    parser.add_argument('--output-root', default=None,
                        help='Override ablation output root (default: from config)')
    parser.add_argument('--retrieval',   default='models/ssl/retrieval_results.json',
                        help='Crisis-CLIP retrieval results JSON (V4)')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    abl_cfg = cfg.get('ABLATION', {})
    output_root = Path(args.output_root or abl_cfg.get('OUTPUT_ROOT', 'models/ablation_v2_ssl'))

    print('=' * 70)
    print('ABLATION RESULTS AGGREGATOR (multi-seed)')
    print(f'Reading from: {output_root}')
    print('=' * 70)

    variant_data = {}
    seed_counts = {}
    for v in VARIANTS:
        runs = discover_runs(output_root, v)
        seed_counts[v] = len(runs)
        print(f'\n[{v}] {VARIANT_DESCRIPTIONS[v]}  —  {len(runs)} run(s)')
        for seed, rdir in runs:
            present = [p for p in ('standard_eval.json', 'hard_split.json',
                                   'acl_icwsm.json', 'joplin_tornado.json',
                                   'wildfire_stress.json') if (rdir / p).exists()]
            tag = f'seed{seed}' if seed >= 0 else 'flat'
            print(f'  {tag:10s}: {len(present)}/5 eval files')
        variant_data[v] = aggregate_variant(runs)

    retrieval = load_retrieval(Path(args.retrieval))
    sig = run_significance(variant_data)

    max_seeds = max(seed_counts.values()) if seed_counts else 0
    seeds_note = (f'Seeds per variant: '
                  + ', '.join(f'{v}={seed_counts[v]}' for v in VARIANTS)
                  + ('  (mean ± std reported)' if max_seeds > 1 else '  (single run)'))

    output_root.mkdir(parents=True, exist_ok=True)
    md_path  = output_root / 'ablation_table.md'
    csv_path = output_root / 'ablation_table.csv'
    json_path = output_root / 'ablation_full.json'
    sig_path = output_root / 'significance_tests.json'

    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(build_markdown(variant_data, retrieval, sig, seeds_note))
    print(f'\nMarkdown table : {md_path}')

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows(build_csv(variant_data, retrieval))
    print(f'CSV table      : {csv_path}')

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({'variants': variant_data, 'retrieval': retrieval,
                   'seed_counts': seed_counts}, f, indent=2)
    print(f'Full JSON      : {json_path}')

    with open(sig_path, 'w', encoding='utf-8') as f:
        json.dump(sig, f, indent=2)
    print(f'Significance   : {sig_path}')

    # quick console summary
    print('\n' + '=' * 70)
    print(f'{"Var":<4} {"Std Acc":>16} {"Hard Acc":>16} {"WF F1":>14}')
    print('-' * 54)
    for v in VARIANTS:
        a = variant_data.get(v, {}).get('aggregate', {})
        print(f'{v:<4} {_ms_pct(a.get("std_acc")):>16} '
              f'{_ms_pct(a.get("hard_acc")):>16} {_ms_val(a.get("wf_f1")):>14}')


if __name__ == '__main__':
    main()
