"""
Aggregate 5-variant ablation results into a paper-ready Markdown table (Paper 2).

Reads all eval JSON files produced by the per-variant evaluation scripts:
    {OUTPUT_ROOT}/{variant}/standard_eval.json      (train_fusion_model.py output)
    {OUTPUT_ROOT}/{variant}/hard_split.json         (evaluate_hard_split.py)
    {OUTPUT_ROOT}/{variant}/acl_icwsm.json          (evaluate_acl_icwsm.py)
    {OUTPUT_ROOT}/{variant}/joplin_tornado.json     (evaluate_joplin_tornado.py)
    {OUTPUT_ROOT}/{variant}/wildfire_stress.json    (eval_wildfire_stress.py)
    models/ssl/retrieval_results.json               (eval_retrieval.py — V4 only)

Emits:
    models/ablation_v2_ssl/ablation_table.md       Markdown summary table
    models/ablation_v2_ssl/ablation_table.csv      CSV for spreadsheets / LaTeX import
    models/ablation_v2_ssl/ablation_full.json      Full per-variant per-protocol data

Usage:
    python scripts/aggregate_ablation_results.py
    python scripts/aggregate_ablation_results.py --config config/config_v2_ssl.yaml
    python scripts/aggregate_ablation_results.py --output-root models/ablation_v2_ssl
"""

import argparse
import csv
import json
import sys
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


def _safe_get(d: dict, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k, default)
        if d is None:
            return default
    return d


def load_standard_eval(path: Path) -> dict:
    """Load standard balanced test eval JSON."""
    if not path.exists():
        return {}
    with open(path) as f:
        data = json.load(f)
    return {
        'acc':   _safe_get(data, 'accuracy'),
        'f1_w':  _safe_get(data, 'f1_weighted'),
        'f1_m':  _safe_get(data, 'f1_macro'),
    }


def load_hard_split(path: Path) -> dict:
    """Load hard-split eval JSON — use fusion_stripped config."""
    if not path.exists():
        return {}
    with open(path) as f:
        data = json.load(f)
    r = _safe_get(data, 'results', 'fusion_stripped', default={})
    return {
        'acc':   _safe_get(r, 'accuracy'),
        'f1_w':  _safe_get(r, 'f1_weighted'),
        'f1_m':  _safe_get(r, 'f1_macro'),
        'img_delta': _safe_get(data, 'deltas', 'image_branch_contribution_stripped'),
    }


def load_acl_icwsm(path: Path) -> dict:
    """Load ACL_ICWSM cross-event JSON — average Nepal + Queensland."""
    if not path.exists():
        return {}
    with open(path) as f:
        data = json.load(f)
    accs, f1s = [], []
    for v in data.values():
        if isinstance(v, dict) and 'accuracy' in v:
            accs.append(v['accuracy'])
            f1s.append(v.get('f1_macro', 0.0))
    if not accs:
        return {}
    return {
        'acc': round(sum(accs) / len(accs), 4),
        'f1_m': round(sum(f1s) / len(f1s), 4),
    }


def load_joplin(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path) as f:
        data = json.load(f)
    return {
        'acc':  _safe_get(data, 'accuracy'),
        'f1_m': _safe_get(data, 'f1_macro'),
    }


def load_wildfire_stress(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path) as f:
        data = json.load(f)
    return {
        'acc':       _safe_get(data, 'accuracy'),
        'wf_f1':     _safe_get(data, 'wildfire_f1'),
        'gate':      _safe_get(data, 'gate_passed'),
    }


def load_retrieval(path: Path) -> dict:
    """Only populated for V4."""
    if not path.exists():
        return {}
    with open(path) as f:
        data = json.load(f)
    return {
        'i2t_R1':  _safe_get(data, 'i2t_R@1'),
        'i2t_R5':  _safe_get(data, 'i2t_R@5'),
        't2i_R1':  _safe_get(data, 't2i_R@1'),
        't2i_R5':  _safe_get(data, 't2i_R@5'),
        'gate':    _safe_get(data, 'gate_passed'),
    }


def _pct(v) -> str:
    if v is None:
        return '  —  '
    return f'{v*100:5.2f}%'


def _val(v, decimals=4) -> str:
    if v is None:
        return '  —  '
    return f'{v:.{decimals}f}'


def _bool(v) -> str:
    if v is None:
        return '—'
    return 'PASS' if v else 'FAIL'


def build_markdown_table(rows: list[dict]) -> str:
    lines = []
    lines.append('# MultiDisasterNet v2-SSL — 5-Variant Ablation Results\n')

    # ── Main summary table ─────────────────────────────────────────────────
    lines.append('## Summary Table\n')
    header = (
        '| Variant | Description | '
        'Std Acc | Std F1w | '
        'Hard Acc | Hard F1m | Img-delta | '
        'Nepal+QLD Acc | Joplin Acc | '
        'WF F1 | '
        'i2t R@5 | t2i R@5 |'
    )
    sep = (
        '|---------|-------------|'
        '---------|---------|'
        '---------|----------|-----------|'
        '--------------|------------|'
        '-------|'
        '---------|---------|'
    )
    lines.append(header)
    lines.append(sep)

    for r in rows:
        v = r['variant']
        desc = VARIANT_DESCRIPTIONS.get(v, v)

        std  = r.get('standard',  {})
        hard = r.get('hard',      {})
        acl  = r.get('acl_icwsm', {})
        jop  = r.get('joplin',    {})
        wf   = r.get('wildfire',  {})
        ret  = r.get('retrieval', {})

        i2t = _pct(ret.get('i2t_R5')) if v == 'V4' else '  —  '
        t2i = _pct(ret.get('t2i_R5')) if v == 'V4' else '  —  '

        row = (
            f'| {v} | {desc} | '
            f'{_pct(std.get("acc"))} | {_val(std.get("f1_w"))} | '
            f'{_pct(hard.get("acc"))} | {_val(hard.get("f1_m"))} | '
            f'{_val(hard.get("img_delta"), 3)} | '
            f'{_pct(acl.get("acc"))} | '
            f'{_pct(jop.get("acc"))} | '
            f'{_val(wf.get("wf_f1"))} | '
            f'{i2t} | {t2i} |'
        )
        lines.append(row)

    lines.append('')
    lines.append('> **Img-delta**: image branch accuracy lift on keyword-stripped text (fusion - text-only).\n')
    lines.append('> **WF F1**: wildfire class F1 under image-only stress test (text = empty string).\n')
    lines.append('> **i2t / t2i R@5**: Crisis-CLIP retrieval recall@5, V4 only.\n')

    # ── Per-variant detail ─────────────────────────────────────────────────
    lines.append('\n## Per-Variant Detail\n')
    for r in rows:
        v    = r['variant']
        desc = VARIANT_DESCRIPTIONS.get(v, v)
        lines.append(f'### {v} — {desc}\n')

        std  = r.get('standard',  {})
        hard = r.get('hard',      {})
        acl  = r.get('acl_icwsm', {})
        jop  = r.get('joplin',    {})
        wf   = r.get('wildfire',  {})
        ret  = r.get('retrieval', {})

        lines.append('**Standard balanced test**')
        lines.append(f'- Accuracy:      {_pct(std.get("acc"))}')
        lines.append(f'- F1 weighted:   {_val(std.get("f1_w"))}')
        lines.append(f'- F1 macro:      {_val(std.get("f1_m"))}')
        lines.append('')

        lines.append('**Hard split (keyword-stripped)**')
        lines.append(f'- Accuracy:      {_pct(hard.get("acc"))}')
        lines.append(f'- F1 macro:      {_val(hard.get("f1_m"))}')
        lines.append(f'- Image delta:   {_val(hard.get("img_delta"), 3)}')
        lines.append('')

        lines.append('**Cross-event: ACL_ICWSM (Nepal + Queensland avg)**')
        lines.append(f'- Accuracy:      {_pct(acl.get("acc"))}')
        lines.append(f'- F1 macro:      {_val(acl.get("f1_m"))}')
        lines.append('')

        lines.append('**Cross-event: Joplin 2011 tornado**')
        lines.append(f'- Accuracy:      {_pct(jop.get("acc"))}')
        lines.append(f'- F1 macro:      {_val(jop.get("f1_m"))}')
        lines.append('')

        lines.append('**Wildfire visual stress (image-only)**')
        lines.append(f'- Wildfire F1:   {_val(wf.get("wf_f1"))}')
        lines.append(f'- Accuracy:      {_pct(wf.get("acc"))}')
        lines.append(f'- Gate (>=0.7156): {_bool(wf.get("gate"))}')
        lines.append('')

        if v == 'V4':
            lines.append('**Crisis-CLIP retrieval (V4 only)**')
            lines.append(f'- i2t R@1: {_pct(ret.get("i2t_R1"))}   R@5: {_pct(ret.get("i2t_R5"))}')
            lines.append(f'- t2i R@1: {_pct(ret.get("t2i_R1"))}   R@5: {_pct(ret.get("t2i_R5"))}')
            lines.append(f'- Gate (t2i R@5 >= 40%): {_bool(ret.get("gate"))}')
            lines.append('')

    return '\n'.join(lines)


def build_csv_rows(rows: list[dict]) -> list[list]:
    header = [
        'variant', 'description',
        'std_acc', 'std_f1w', 'std_f1m',
        'hard_acc', 'hard_f1m', 'hard_img_delta',
        'acl_avg_acc', 'acl_avg_f1m',
        'joplin_acc', 'joplin_f1m',
        'wf_f1', 'wf_acc', 'wf_gate',
        'i2t_R1', 'i2t_R5', 't2i_R1', 't2i_R5', 'retrieval_gate',
    ]
    result = [header]
    for r in rows:
        v    = r['variant']
        std  = r.get('standard',  {})
        hard = r.get('hard',      {})
        acl  = r.get('acl_icwsm', {})
        jop  = r.get('joplin',    {})
        wf   = r.get('wildfire',  {})
        ret  = r.get('retrieval', {}) if v == 'V4' else {}

        def g(d, k):
            v2 = d.get(k)
            return '' if v2 is None else str(v2)

        row = [
            v, VARIANT_DESCRIPTIONS.get(v, v),
            g(std, 'acc'), g(std, 'f1_w'), g(std, 'f1_m'),
            g(hard, 'acc'), g(hard, 'f1_m'), g(hard, 'img_delta'),
            g(acl, 'acc'), g(acl, 'f1_m'),
            g(jop, 'acc'), g(jop, 'f1_m'),
            g(wf, 'wf_f1'), g(wf, 'acc'), g(wf, 'gate'),
            g(ret, 'i2t_R1'), g(ret, 'i2t_R5'),
            g(ret, 't2i_R1'), g(ret, 't2i_R5'), g(ret, 'gate'),
        ]
        result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description='Aggregate ablation results into tables')
    parser.add_argument('--config',      default='config/config_v2_ssl.yaml')
    parser.add_argument('--output-root', default=None,
                        help='Override ablation output root (default: from config)')
    parser.add_argument('--retrieval',   default='models/ssl/retrieval_results.json',
                        help='Path to Crisis-CLIP retrieval results (V4)')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    abl_cfg     = cfg.get('ABLATION', {})
    output_root = Path(args.output_root or abl_cfg.get('OUTPUT_ROOT', 'models/ablation_v2_ssl'))

    print('=' * 70)
    print('ABLATION RESULTS AGGREGATOR')
    print(f'Reading from: {output_root}')
    print('=' * 70)

    rows = []
    for v in VARIANTS:
        vdir = output_root / v
        print(f'\n[{v}] {VARIANT_DESCRIPTIONS[v]}')

        std_path  = vdir / 'standard_eval.json'
        hard_path = vdir / 'hard_split.json'
        acl_path  = vdir / 'acl_icwsm.json'
        jop_path  = vdir / 'joplin_tornado.json'
        wf_path   = vdir / 'wildfire_stress.json'
        ret_path  = Path(args.retrieval) if v == 'V4' else Path('/dev/null')

        std  = load_standard_eval(std_path)
        hard = load_hard_split(hard_path)
        acl  = load_acl_icwsm(acl_path)
        jop  = load_joplin(jop_path)
        wf   = load_wildfire_stress(wf_path)
        ret  = load_retrieval(ret_path) if v == 'V4' else {}

        present = {k: v2 for k, v2 in [
            ('standard_eval.json', bool(std)),
            ('hard_split.json',    bool(hard)),
            ('acl_icwsm.json',     bool(acl)),
            ('joplin_tornado.json',bool(jop)),
            ('wildfire_stress.json',bool(wf)),
        ]}
        for fname, found in present.items():
            status = 'OK' if found else 'MISSING'
            print(f'  {fname:30s}: {status}')

        rows.append({
            'variant':   v,
            'standard':  std,
            'hard':      hard,
            'acl_icwsm': acl,
            'joplin':    jop,
            'wildfire':  wf,
            'retrieval': ret,
        })

    # ── Write outputs ──────────────────────────────────────────────────────
    output_root.mkdir(parents=True, exist_ok=True)

    md_path  = output_root / 'ablation_table.md'
    csv_path = output_root / 'ablation_table.csv'
    json_path = output_root / 'ablation_full.json'

    md_text = build_markdown_table(rows)
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(md_text)
    print(f'\nMarkdown table saved: {md_path}')

    csv_rows = build_csv_rows(rows)
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerows(csv_rows)
    print(f'CSV table saved:      {csv_path}')

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=2)
    print(f'Full JSON saved:      {json_path}')

    # ── Print summary ──────────────────────────────────────────────────────
    print('\n' + '=' * 70)
    print('QUICK SUMMARY')
    print('=' * 70)
    print(f'{"Variant":<6}  {"Std Acc":>8}  {"Hard Acc":>9}  {"Joplin Acc":>11}  {"WF F1":>7}')
    print('-' * 50)
    for r in rows:
        v   = r['variant']
        std = r.get('standard', {})
        hrd = r.get('hard',     {})
        jop = r.get('joplin',   {})
        wf  = r.get('wildfire', {})
        print(
            f'{v:<6}  '
            f'{_pct(std.get("acc")):>8}  '
            f'{_pct(hrd.get("acc")):>9}  '
            f'{_pct(jop.get("acc")):>11}  '
            f'{_val(wf.get("wf_f1")):>7}'
        )


if __name__ == '__main__':
    main()
