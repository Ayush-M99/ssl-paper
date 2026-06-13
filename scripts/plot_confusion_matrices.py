"""
Confusion-matrix heatmaps for the ablation variants (Paper 2 rigor figure).

Read-only over eval JSONs already produced by the evaluation scripts. Every
eval JSON embeds {'confusion_matrix': [[...]], 'class_names': [...]} — for the
hard-split protocol it is nested under results.fusion_stripped, for Joplin /
wildfire it is at top level. We locate it recursively, so this is robust to
nesting changes.

For multi-seed layouts, confusion matrices are summed across seeds (counts),
then row-normalized for display.

Outputs: results/figures/cm_{variant}_{protocol}.png

Usage:
  python scripts/plot_confusion_matrices.py
  python scripts/plot_confusion_matrices.py --config config/config_v2_ssl.yaml
  python scripts/plot_confusion_matrices.py --protocols hard_split joplin_tornado
"""

import argparse
import json
import re
from pathlib import Path

import yaml

VARIANTS = ['V0', 'V1', 'V2', 'V3', 'V4']
PROTOCOLS = ['hard_split', 'joplin_tornado', 'wildfire_stress']


def _read(path: Path):
    if not path.exists():
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def find_cm(obj):
    """Recursively find the first {confusion_matrix, class_names} pair.

    Prefers a 'fusion_stripped' branch when present (hard-split case).
    Returns (matrix, class_names) or (None, None).
    """
    if isinstance(obj, dict):
        if 'confusion_matrix' in obj and 'class_names' in obj:
            return obj['confusion_matrix'], obj['class_names']
        # prefer the fusion_stripped config for hard-split files
        if 'results' in obj and isinstance(obj['results'], dict):
            fs = obj['results'].get('fusion_stripped')
            if isinstance(fs, dict) and 'confusion_matrix' in fs:
                return fs['confusion_matrix'], fs.get('class_names')
        for v in obj.values():
            m, n = find_cm(v)
            if m is not None:
                return m, n
    elif isinstance(obj, list):
        for v in obj:
            m, n = find_cm(v)
            if m is not None:
                return m, n
    return None, None


def discover_run_dirs(output_root: Path, variant: str) -> list[Path]:
    vdir = output_root / variant
    if not vdir.exists():
        return []
    seed_dirs = sorted(d for d in vdir.iterdir()
                       if d.is_dir() and re.fullmatch(r'seed\d+', d.name))
    return seed_dirs if seed_dirs else [vdir]


def accumulate_cm(run_dirs: list[Path], protocol: str):
    """Sum confusion matrices across seeds (aligning on class_names)."""
    import numpy as np
    acc = None
    names = None
    for rdir in run_dirs:
        data = _read(rdir / f'{protocol}.json')
        if data is None:
            continue
        cm, cn = find_cm(data)
        if cm is None:
            continue
        cm = np.array(cm, dtype=float)
        if acc is None:
            acc, names = cm, cn
        elif cn == names and cm.shape == acc.shape:
            acc += cm
        # if class sets differ across seeds we keep the first (rare)
    return acc, names


def plot_one(cm, names, title, out_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(1.4 + 0.7 * len(names), 1.2 + 0.7 * len(names)))
    im = ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(title, fontsize=10)
    thresh = 0.5
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f'{norm[i, j]*100:.0f}',
                    ha='center', va='center', fontsize=7,
                    color='white' if norm[i, j] > thresh else 'black')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='row-normalized')
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description='Plot confusion matrices')
    ap.add_argument('--config', default='config/config_v2_ssl.yaml')
    ap.add_argument('--output-root', default=None)
    ap.add_argument('--protocols', nargs='*', default=PROTOCOLS)
    ap.add_argument('--out-dir', default='results/figures')
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    output_root = Path(args.output_root
                       or cfg.get('ABLATION', {}).get('OUTPUT_ROOT', 'models/ablation_v2_ssl'))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    made, missing = 0, 0
    for v in VARIANTS:
        run_dirs = discover_run_dirs(output_root, v)
        if not run_dirs:
            print(f'[{v}] no runs found under {output_root / v}')
            continue
        for proto in args.protocols:
            cm, names = accumulate_cm(run_dirs, proto)
            if cm is None or not names:
                print(f'[{v}/{proto}] no confusion matrix found — skipped')
                missing += 1
                continue
            out_path = out_dir / f'cm_{v}_{proto}.png'
            plot_one(cm, names, f'{v} — {proto} (n={len(run_dirs)} seed(s))', out_path)
            print(f'[{v}/{proto}] wrote {out_path}')
            made += 1

    print(f'\nDone. {made} figure(s) written, {missing} skipped (missing data).')


if __name__ == '__main__':
    main()
