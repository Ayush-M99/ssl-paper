"""
Training convergence curves (Paper 2 rigor figure).

Reads:
  - logs/byol_loss.csv            (epoch, avg_loss, tau)        from pretrain_byol.py
  - logs/crisis_clip_loss.csv     (epoch, avg_loss, t2i_R@5,..) from pretrain_crisis_clip.py
  - a fusion variant's standard_eval.json -> 'training_history'  (phase1 + phase2)

Renders:
  results/figures/curve_byol.png
  results/figures/curve_crisis_clip.png
  results/figures/curve_fusion_{label}.png

Each panel is skipped (with a note) if its source is missing, so this is safe
to run at any stage of the pipeline.

Usage:
  python scripts/plot_training_curves.py
  python scripts/plot_training_curves.py --fusion-eval models/ablation_v2_ssl/V3/seed42/standard_eval.json --fusion-label V3
"""

import argparse
import csv
import json
from pathlib import Path


def _read_csv(path: Path):
    if not path.exists():
        return None
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def plot_byol(csv_path: Path, out_dir: Path):
    rows = _read_csv(csv_path)
    if not rows:
        print(f'[byol] {csv_path} missing — skipped')
        return
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ep = [int(r['epoch']) for r in rows]
    loss = [float(r['avg_loss']) for r in rows]
    tau = [float(r.get('tau', 'nan') or 'nan') for r in rows]
    fig, ax1 = plt.subplots(figsize=(5, 3.5))
    ax1.plot(ep, loss, 'b-', label='BYOL loss')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Avg BYOL loss', color='b')
    ax2 = ax1.twinx()
    ax2.plot(ep, tau, 'r--', alpha=0.6, label='EMA τ')
    ax2.set_ylabel('EMA τ', color='r')
    ax1.set_title('BYOL pretraining convergence')
    fig.tight_layout()
    out = out_dir / 'curve_byol.png'
    fig.savefig(out, dpi=200, bbox_inches='tight'); plt.close(fig)
    print(f'[byol] wrote {out}')


def plot_crisis_clip(csv_path: Path, out_dir: Path):
    rows = _read_csv(csv_path)
    if not rows:
        print(f'[crisis_clip] {csv_path} missing — skipped')
        return
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ep = [int(r['epoch']) for r in rows]
    loss = [float(r['avg_loss']) for r in rows]
    r5 = [float(r.get('t2i_R@5', 'nan') or 'nan') * 100 for r in rows]
    fig, ax1 = plt.subplots(figsize=(5, 3.5))
    ax1.plot(ep, loss, 'b-', label='InfoNCE loss')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Avg loss', color='b')
    ax2 = ax1.twinx()
    ax2.plot(ep, r5, 'g-o', ms=3, label='val t2i R@5')
    ax2.axhline(40, color='gray', ls=':', lw=1, label='gate 40%')
    ax2.set_ylabel('t2i R@5 (%)', color='g')
    ax1.set_title('Crisis-CLIP alignment convergence')
    fig.tight_layout()
    out = out_dir / 'curve_crisis_clip.png'
    fig.savefig(out, dpi=200, bbox_inches='tight'); plt.close(fig)
    print(f'[crisis_clip] wrote {out}')


def plot_fusion(eval_json: Path, label: str, out_dir: Path):
    if not eval_json.exists():
        print(f'[fusion/{label}] {eval_json} missing — skipped')
        return
    with open(eval_json, encoding='utf-8') as f:
        data = json.load(f)
    hist = data.get('training_history') or {}
    p1, p2 = hist.get('phase1', []), hist.get('phase2', [])
    if not p1 and not p2:
        print(f'[fusion/{label}] no training_history — skipped')
        return
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # concatenate phases along a global epoch axis
    seq = [('P1', e) for e in p1] + [('P2', e) for e in p2]
    x = list(range(1, len(seq) + 1))
    loss = [e['train_loss'] for _, e in seq]
    f1 = [e['val_f1'] for _, e in seq]
    split = len(p1)
    fig, ax1 = plt.subplots(figsize=(5.5, 3.5))
    ax1.plot(x, loss, 'b-', label='train loss')
    ax1.set_xlabel('Epoch (P1 → P2)'); ax1.set_ylabel('Train loss', color='b')
    ax2 = ax1.twinx()
    ax2.plot(x, f1, 'g-o', ms=3, label='val F1')
    ax2.set_ylabel('Val weighted F1', color='g')
    if split:
        ax1.axvline(split + 0.5, color='gray', ls='--', lw=1)
        ax1.text(split + 0.6, ax1.get_ylim()[1] * 0.9, 'unfreeze', fontsize=8)
    ax1.set_title(f'Fusion training convergence ({label})')
    fig.tight_layout()
    out = out_dir / f'curve_fusion_{label}.png'
    fig.savefig(out, dpi=200, bbox_inches='tight'); plt.close(fig)
    print(f'[fusion/{label}] wrote {out}')


def main():
    ap = argparse.ArgumentParser(description='Plot training convergence curves')
    ap.add_argument('--logs-dir', default='logs')
    ap.add_argument('--fusion-eval', default=None,
                    help='Path to a variant standard_eval.json for the fusion curve')
    ap.add_argument('--fusion-label', default='V3')
    ap.add_argument('--out-dir', default='results/figures')
    args = ap.parse_args()

    logs = Path(args.logs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_byol(logs / 'byol_loss.csv', out_dir)
    plot_crisis_clip(logs / 'crisis_clip_loss.csv', out_dir)
    if args.fusion_eval:
        plot_fusion(Path(args.fusion_eval), args.fusion_label, out_dir)
    else:
        print('[fusion] no --fusion-eval given — skipped')


if __name__ == '__main__':
    main()
