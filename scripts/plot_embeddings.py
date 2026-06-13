"""
t-SNE / UMAP scatter plots of fusion embeddings (Paper 2 rigor figure).

Reads the .npz files produced by scripts/extract_embeddings.py and renders 2-D
projections colored by disaster class. t-SNE always runs (sklearn); UMAP runs
only if umap-learn is installed (otherwise skipped with a note).

Comparing V0 (ImageNet) vs V3 (BYOL+TAPT) vs V4 (joint SSL) shows whether
self-supervised pretraining yields tighter, better-separated class clusters.

Usage:
  python scripts/plot_embeddings.py --labels V0 V3 V4
  python scripts/plot_embeddings.py --labels V0 V3 V4 --which joint image
"""

import argparse
from pathlib import Path

import numpy as np

CLASS_COLORS = {
    'earthquake': '#8c564b',
    'flood':      '#1f77b4',
    'wildfire':   '#d62728',
    'hurricane':  '#2ca02c',
    'tornado':    '#9467bd',
}


def project_tsne(X, seed=42):
    from sklearn.manifold import TSNE
    perplexity = min(30, max(5, (len(X) - 1) // 3))
    return TSNE(n_components=2, perplexity=perplexity, init='pca',
                random_state=seed).fit_transform(X)


def project_umap(X, seed=42):
    try:
        import umap  # noqa: F401
    except ImportError:
        return None
    import umap as _umap
    return _umap.UMAP(n_components=2, random_state=seed).fit_transform(X)


def scatter(ax, emb2d, labels, title):
    for cls, color in CLASS_COLORS.items():
        mask = labels == cls
        if mask.any():
            ax.scatter(emb2d[mask, 0], emb2d[mask, 1], s=6, alpha=0.6,
                       c=color, label=cls, edgecolors='none')
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser(description='Plot t-SNE/UMAP of fusion embeddings')
    ap.add_argument('--labels', nargs='+', required=True,
                    help='Variant labels to plot (must have results/embeddings/{label}.npz)')
    ap.add_argument('--which', nargs='+', default=['joint'],
                    choices=['joint', 'image'])
    ap.add_argument('--emb-dir', default='results/embeddings')
    ap.add_argument('--out-dir', default='results/figures')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    emb_dir = Path(args.emb_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    methods = [('tsne', project_tsne)]
    if project_umap(np.zeros((10, 4))) is not None:
        methods.append(('umap', project_umap))
    else:
        print('[note] umap-learn not installed — UMAP panels skipped (t-SNE only).')

    for which in args.which:
        for mname, proj in methods:
            present = [lab for lab in args.labels if (emb_dir / f'{lab}.npz').exists()]
            if not present:
                print(f'[{which}/{mname}] no .npz files found in {emb_dir} — skipped')
                continue
            fig, axes = plt.subplots(1, len(present),
                                     figsize=(4.2 * len(present), 4.0), squeeze=False)
            for ax, lab in zip(axes[0], present):
                data = np.load(emb_dir / f'{lab}.npz', allow_pickle=True)
                X = data[which]
                labels = data['labels'].astype(str)
                emb2d = proj(X, seed=args.seed)
                scatter(ax, emb2d, labels, f'{lab} — {which} ({mname})')
            axes[0][-1].legend(loc='center left', bbox_to_anchor=(1.0, 0.5),
                               fontsize=8, markerscale=2)
            fig.tight_layout()
            out_path = out_dir / f'embed_{mname}_{which}.png'
            fig.savefig(out_path, dpi=200, bbox_inches='tight')
            plt.close(fig)
            print(f'[{which}/{mname}] wrote {out_path}  (variants: {present})')


if __name__ == '__main__':
    main()
