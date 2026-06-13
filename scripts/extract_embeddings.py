"""
Extract fusion embeddings on the test split for embedding-space visualization.

Loads a trained fusion variant (via its per-run config.yaml, which points at
SAVE_SUBPATH) and dumps joint + image embeddings with true labels to an .npz
that scripts/plot_embeddings.py turns into t-SNE / UMAP scatter plots.

Usage (one variant per call — pass that run's config.yaml):
  python scripts/extract_embeddings.py \
      --config models/ablation_v2_ssl/V3/seed42/config.yaml --label V3
  python scripts/extract_embeddings.py \
      --config models/ablation_v2_ssl/V0/seed42/config.yaml --label V0

Output: results/embeddings/{label}.npz  (keys: joint, image, labels)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from predict_fusion import FusionPredictor


def _load_json(path: Path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description='Extract fusion embeddings for t-SNE/UMAP')
    ap.add_argument('--config', required=True,
                    help="A variant's config.yaml (points at the trained fusion model)")
    ap.add_argument('--label', required=True, help='Short variant label, e.g. V3')
    ap.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    ap.add_argument('--max-samples', type=int, default=3000,
                    help='Subsample for tractable t-SNE (stratified by class)')
    ap.add_argument('--out-dir', default='results/embeddings')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    splits_dir = Path(cfg['PATHS']['PROCESSED_DATA']) / 'splits_preprocessed'
    rows = _load_json(splits_dir / f'{args.split}.json')

    # stratified subsample for tractability
    if args.max_samples and len(rows) > args.max_samples:
        rng = np.random.default_rng(args.seed)
        by_cls = {}
        for r in rows:
            by_cls.setdefault(r['disaster_type'], []).append(r)
        per = max(1, args.max_samples // len(by_cls))
        picked = []
        for cls, items in by_cls.items():
            idx = rng.choice(len(items), size=min(per, len(items)), replace=False)
            picked.extend(items[i] for i in idx)
        rows = picked

    predictor = FusionPredictor(config_path=args.config)
    items = [{'text': r.get('text', ''), 'image_path': r.get('image_path')} for r in rows]
    labels = [r['disaster_type'] for r in rows]

    print(f'[{args.label}] extracting embeddings for {len(items)} {args.split} samples...')
    joint = predictor.extract_features(items, which='joint')
    image = predictor.extract_features(items, which='image')

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'{args.label}.npz'
    np.savez_compressed(out_path, joint=joint, image=image,
                        labels=np.array(labels))
    print(f'[{args.label}] wrote {out_path}  (joint {joint.shape}, image {image.shape})')


if __name__ == '__main__':
    main()
