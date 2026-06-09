"""
BYOL linear probe evaluation (Paper 2, Phase B1 gate).

Trains a logistic-regression head on FROZEN features extracted by the BYOL
backbone, evaluated on Paper 1's Incidents1M 4-class subset (held-out split).

Compares three frozen-feature variants:
    - ImageNet baseline (no pretraining)        -> baseline accuracy
    - Incidents1M-supervised (Paper 1 Phase B2) -> reference upper-bound
    - BYOL on full Incidents1M (Paper 2 B1)     -> the variant we're gating

Gate: BYOL top-1 >= ImageNet baseline + 3 points.

Usage:
    python scripts/eval_byol_probe.py
    python scripts/eval_byol_probe.py --backbone-ckpt models/ssl/byol_efficientnet_b0.pt
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from collections import Counter

logging.basicConfig(
    format='%(asctime)s %(levelname)s %(message)s',
    datefmt='%H:%M:%S',
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

CLASSES = ['earthquake', 'flood', 'wildfire', 'hurricane']


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def _scan_4class_images(images_dir: Path) -> list[tuple[str, int]]:
    """Return [(abs_path, label_id)] under {images_dir}/{class}/*.jpg."""
    label2id = {c: i for i, c in enumerate(CLASSES)}
    samples: list[tuple[str, int]] = []
    for cls in CLASSES:
        cls_dir = images_dir / cls
        if not cls_dir.exists():
            continue
        for p in cls_dir.iterdir():
            if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'}:
                samples.append((str(p), label2id[cls]))
    return samples


class FrozenFeatureDataset:
    def __init__(self, samples: list[tuple[str, int]], transform):
        self.samples   = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        from PIL import Image, UnidentifiedImageError
        import torch
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert('RGB')
        except (UnidentifiedImageError, OSError):
            img = Image.new('RGB', (224, 224), (128, 128, 128))
        return self.transform(img), torch.tensor(label, dtype=torch.long)


# ---------------------------------------------------------------------------
# Probe utilities
# ---------------------------------------------------------------------------

def extract_features(backbone, loader, device):
    import torch
    feats, labels = [], []
    backbone.eval()
    with torch.no_grad():
        for imgs, ys in loader:
            imgs = imgs.to(device, non_blocking=True)
            if device.type == 'cuda':
                with torch.amp.autocast('cuda'):
                    f = backbone(imgs)
            else:
                f = backbone(imgs)
            feats.append(f.float().cpu())
            labels.append(ys)
    return torch.cat(feats), torch.cat(labels)


def linear_probe(train_feats, train_labels, val_feats, val_labels,
                 num_classes: int, epochs: int = 100, lr: float = 0.1,
                 weight_decay: float = 1e-4):
    """Train a linear classifier on frozen features. Return (acc, f1_macro)."""
    import torch
    import torch.nn as nn
    from sklearn.metrics import accuracy_score, f1_score

    device = train_feats.device
    feat_dim = train_feats.shape[1]
    head = nn.Linear(feat_dim, num_classes).to(device)
    opt  = torch.optim.SGD(head.parameters(), lr=lr, momentum=0.9,
                           weight_decay=weight_decay, nesterov=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit  = nn.CrossEntropyLoss()

    # Mini-batches
    n = train_feats.shape[0]
    bs = 1024
    for ep in range(epochs):
        perm = torch.randperm(n)
        head.train()
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            x = train_feats[idx]
            y = train_labels[idx]
            opt.zero_grad()
            loss = crit(head(x), y)
            loss.backward()
            opt.step()
        sched.step()

    # Eval
    head.eval()
    with torch.no_grad():
        preds = head(val_feats).argmax(dim=1).cpu().numpy()
    y_true = val_labels.cpu().numpy()
    acc = float(accuracy_score(y_true, preds))
    f1  = float(f1_score(y_true, preds, average='macro', zero_division=0))
    return acc, f1


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description='BYOL linear probe gate')
    parser.add_argument('--images-dir', default='data/incidents1m/4class/images',
                        help='Paper 1 4-class images root (per-class subdirs)')
    parser.add_argument('--backbone',   default='efficientnet_b0')
    parser.add_argument('--byol-ckpt',  default='models/ssl/byol_efficientnet_b0.pt')
    parser.add_argument('--p1-supervised-ckpt',
                        default='models/domain/efficientnet_b0_incidents1m_4class.pt',
                        help='Paper 1 Incidents1M-supervised backbone (optional)')
    parser.add_argument('--val-split',  type=float, default=0.15)
    parser.add_argument('--seed',       type=int, default=42)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--workers',    type=int, default=4)
    parser.add_argument('--epochs',     type=int, default=100,
                        help='Linear probe training epochs')
    parser.add_argument('--output',     default='models/ssl/byol_probe_results.json')
    args = parser.parse_args()

    import torch
    import timm
    from torch.utils.data import DataLoader, random_split

    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.ssl.augmentations import standard_eval_transform

    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    images_dir = Path(args.images_dir)
    if not images_dir.exists():
        logger.error(f'Images dir not found: {images_dir}')
        raise SystemExit(1)

    samples = _scan_4class_images(images_dir)
    if not samples:
        logger.error('No images found.')
        raise SystemExit(1)

    counts = Counter(label for _, label in samples)
    logger.info(f'Total images: {len(samples):,}')
    for cls, cid in zip(CLASSES, range(4)):
        logger.info(f'  {cls:12s}: {counts[cid]:,}')

    # ── Train/val split ──────────────────────────────────────────────────
    val_n = max(1, int(len(samples) * args.val_split))
    train_n = len(samples) - val_n
    gen = torch.Generator().manual_seed(args.seed)
    tr_idx, va_idx = random_split(range(len(samples)), [train_n, val_n], generator=gen)
    train_samples = [samples[i] for i in tr_idx]
    val_samples   = [samples[i] for i in va_idx]
    logger.info(f'Train: {len(train_samples):,}  Val: {len(val_samples):,}')

    transform = standard_eval_transform(224)
    tr_ds = FrozenFeatureDataset(train_samples, transform)
    va_ds = FrozenFeatureDataset(val_samples,   transform)

    pin = (device.type == 'cuda')
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=False,
                           num_workers=args.workers, pin_memory=pin)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False,
                           num_workers=args.workers, pin_memory=pin)

    # ── Build the three backbones to compare ─────────────────────────────
    variants: dict[str, dict] = {}

    # 1. ImageNet baseline
    bb = timm.create_model(args.backbone, pretrained=True, num_classes=0,
                            global_pool='avg').to(device)
    variants['imagenet_baseline'] = {'backbone': bb}

    # 2. Paper 1 supervised (if available)
    p1_path = Path(args.p1_supervised_ckpt)
    if p1_path.exists():
        bb = timm.create_model(args.backbone, pretrained=False, num_classes=0,
                                global_pool='avg')
        state = torch.load(p1_path, map_location='cpu')
        bb.load_state_dict(state, strict=False)
        bb = bb.to(device)
        variants['p1_supervised'] = {'backbone': bb}
    else:
        logger.warning(f'Paper 1 supervised ckpt not found at {p1_path} — skipping')

    # 3. BYOL
    byol_path = Path(args.byol_ckpt)
    if byol_path.exists():
        bb = timm.create_model(args.backbone, pretrained=False, num_classes=0,
                                global_pool='avg')
        state = torch.load(byol_path, map_location='cpu')
        bb.load_state_dict(state, strict=False)
        bb = bb.to(device)
        variants['byol'] = {'backbone': bb}
    else:
        logger.warning(f'BYOL ckpt not found at {byol_path} — skipping')

    # ── Run linear probe per variant ─────────────────────────────────────
    results = {}
    for name, v in variants.items():
        logger.info(f'=== {name} ===')
        logger.info('  Extracting train features ...')
        tr_f, tr_y = extract_features(v['backbone'], tr_loader, device)
        logger.info('  Extracting val features ...')
        va_f, va_y = extract_features(v['backbone'], va_loader, device)
        # Standardize features (per-feature mean/std from train)
        mu, sigma = tr_f.mean(0, keepdim=True), tr_f.std(0, keepdim=True).clamp_min(1e-6)
        tr_f = ((tr_f - mu) / sigma).to(device)
        va_f = ((va_f - mu) / sigma).to(device)
        tr_y = tr_y.to(device); va_y = va_y.to(device)

        logger.info('  Training linear head ...')
        acc, f1 = linear_probe(tr_f, tr_y, va_f, va_y,
                                num_classes=4, epochs=args.epochs)
        logger.info(f'  -> top-1 acc={acc*100:.2f}%  f1_macro={f1:.4f}')
        results[name] = {'top1': round(acc, 4), 'f1_macro': round(f1, 4)}

    # ── Gate check ───────────────────────────────────────────────────────
    if 'byol' in results and 'imagenet_baseline' in results:
        gate = results['byol']['top1'] - results['imagenet_baseline']['top1']
        results['byol_minus_imagenet_top1'] = round(gate, 4)
        passed = gate >= 0.03
        results['gate_passed'] = bool(passed)
        logger.info('=' * 50)
        logger.info(f"BYOL gate: byol - imagenet = {gate*100:+.2f}%  "
                    f"({'PASS' if passed else 'FAIL'} >= +3.00%)")
        logger.info('=' * 50)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f'Results saved: {out_path}')


if __name__ == '__main__':
    main()
