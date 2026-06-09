"""
Supervised EfficientNet-B0 fine-tuning on Incidents1M 4-class subset (Paper 1, Phase B2).

Loads the downloaded images from data/incidents1m/4class/images/{class}/*.jpg
(produced by scripts/ingest_incidents1m.py) and fine-tunes a timm
EfficientNet-B0 (ImageNet-pretrained) as a 4-class disaster classifier.

The resulting backbone weights are saved as a plain state_dict .pt file
and can be loaded into train_fusion_model.py via --image-encoder-ckpt.

Usage:
    python scripts/finetune_image_incidents1m.py
    python scripts/finetune_image_incidents1m.py --epochs 10 --batch-size 64
    python scripts/finetune_image_incidents1m.py --config config/config_v2.yaml
"""

import argparse
import json
import logging
import math
import os
import time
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
# Dataset
# ---------------------------------------------------------------------------

def _build_samples(images_dir: Path) -> list[tuple[str, int]]:
    """Return [(abs_path, label_id)] for all images found on disk."""
    label2id = {c: i for i, c in enumerate(CLASSES)}
    samples: list[tuple[str, int]] = []
    for cls in CLASSES:
        cls_dir = images_dir / cls
        if not cls_dir.exists():
            logger.warning(f'Class dir missing: {cls_dir}')
            continue
        for img_path in cls_dir.iterdir():
            if img_path.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp'):
                samples.append((str(img_path), label2id[cls]))
    return samples


class Incidents1MDataset:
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
# Training utilities
# ---------------------------------------------------------------------------

def get_transforms(train: bool):
    from torchvision import transforms
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def compute_class_weights(samples: list[tuple[str, int]], num_classes: int):
    import torch
    counts = Counter(label for _, label in samples)
    total  = len(samples)
    weights = torch.ones(num_classes)
    for label_id, count in counts.items():
        if count > 0:
            weights[label_id] = total / (num_classes * count)
    return weights


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description='Fine-tune EfficientNet-B0 on Incidents1M 4-class subset'
    )
    parser.add_argument('--images-dir', default='data/incidents1m/4class/images',
                        help='Root of downloaded images ({class}/*.jpg)')
    parser.add_argument('--output',     default='models/domain/efficientnet_b0_incidents1m_4class.pt',
                        help='Output path for backbone state_dict')
    parser.add_argument('--epochs',     type=int,   default=10)
    parser.add_argument('--batch-size', type=int,   default=32)
    parser.add_argument('--lr',         type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--warmup-ratio', type=float, default=0.1)
    parser.add_argument('--val-split',  type=float, default=0.1,
                        help='Fraction of images held out for validation')
    parser.add_argument('--seed',       type=int,   default=42)
    parser.add_argument('--workers',    type=int,   default=4,
                        help='DataLoader workers')
    args = parser.parse_args()

    import torch
    import torch.nn as nn
    import timm
    from torch.utils.data import DataLoader, random_split
    from sklearn.metrics import accuracy_score, f1_score

    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Device: {device}')

    images_dir = Path(args.images_dir)
    if not images_dir.exists():
        logger.error(f'Images dir not found: {images_dir}')
        logger.error('Run: python scripts/ingest_incidents1m.py first')
        raise SystemExit(1)

    # ── Dataset ───────────────────────────────────────────────────────────
    logger.info('Scanning images ...')
    all_samples = _build_samples(images_dir)
    if not all_samples:
        logger.error('No images found. Run ingest_incidents1m.py first.')
        raise SystemExit(1)

    counts = Counter(label for _, label in all_samples)
    logger.info(f'Total images: {len(all_samples):,}')
    for cls, cid in zip(CLASSES, range(4)):
        logger.info(f'  {cls:12s}: {counts[cid]:,}')

    val_n   = max(1, int(len(all_samples) * args.val_split))
    train_n = len(all_samples) - val_n
    gen     = torch.Generator().manual_seed(args.seed)

    train_samples_raw, val_samples_raw = random_split(
        all_samples, [train_n, val_n], generator=gen
    )
    train_samples = [all_samples[i] for i in train_samples_raw.indices]
    val_samples   = [all_samples[i] for i in val_samples_raw.indices]

    train_ds = Incidents1MDataset(train_samples, get_transforms(train=True))
    val_ds   = Incidents1MDataset(val_samples,   get_transforms(train=False))

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=(device.type == 'cuda'),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size * 2, shuffle=False,
        num_workers=args.workers, pin_memory=(device.type == 'cuda'),
    )

    logger.info(f'Train: {len(train_ds):,}  Val: {len(val_ds):,}')

    # ── Model ─────────────────────────────────────────────────────────────
    logger.info('Loading EfficientNet-B0 ...')
    model = timm.create_model('efficientnet_b0', pretrained=True, num_classes=4)
    model.to(device)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info(f'Parameters: {n_params:.1f}M')

    # ── Loss, optimizer, scheduler ────────────────────────────────────────
    class_weights = compute_class_weights(train_samples, 4).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Phase 1 (epochs 1-3): freeze backbone, train classifier head only
    for p in model.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True

    total_steps   = math.ceil(len(train_ds) / args.batch_size) * args.epochs
    warmup_steps  = int(total_steps * args.warmup_ratio)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr,
        total_steps=total_steps, pct_start=args.warmup_ratio,
        anneal_strategy='cos',
    )
    scaler = torch.amp.GradScaler() if device.type == 'cuda' else None

    # ── Training loop ─────────────────────────────────────────────────────
    best_f1      = 0.0
    best_weights = None
    unfreeze_done = False

    for epoch in range(1, args.epochs + 1):
        # Phase 2: unfreeze all at epoch 4
        if epoch == 4 and not unfreeze_done:
            logger.info('Unfreezing full backbone (Phase 2) ...')
            for p in model.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW([
                {'params': model.classifier.parameters(), 'lr': args.lr},
                {'params': [p for n, p in model.named_parameters()
                             if 'classifier' not in n], 'lr': args.lr * 0.1},
            ], weight_decay=args.weight_decay)
            remaining_steps = math.ceil(len(train_ds) / args.batch_size) * (args.epochs - 3)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=remaining_steps,
            )
            unfreeze_done = True

        # Train
        model.train()
        train_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            if scaler:
                with torch.amp.autocast('cuda'):
                    logits = model(imgs)
                    loss   = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(imgs)
                loss   = criterion(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # Validate
        model.eval()
        all_preds, all_true = [], []
        val_loss = 0.0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                if scaler:
                    with torch.amp.autocast('cuda'):
                        logits = model(imgs)
                else:
                    logits = model(imgs)
                val_loss += criterion(logits, labels).item()
                preds = logits.argmax(dim=1).cpu().tolist()
                all_preds.extend(preds)
                all_true.extend(labels.cpu().tolist())

        avg_val_loss = val_loss / len(val_loader)
        acc = accuracy_score(all_true, all_preds)
        f1  = f1_score(all_true, all_preds, average='macro', zero_division=0)

        logger.info(
            f'Epoch {epoch:2d}/{args.epochs} | '
            f'train_loss={avg_train_loss:.4f} | '
            f'val_loss={avg_val_loss:.4f} | '
            f'acc={acc:.4f} | f1_macro={f1:.4f}'
        )

        if f1 > best_f1:
            best_f1      = f1
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            logger.info(f'  -> new best f1_macro: {best_f1:.4f}')

    # ── Save backbone only (drop classifier head) ────────────────────────
    logger.info(f'Best val f1_macro: {best_f1:.4f}')
    model.load_state_dict(best_weights)

    # Extract backbone (everything except classifier) for plug-in reuse
    backbone_state = {
        k: v for k, v in model.state_dict().items()
        if not k.startswith('classifier')
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(backbone_state, out_path)
    logger.info(f'Backbone state_dict saved to {out_path}')

    # Also save full model + metadata
    full_out = out_path.with_suffix('.full.pt')
    torch.save({
        'model_state_dict': best_weights,
        'classes':          CLASSES,
        'label2id':         {c: i for i, c in enumerate(CLASSES)},
        'val_f1_macro':     best_f1,
        'val_accuracy':     acc,
        'args':             vars(args),
    }, full_out)
    logger.info(f'Full checkpoint saved to {full_out}')

    logger.info('Next:')
    logger.info('  python scripts/train_fusion_model.py --config config/config_v2.yaml')
    logger.info(f'  (--image-encoder-ckpt {out_path} is already set in config_v2.yaml)')


if __name__ == '__main__':
    main()
