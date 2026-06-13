"""
BYOL self-supervised pretraining on full Incidents1M corpus (Paper 2, Phase B1).

Pretrains an EfficientNet-B0 backbone using the BYOL recipe, with no labels,
on the ~1M-image corpus produced by scripts/ingest_incidents1m_full.py.

The output checkpoint stores ONLY the online backbone state_dict, so it can
be loaded directly into the fusion model via:

    python scripts/train_fusion_model.py \\
        --image-encoder-ckpt models/ssl/byol_efficientnet_b0.pt

Usage:
    python scripts/pretrain_byol.py
    python scripts/pretrain_byol.py --images-dir D:/incidents1m_all/images --epochs 100
    python scripts/pretrain_byol.py --batch-size 256 --lr 2e-4
"""

import argparse
import logging
import math
import sys
import time
from pathlib import Path

logging.basicConfig(
    format='%(asctime)s %(levelname)s %(message)s',
    datefmt='%H:%M:%S',
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def _scan_images(images_root: Path) -> list[str]:
    """Recursively collect all image paths under images_root."""
    exts = {'.jpg', '.jpeg', '.png', '.webp'}
    paths: list[str] = []
    for p in images_root.rglob('*'):
        if p.suffix.lower() in exts:
            paths.append(str(p))
    return paths


class ByolDataset:
    """Returns (view1, view2) pairs from a list of image paths."""

    def __init__(self, paths: list[str], two_view_aug):
        self.paths    = paths
        self.aug      = two_view_aug

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        from PIL import Image, UnidentifiedImageError
        try:
            img = Image.open(self.paths[idx]).convert('RGB')
        except (UnidentifiedImageError, OSError):
            # Fallback to a noise image so a single corrupt file doesn't kill training
            import torch
            v = torch.randn(3, 224, 224)
            return v, v.clone()
        return self.aug(img)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description='BYOL pretraining on Incidents1M full')
    parser.add_argument('--images-dir', default='data/incidents1m/all/images',
                        help='Root of the unlabeled image corpus (recursive scan)')
    parser.add_argument('--output',     default='models/ssl/byol_efficientnet_b0.pt',
                        help='Output path for online backbone state_dict')
    parser.add_argument('--full-output', default='models/ssl/byol_full_state.pt',
                        help='Output path for the full BYOL state (resume capable)')
    parser.add_argument('--backbone',   default='efficientnet_b0',
                        help='timm backbone name (default: efficientnet_b0)')
    parser.add_argument('--epochs',     type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr',         type=float, default=2e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-6)
    parser.add_argument('--base-tau',   type=float, default=0.996)
    parser.add_argument('--proj-hidden', type=int, default=4096)
    parser.add_argument('--proj-out',    type=int, default=256)
    parser.add_argument('--pred-hidden', type=int, default=4096)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--workers',    type=int, default=8)
    parser.add_argument('--seed',       type=int, default=42)
    parser.add_argument('--max-images', type=int, default=None,
                        help='Cap dataset size (useful for debug runs)')
    parser.add_argument('--log-steps',  type=int, default=50)
    parser.add_argument('--save-every-epoch', action='store_true',
                        help='Save resumable checkpoint after every epoch')
    args = parser.parse_args()

    import torch
    import timm
    from torch.utils.data import DataLoader

    # Local imports (so --help works without torch/timm)
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.ssl.byol import BYOL
    from src.ssl.augmentations import BYOLTwoView

    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Device: {device}')

    # ── Dataset ───────────────────────────────────────────────────────────
    images_root = Path(args.images_dir)
    if not images_root.exists():
        logger.error(f'Images dir not found: {images_root}')
        logger.error('Run: python scripts/ingest_incidents1m_full.py first')
        raise SystemExit(1)

    logger.info(f'Scanning images in {images_root} ...')
    paths = _scan_images(images_root)
    if args.max_images:
        paths = paths[:args.max_images]
    logger.info(f'  Found {len(paths):,} images')

    if len(paths) < 1000:
        logger.warning('Very few images found — make sure download has progressed.')

    aug = BYOLTwoView(image_size=args.image_size)
    ds  = ByolDataset(paths, aug)
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=(device.type == 'cuda'),
        drop_last=True, persistent_workers=(args.workers > 0),
    )

    # ── Model ─────────────────────────────────────────────────────────────
    logger.info(f'Building backbone: {args.backbone}')
    backbone = timm.create_model(
        args.backbone, pretrained=True, num_classes=0, global_pool='avg',
    )
    feature_dim = backbone.num_features

    byol = BYOL(
        backbone, feature_dim=feature_dim,
        projector_hidden=args.proj_hidden, projector_out=args.proj_out,
        predictor_hidden=args.pred_hidden, base_tau=args.base_tau,
    ).to(device)

    n_online = sum(p.numel() for p in byol.online.parameters()) / 1e6
    logger.info(f'Online net params: {n_online:.1f}M')

    # ── Optimizer + scheduler ─────────────────────────────────────────────
    optim_params = [p for p in byol.online.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        optim_params, lr=args.lr, weight_decay=args.weight_decay,
    )

    steps_per_epoch = len(loader)
    total_steps     = steps_per_epoch * args.epochs
    warmup_steps    = max(1, int(0.05 * total_steps))

    def lr_at(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_at)

    use_amp = (device.type == 'cuda')
    scaler  = torch.amp.GradScaler() if use_amp else None

    # ── Training loop ─────────────────────────────────────────────────────
    logger.info(f'Training for {args.epochs} epochs ({total_steps:,} steps total)')
    out_dir = Path(args.output).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    t_start     = time.time()

    for epoch in range(1, args.epochs + 1):
        byol.train()
        ep_loss = 0.0
        n_batches = 0

        for v1, v2 in loader:
            v1 = v1.to(device, non_blocking=True)
            v2 = v2.to(device, non_blocking=True)

            byol.set_tau(global_step, total_steps)

            optimizer.zero_grad()
            if use_amp:
                with torch.amp.autocast('cuda'):
                    loss = byol(v1, v2)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(byol.online.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss = byol(v1, v2)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(byol.online.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            byol.update_target()
            ep_loss   += loss.item()
            n_batches += 1
            global_step += 1

            if global_step % args.log_steps == 0:
                cur_lr = optimizer.param_groups[0]['lr']
                logger.info(
                    f'  epoch {epoch:3d}  step {global_step:>7,}/{total_steps:,}  '
                    f'loss={loss.item():.4f}  lr={cur_lr:.2e}  tau={byol._cur_tau:.4f}'
                )

        avg = ep_loss / max(n_batches, 1)
        logger.info(f'Epoch {epoch}/{args.epochs}  avg_loss={avg:.4f}  '
                    f'elapsed={(time.time() - t_start)/60:.1f}min')

        # CSV loss log for plot_training_curves.py
        import csv as _csv
        from pathlib import Path as _Path
        _log = _Path('logs'); _log.mkdir(exist_ok=True)
        _csv_path = _log / 'byol_loss.csv'
        _new = not _csv_path.exists()
        with open(_csv_path, 'a', newline='') as _f:
            _w = _csv.writer(_f)
            if _new:
                _w.writerow(['epoch', 'avg_loss', 'tau'])
            _w.writerow([epoch, round(avg, 6), round(byol._cur_tau, 5)])

        if args.save_every_epoch:
            torch.save({
                'epoch':     epoch,
                'state':     byol.state_dict(),
                'optimizer': optimizer.state_dict(),
                'args':      vars(args),
            }, args.full_output)

    # ── Save backbone-only state (for fusion plug-in) ────────────────────
    backbone_state = byol.online.backbone.state_dict()
    torch.save(backbone_state, args.output)
    logger.info(f'Online backbone saved to {args.output}')

    # Always save full resumable state at the end
    torch.save({
        'epoch':     args.epochs,
        'state':     byol.state_dict(),
        'optimizer': optimizer.state_dict(),
        'args':      vars(args),
    }, args.full_output)
    logger.info(f'Full BYOL state saved to {args.full_output}')

    logger.info('Next:')
    logger.info('  python scripts/eval_byol_probe.py')
    logger.info('  python scripts/pretrain_crisis_clip.py')


if __name__ == '__main__':
    main()
