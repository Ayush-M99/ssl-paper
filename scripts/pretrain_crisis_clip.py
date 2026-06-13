"""
Crisis-CLIP contrastive image-text alignment (Paper 2, Phase B2).

Trains joint image-text projection heads on CrisisMMD pairs using:
  - Image tower:  BYOL-pretrained EfficientNet-B0 (Phase B1)  [1280-d]
  - Text tower:   TAPT-DistilBERT from Paper 1                [768-d]

Both backbones are FROZEN for epochs 0..2 then partially unfrozen
(image last block + text last 2 transformer layers).

Output: models/ssl/crisis_clip.pt — both backbones + projections + tau.

Usage:
    python scripts/pretrain_crisis_clip.py --config config/config_v2_ssl.yaml
    python scripts/pretrain_crisis_clip.py --epochs 30 --batch-size 128
"""

import argparse
import json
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
# Dataset — CrisisMMD pairs (image + text), drawn from v2 splits
# ---------------------------------------------------------------------------

def _load_pair_samples(split_files: list[Path]) -> list[dict]:
    """Return samples that have BOTH a non-empty text and a usable image_path."""
    samples = []
    for fp in split_files:
        if not fp.exists():
            continue
        with open(fp, encoding='utf-8') as f:
            data = json.load(f)
        for it in data:
            text = (it.get('text') or '').strip()
            img  = it.get('image_path')
            if text and img and it.get('has_image'):
                samples.append({'text': text, 'image_path': img})
    return samples


class CLIPPairDataset:
    def __init__(self, samples, tokenizer, transform, max_length: int = 128):
        self.samples   = samples
        self.tokenizer = tokenizer
        self.transform = transform
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        from PIL import Image, UnidentifiedImageError
        import torch
        s = self.samples[idx]
        try:
            img = Image.open(s['image_path']).convert('RGB')
        except (UnidentifiedImageError, OSError, FileNotFoundError):
            img = Image.new('RGB', (224, 224), (128, 128, 128))
        pixel = self.transform(img)
        enc = self.tokenizer(
            s['text'], truncation=True, max_length=self.max_length,
            padding='max_length', return_tensors='pt',
        )
        return {
            'pixel_values':   pixel,
            'input_ids':      enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
        }


# ---------------------------------------------------------------------------
# Retrieval R@K (held-out subset) for in-loop monitoring
# ---------------------------------------------------------------------------

def _recall_at_k(model, loader, device, ks=(1, 5, 10)) -> dict:
    import torch
    model.eval()
    img_embs = []
    txt_embs = []
    with torch.no_grad():
        for batch in loader:
            pv  = batch['pixel_values'].to(device)
            ids = batch['input_ids'].to(device)
            am  = batch['attention_mask'].to(device)
            zi = model.encode_image(pv)
            zt = model.encode_text(ids, am)
            img_embs.append(zi.cpu()); txt_embs.append(zt.cpu())
    img_embs = torch.cat(img_embs)
    txt_embs = torch.cat(txt_embs)
    sim = img_embs @ txt_embs.t()
    n = sim.shape[0]
    targets = torch.arange(n)

    res: dict = {}
    # Text->Image: rank images by similarity to each text query
    for k in ks:
        # i2t: each image's row, find rank of correct text
        ranks_i2t = (sim.argsort(dim=1, descending=True) == targets.unsqueeze(1)).int().argmax(1)
        ranks_t2i = (sim.t().argsort(dim=1, descending=True) == targets.unsqueeze(1)).int().argmax(1)
        res[f'i2t_R@{k}'] = round(float((ranks_i2t < k).float().mean()), 4)
        res[f't2i_R@{k}'] = round(float((ranks_t2i < k).float().mean()), 4)
    return res


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description='Crisis-CLIP contrastive alignment')
    parser.add_argument('--splits-dir',
                        default='data/processed_v2/splits_preprocessed',
                        help='Directory holding train/val/test JSON splits')
    parser.add_argument('--byol-ckpt',
                        default='models/ssl/byol_efficientnet_b0.pt',
                        help='BYOL backbone state_dict (Phase B1 output)')
    parser.add_argument('--tapt-ckpt',
                        default='models/domain/distilbert_crisis_tapt',
                        help='TAPT-DistilBERT directory (Paper 1)')
    parser.add_argument('--output',
                        default='models/ssl/crisis_clip.pt')
    parser.add_argument('--backbone',     default='efficientnet_b0')
    parser.add_argument('--epochs',       type=int, default=30)
    parser.add_argument('--batch-size',   type=int, default=128)
    parser.add_argument('--lr',           type=float, default=5e-5)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--max-length',   type=int, default=128)
    parser.add_argument('--proj-hidden',  type=int, default=512)
    parser.add_argument('--proj-out',     type=int, default=256)
    parser.add_argument('--queue-size',   type=int, default=4096,
                        help='MoCo memory queue size; set 0 to disable')
    parser.add_argument('--unfreeze-after', type=int, default=3,
                        help='Epoch at which to unfreeze top encoder layers')
    parser.add_argument('--workers',      type=int, default=4)
    parser.add_argument('--seed',         type=int, default=42)
    parser.add_argument('--log-steps',    type=int, default=50)
    parser.add_argument('--val-frac',     type=float, default=0.1,
                        help='Held-out fraction of pairs for retrieval R@K monitoring')
    args = parser.parse_args()

    import torch
    import timm
    from torch.utils.data import DataLoader, Subset
    from torchvision import transforms
    from transformers import AutoTokenizer, DistilBertModel

    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.ssl.clip_head import CrisisCLIP, MemoryQueue

    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Device: {device}')

    # ── Load CrisisMMD pairs ──────────────────────────────────────────────
    splits_dir = Path(args.splits_dir)
    files = [splits_dir / f'{s}.json' for s in ('train', 'val')]
    samples = _load_pair_samples(files)
    logger.info(f'CrisisMMD image-text pairs: {len(samples):,}')
    if len(samples) < 1000:
        logger.warning('Few pairs found — Crisis-CLIP may collapse. Check splits.')

    # Image transform — standard CLIP-style
    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    transform_eval = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    # Tokenizer (TAPT directory contains tokenizer artifacts)
    tokenizer_dir = args.tapt_ckpt if Path(args.tapt_ckpt).exists() else 'distilbert-base-uncased'
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)

    # Train/val split for retrieval monitoring
    rng = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(samples), generator=rng).tolist()
    val_n = max(1, int(len(samples) * args.val_frac))
    val_idx = perm[:val_n]
    train_idx = perm[val_n:]

    train_ds = CLIPPairDataset([samples[i] for i in train_idx],
                               tokenizer, transform_train, args.max_length)
    val_ds   = CLIPPairDataset([samples[i] for i in val_idx],
                               tokenizer, transform_eval, args.max_length)

    pin = (device.type == 'cuda')
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=pin, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.workers, pin_memory=pin)

    logger.info(f'Train pairs: {len(train_ds):,}  Val pairs: {len(val_ds):,}')

    # ── Build towers ──────────────────────────────────────────────────────
    image_backbone = timm.create_model(args.backbone, pretrained=False,
                                        num_classes=0, global_pool='avg')
    if Path(args.byol_ckpt).exists():
        state = torch.load(args.byol_ckpt, map_location='cpu')
        image_backbone.load_state_dict(state, strict=False)
        logger.info(f'Loaded BYOL backbone from {args.byol_ckpt}')
    else:
        # Fall back to ImageNet pretrained
        logger.warning(f'BYOL ckpt not found at {args.byol_ckpt} — using ImageNet weights')
        image_backbone = timm.create_model(args.backbone, pretrained=True,
                                            num_classes=0, global_pool='avg')

    if Path(args.tapt_ckpt).exists():
        text_backbone = DistilBertModel.from_pretrained(args.tapt_ckpt)
        logger.info(f'Loaded TAPT-DistilBERT from {args.tapt_ckpt}')
    else:
        text_backbone = DistilBertModel.from_pretrained('distilbert-base-uncased')
        logger.warning('TAPT ckpt not found — using vanilla distilbert-base-uncased')

    image_feat_dim = image_backbone.num_features
    text_feat_dim  = text_backbone.config.hidden_size

    model = CrisisCLIP(
        image_backbone, text_backbone,
        image_feature_dim=image_feat_dim, text_feature_dim=text_feat_dim,
        proj_hidden=args.proj_hidden, proj_out=args.proj_out,
    ).to(device)

    # Freeze backbones initially
    for p in model.image_backbone.parameters():
        p.requires_grad = False
    for p in model.text_backbone.parameters():
        p.requires_grad = False
    logger.info('Phase 1: backbones frozen')

    # ── Optimizer & schedulers ───────────────────────────────────────────
    def trainable_params(m):
        return [p for p in m.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(trainable_params(model), lr=args.lr,
                                   weight_decay=args.weight_decay)

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(0.05 * total_steps))

    def lr_at(step):
        if step < warmup:
            return step / warmup
        prog = (step - warmup) / max(total_steps - warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_at)

    # Memory queues
    use_queue = args.queue_size > 0
    if use_queue:
        img_queue = MemoryQueue(args.proj_out, args.queue_size, device)
        txt_queue = MemoryQueue(args.proj_out, args.queue_size, device)

    use_amp = (device.type == 'cuda')
    scaler  = torch.amp.GradScaler() if use_amp else None

    # ── Training loop ────────────────────────────────────────────────────
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    global_step = 0
    best_r5_t2i = 0.0
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        # Optional partial unfreeze
        if epoch == args.unfreeze_after:
            logger.info('Unfreezing top encoder layers ...')
            # Image: last block
            try:
                for p in model.image_backbone.blocks[-1].parameters():
                    p.requires_grad = True
            except AttributeError:
                pass
            # Text: last 2 transformer layers
            try:
                for layer in model.text_backbone.transformer.layer[-2:]:
                    for p in layer.parameters():
                        p.requires_grad = True
            except AttributeError:
                pass
            optimizer = torch.optim.AdamW(trainable_params(model), lr=args.lr * 0.5,
                                           weight_decay=args.weight_decay)
            remaining_steps = steps_per_epoch * (args.epochs - epoch + 1)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=remaining_steps,
            )

        model.train()
        ep_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            pv  = batch['pixel_values'].to(device, non_blocking=True)
            ids = batch['input_ids'].to(device, non_blocking=True)
            am  = batch['attention_mask'].to(device, non_blocking=True)

            mem_i = img_queue.get() if use_queue else None
            mem_t = txt_queue.get() if use_queue else None

            optimizer.zero_grad()
            if use_amp:
                with torch.amp.autocast('cuda'):
                    out = model(pv, ids, am, memory_image=mem_i, memory_text=mem_t)
                    loss = out['loss']
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params(model), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(pv, ids, am, memory_image=mem_i, memory_text=mem_t)
                loss = out['loss']
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params(model), 1.0)
                optimizer.step()
            scheduler.step()

            if use_queue:
                img_queue.push(out['image_emb'].detach())
                txt_queue.push(out['text_emb'].detach())

            ep_loss += loss.item()
            n_batches += 1
            global_step += 1

            if global_step % args.log_steps == 0:
                logger.info(
                    f'  ep {epoch:2d}  step {global_step:>6,}/{total_steps:,}  '
                    f'loss={loss.item():.4f}  '
                    f'i2t={out["loss_i2t"].item():.4f}  '
                    f't2i={out["loss_t2i"].item():.4f}  '
                    f'tau={out["tau"].item():.3f}'
                )

        avg = ep_loss / max(n_batches, 1)

        # ── Mid-training retrieval check ─────────────────────────────────
        rec = _recall_at_k(model, val_loader, device, ks=(1, 5, 10))
        logger.info(f'Epoch {epoch}/{args.epochs}  loss={avg:.4f}  '
                    f'val: i2t_R@5={rec["i2t_R@5"]*100:.1f}%  '
                    f't2i_R@5={rec["t2i_R@5"]*100:.1f}%  '
                    f'elapsed={(time.time()-t_start)/60:.1f}min')

        if rec['t2i_R@5'] > best_r5_t2i:
            best_r5_t2i = rec['t2i_R@5']
            logger.info(f'  -> new best t2i R@5: {best_r5_t2i*100:.2f}%')

        # CSV loss log for plot_training_curves.py
        import csv as _csv
        from pathlib import Path as _Path
        _log = _Path('logs'); _log.mkdir(exist_ok=True)
        _csv_path = _log / 'crisis_clip_loss.csv'
        _new = not _csv_path.exists()
        with open(_csv_path, 'a', newline='') as _f:
            _w = _csv.writer(_f)
            if _new:
                _w.writerow(['epoch', 'avg_loss', 't2i_R@5', 'i2t_R@5'])
            _w.writerow([epoch, round(avg, 6),
                         round(rec['t2i_R@5'], 5), round(rec['i2t_R@5'], 5)])

    # ── Save full Crisis-CLIP state ──────────────────────────────────────
    torch.save({
        'image_backbone': model.image_backbone.state_dict(),
        'text_backbone':  model.text_backbone.state_dict(),
        'image_proj':     model.image_proj.state_dict(),
        'text_proj':      model.text_proj.state_dict(),
        'log_tau':        model.log_tau.detach().cpu(),
        'config': {
            'image_feature_dim': image_feat_dim,
            'text_feature_dim':  text_feat_dim,
            'proj_hidden':       args.proj_hidden,
            'proj_out':          args.proj_out,
            'backbone':          args.backbone,
        },
        'best_t2i_R5':    best_r5_t2i,
    }, out_path)
    logger.info(f'Crisis-CLIP saved to {out_path}')

    logger.info('Next:')
    logger.info('  python scripts/eval_retrieval.py')
    logger.info(f'  python scripts/train_fusion_model.py --crisis-clip-ckpt {out_path}')


if __name__ == '__main__':
    main()
