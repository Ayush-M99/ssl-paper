"""
Crisis-CLIP retrieval evaluation (Paper 2, Phase B2 gate).

Computes text->image and image->text Recall@1/5/10 on a held-out set of
CrisisMMD pairs (drawn from data/processed_v2/splits_preprocessed/test.json).

Gate (Paper 2): t2i R@5 >= 40%.

Usage:
    python scripts/eval_retrieval.py
    python scripts/eval_retrieval.py --ckpt models/ssl/crisis_clip.pt
    python scripts/eval_retrieval.py --max-samples 1000   # quick run
"""

import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(
    format='%(asctime)s %(levelname)s %(message)s',
    datefmt='%H:%M:%S',
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def _load_pair_samples(split_file: Path) -> list[dict]:
    samples = []
    if not split_file.exists():
        return samples
    with open(split_file, encoding='utf-8') as f:
        data = json.load(f)
    for it in data:
        text = (it.get('text') or '').strip()
        img  = it.get('image_path')
        if text and img and it.get('has_image'):
            samples.append({'text': text, 'image_path': img})
    return samples


class PairDataset:
    def __init__(self, samples, tokenizer, transform, max_length: int = 128):
        self.samples = samples
        self.tokenizer = tokenizer
        self.transform = transform
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        from PIL import Image, UnidentifiedImageError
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


def main() -> None:
    parser = argparse.ArgumentParser(description='Crisis-CLIP retrieval R@K evaluation')
    parser.add_argument('--ckpt', default='models/ssl/crisis_clip.pt')
    parser.add_argument('--test-file',
                        default='data/processed_v2/splits_preprocessed/test.json')
    parser.add_argument('--tapt-ckpt',
                        default='models/domain/distilbert_crisis_tapt')
    parser.add_argument('--backbone',  default='efficientnet_b0')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--max-length', type=int, default=128)
    parser.add_argument('--max-samples', type=int, default=None)
    parser.add_argument('--workers',    type=int, default=4)
    parser.add_argument('--output',
                        default='models/ssl/retrieval_results.json')
    args = parser.parse_args()

    import torch
    import timm
    from torch.utils.data import DataLoader
    from torchvision import transforms
    from transformers import AutoTokenizer, DistilBertModel

    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.ssl.clip_head import CrisisCLIP

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Device: {device}')

    # ── Load test pairs ──────────────────────────────────────────────────
    samples = _load_pair_samples(Path(args.test_file))
    if args.max_samples:
        samples = samples[:args.max_samples]
    logger.info(f'Held-out pairs: {len(samples):,}')
    if len(samples) < 50:
        logger.error('Too few pairs for meaningful retrieval. Aborting.')
        raise SystemExit(1)

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tokenizer_dir = args.tapt_ckpt if Path(args.tapt_ckpt).exists() else 'distilbert-base-uncased'
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)

    ds = PairDataset(samples, tokenizer, transform, args.max_length)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers,
                        pin_memory=(device.type == 'cuda'))

    # ── Build model and load Crisis-CLIP ─────────────────────────────────
    ckpt = torch.load(args.ckpt, map_location='cpu')
    cfg  = ckpt.get('config', {})
    image_backbone = timm.create_model(cfg.get('backbone', args.backbone),
                                        pretrained=False, num_classes=0,
                                        global_pool='avg')
    text_backbone  = DistilBertModel.from_pretrained(tokenizer_dir)
    model = CrisisCLIP(
        image_backbone, text_backbone,
        image_feature_dim=cfg.get('image_feature_dim', 1280),
        text_feature_dim=cfg.get('text_feature_dim', 768),
        proj_hidden=cfg.get('proj_hidden', 512),
        proj_out=cfg.get('proj_out', 256),
    )
    model.image_backbone.load_state_dict(ckpt['image_backbone'], strict=False)
    model.text_backbone.load_state_dict(ckpt['text_backbone'],   strict=False)
    model.image_proj.load_state_dict(ckpt['image_proj'])
    model.text_proj.load_state_dict(ckpt['text_proj'])
    if 'log_tau' in ckpt:
        with torch.no_grad():
            model.log_tau.copy_(ckpt['log_tau'])
    model = model.to(device).eval()

    # ── Encode all pairs ─────────────────────────────────────────────────
    img_embs, txt_embs = [], []
    with torch.no_grad():
        for batch in loader:
            pv  = batch['pixel_values'].to(device)
            ids = batch['input_ids'].to(device)
            am  = batch['attention_mask'].to(device)
            zi = model.encode_image(pv).cpu()
            zt = model.encode_text(ids, am).cpu()
            img_embs.append(zi); txt_embs.append(zt)
    img_embs = torch.cat(img_embs)
    txt_embs = torch.cat(txt_embs)
    logger.info(f'Encoded: image={tuple(img_embs.shape)}  text={tuple(txt_embs.shape)}')

    sim = img_embs @ txt_embs.t()  # [N, N]
    n = sim.shape[0]
    targets = torch.arange(n)

    # i2t: each row corresponds to an image; correct text is at column = row index
    ranks_i2t = (sim.argsort(dim=1, descending=True) == targets.unsqueeze(1)).int().argmax(1)
    ranks_t2i = (sim.t().argsort(dim=1, descending=True) == targets.unsqueeze(1)).int().argmax(1)

    results = {}
    for k in (1, 5, 10):
        results[f'i2t_R@{k}'] = round(float((ranks_i2t < k).float().mean()), 4)
        results[f't2i_R@{k}'] = round(float((ranks_t2i < k).float().mean()), 4)

    # Gate
    gate_passed = results['t2i_R@5'] >= 0.40
    results['n_pairs'] = int(n)
    results['gate_passed'] = bool(gate_passed)

    # ── Print summary ────────────────────────────────────────────────────
    logger.info('=' * 50)
    logger.info('CRISIS-CLIP RETRIEVAL RESULTS')
    logger.info('=' * 50)
    for k in (1, 5, 10):
        logger.info(f'  i2t R@{k:<2d}: {results[f"i2t_R@{k}"]*100:6.2f}%')
        logger.info(f'  t2i R@{k:<2d}: {results[f"t2i_R@{k}"]*100:6.2f}%')
    logger.info('-' * 50)
    logger.info(f"Gate (t2i R@5 >= 40%): {'PASS' if gate_passed else 'FAIL'} "
                f"({results['t2i_R@5']*100:.2f}%)")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f'Saved: {out_path}')


if __name__ == '__main__':
    main()
