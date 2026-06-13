"""
Fusion Model Training Script
Trains a multimodal disaster classification model combining DistilBERT (text)
and EfficientNet-B0 (image) via feature concatenation.

Architecture:
  text_features  [B, 768]  <- DistilBERT [CLS] token
  image_features [B, 1280] <- EfficientNet-B0 backbone
  joint          [B, 2048] <- concatenation (image gated for missing samples)
  logits         [B, 11]   <- fusion MLP head

Training strategy:
  Phase 1 (frozen backbones): Train only the fusion MLP + image gate
  Phase 2 (partial unfreeze):  Differential LR for top encoder layers
"""

import sys
import os
import argparse
import json
import yaml
import time
import math
import torch
import torch.nn as nn
from pathlib import Path
from collections import Counter
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, UnidentifiedImageError
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
import logging

sys.stdout.reconfigure(encoding='utf-8')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Seed all RNGs for reproducible multi-seed ablation runs."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.info(f"[seed] all RNGs seeded with {seed}")

# --- optional imports ---
try:
    from transformers import DistilBertModel, DistilBertTokenizer
except ImportError:
    logger.error("transformers not installed. Run: pip install transformers")
    sys.exit(1)

try:
    import timm
except ImportError:
    logger.error("timm not installed. Run: pip install timm")
    sys.exit(1)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"Using device: {device}")
if torch.cuda.is_available():
    logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

# ImageNet normalisation constants (same as image classifier)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ===========================================================================
# Dataset
# ===========================================================================

class FusionDataset(Dataset):
    """
    Multimodal dataset that returns text tokens + image pixels for each sample.

    Missing-image handling (three levels):
      1. sample['has_image'] is False / absent  → zeros + has_image=False
      2. image_path is missing / empty          → zeros + has_image=False
      3. Image.open() raises any I/O exception  → zeros + has_image=False

    Samples with unknown disaster_type are skipped at init time.
    """

    TRAIN_TRANSFORMS = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    EVAL_TRANSFORMS = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    def __init__(
        self,
        samples: list,
        label2id: dict,
        tokenizer,
        split: str = 'train',
        max_text_length: int = 128,
    ):
        self.label2id       = label2id
        self.tokenizer      = tokenizer
        self.max_text_length = max_text_length
        self.transform      = self.TRAIN_TRANSFORMS if split == 'train' else self.EVAL_TRANSFORMS

        self.samples = []
        skipped = 0
        for s in samples:
            if s.get('disaster_type') not in label2id:
                skipped += 1
                continue
            if not s.get('text', '').strip():
                skipped += 1
                continue
            self.samples.append(s)

        with_img = sum(1 for s in self.samples if s.get('has_image'))
        logger.info(
            f"  [{split}] {len(self.samples)} samples "
            f"({with_img} with images, {skipped} skipped)"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        label  = self.label2id[sample['disaster_type']]

        # --- Text ---
        encoding = self.tokenizer(
            str(sample.get('text', '')),
            add_special_tokens=True,
            max_length=self.max_text_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
        )
        input_ids      = encoding['input_ids'].flatten()       # [max_text_length]
        attention_mask = encoding['attention_mask'].flatten()  # [max_text_length]

        # --- Image ---
        has_image = False
        pixel_values = torch.zeros(3, 224, 224)

        if sample.get('has_image') and sample.get('image_path'):
            # Normalise path to handle Windows backslashes
            img_path = Path(os.path.normpath(sample['image_path']))
            try:
                img = Image.open(img_path).convert('RGB')
                pixel_values = self.transform(img)
                has_image = True
            except (UnidentifiedImageError, FileNotFoundError, OSError):
                pass  # keep zeros, has_image=False

        return {
            'input_ids':      input_ids,
            'attention_mask': attention_mask,
            'pixel_values':   pixel_values,
            'has_image':      torch.tensor(has_image, dtype=torch.bool),
            'labels':         torch.tensor(label, dtype=torch.long),
        }


# ===========================================================================
# Model
# ===========================================================================

class FusionModel(nn.Module):
    """
    Feature-concatenation fusion of DistilBERT (text) and EfficientNet-B0 (image).

    Text branch : DistilBERT transformer body → [CLS] token → [B, 768]
    Image branch: EfficientNet-B0 backbone    → global avg pool → [B, 1280]
    Fusion head : LayerNorm → Dropout → Linear(2048→512) → GELU → Dropout → Linear(512→11)

    A learnable image_gate scalar (sigmoid-activated) scales the image features.
    When has_image=False the image branch is zeroed before the gate, so the
    fusion head gracefully degrades to text-only mode with no gradient issues.
    """

    def __init__(
        self,
        text_base_model: str,
        num_classes: int = 4,
        image_feature_dim: int = 1280,
        text_feature_dim: int = 768,
        fusion_hidden_dim: int = 512,
        dropout: float = 0.3,
        text_encoder_ckpt: str = None,
        image_encoder_ckpt: str = None,
        crisis_clip_ckpt: str = None,
    ):
        super().__init__()

        # If a Crisis-CLIP joint checkpoint is supplied, both backbones come
        # from it (overriding text_encoder_ckpt / image_encoder_ckpt).
        clip_state = None
        if crisis_clip_ckpt and Path(crisis_clip_ckpt).exists():
            clip_state = torch.load(crisis_clip_ckpt, map_location='cpu')
            logger.info(f"Crisis-CLIP joint ckpt loaded: {crisis_clip_ckpt}")

        # --- Text encoder ---
        if clip_state is not None:
            self.text_encoder = DistilBertModel.from_pretrained(text_base_model)
            self.text_encoder.load_state_dict(clip_state['text_backbone'], strict=False)
            logger.info("Text encoder initialized from Crisis-CLIP")
        elif text_encoder_ckpt and Path(text_encoder_ckpt).exists():
            self.text_encoder = DistilBertModel.from_pretrained(text_encoder_ckpt)
            logger.info(f"Text encoder loaded from TAPT ckpt: {text_encoder_ckpt}")
        else:
            self.text_encoder = DistilBertModel.from_pretrained(text_base_model)

        # --- Image encoder ---
        self.image_encoder = timm.create_model(
            'efficientnet_b0', pretrained=True, num_classes=0, global_pool='avg'
        )
        if clip_state is not None:
            self.image_encoder.load_state_dict(clip_state['image_backbone'], strict=False)
            logger.info("Image encoder initialized from Crisis-CLIP")
        elif image_encoder_ckpt and Path(image_encoder_ckpt).exists():
            state = torch.load(image_encoder_ckpt, map_location='cpu')
            self.image_encoder.load_state_dict(state, strict=False)
            logger.info(f"Image encoder loaded from ckpt: {image_encoder_ckpt}")

        # --- Learnable image gate (init 1.0 → sigmoid ≈ 0.73) ---
        self.image_gate = nn.Parameter(torch.ones(1))

        # --- Fusion head ---
        self.fusion_head = nn.Sequential(
            nn.LayerNorm(text_feature_dim + image_feature_dim),  # 2048
            nn.Dropout(dropout),
            nn.Linear(text_feature_dim + image_feature_dim, fusion_hidden_dim),  # 2048 → 512
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(fusion_hidden_dim, num_classes),  # 512 → 11
        )

        logger.info(
            f"FusionModel: text_dim={text_feature_dim}, image_dim={image_feature_dim}, "
            f"fusion_hidden={fusion_hidden_dim}, num_classes={num_classes}"
        )

    def freeze_backbones(self):
        """Freeze both encoder backbones (Phase 1)."""
        for p in self.text_encoder.parameters():
            p.requires_grad = False
        for p in self.image_encoder.parameters():
            p.requires_grad = False
        logger.info("Backbones frozen.")

    def unfreeze_top_layers(self):
        """Unfreeze top-2 DistilBERT layers and last EfficientNet block (Phase 2)."""
        for layer in self.text_encoder.transformer.layer[-2:]:
            for p in layer.parameters():
                p.requires_grad = True

        for p in self.image_encoder.blocks[-1].parameters():
            p.requires_grad = True

        logger.info(
            "Unfrozen: DistilBERT layers[-2:] and EfficientNet blocks[-1]."
        )

    def forward(self, input_ids, attention_mask, pixel_values, has_image):
        # Text branch: [B, seq] → [B, 768]
        text_out      = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_features = text_out.last_hidden_state[:, 0, :]   # [B, 768] — CLS token

        # Image branch: [B, 3, 224, 224] → [B, 1280]
        image_features = self.image_encoder(pixel_values)      # [B, 1280]

        # Gate: zero out missing images, scale present ones by learned gate
        image_mask   = has_image.float().unsqueeze(1)          # [B, 1]
        gate         = torch.sigmoid(self.image_gate)          # scalar in (0, 1)
        gated_image  = image_features * image_mask * gate      # [B, 1280]

        # Fuse and classify
        joint  = torch.cat([text_features, gated_image], dim=1)  # [B, 2048]
        logits = self.fusion_head(joint)                          # [B, 11]
        return logits

    @torch.no_grad()
    def forward_features(self, input_ids, attention_mask, pixel_values, has_image):
        """Return intermediate embeddings for visualization (t-SNE/UMAP).

        Keys: 'text' [B,768], 'image' [B,1280] (raw, ungated),
              'joint' [B,2048] (the gated concatenation fed to the head).
        """
        text_out      = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_features = text_out.last_hidden_state[:, 0, :]
        image_features = self.image_encoder(pixel_values)
        image_mask  = has_image.float().unsqueeze(1)
        gate        = torch.sigmoid(self.image_gate)
        gated_image = image_features * image_mask * gate
        joint = torch.cat([text_features, gated_image], dim=1)
        return {'text': text_features, 'image': image_features, 'joint': joint}

    def count_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())


# ===========================================================================
# Trainer
# ===========================================================================

class FusionTrainer:
    """
    Two-phase training orchestrator for FusionModel.

    Phase 1 — backbones frozen, only fusion_head + image_gate train.
    Phase 2 — top encoder layers unfrozen with differential LRs.
    """

    SPLITS_CANDIDATES = ['splits_preprocessed', 'splits']

    def __init__(self, config_path: str = 'config/config.yaml',
                 text_encoder_ckpt: str = None, image_encoder_ckpt: str = None,
                 crisis_clip_ckpt: str = None):
        with open(config_path, 'r') as f:
            cfg = yaml.safe_load(f)

        self.cfg        = cfg
        self.fusion_cfg = cfg['FUSION_MODEL']

        self.models_dir      = Path(cfg['PATHS']['MODELS_DIR'])
        self.processed_dir   = Path(cfg['PATHS']['PROCESSED_DATA'])
        self.text_base_model = self.fusion_cfg['BASE_TEXT_MODEL']
        self.save_dir        = self.models_dir / self.fusion_cfg['SAVE_SUBPATH']

        # Encoder checkpoints: CLI args override config values; config overrides None
        self.text_encoder_ckpt  = text_encoder_ckpt  or self.fusion_cfg.get('TEXT_ENCODER_CKPT')
        self.image_encoder_ckpt = image_encoder_ckpt or self.fusion_cfg.get('IMAGE_ENCODER_CKPT')
        self.crisis_clip_ckpt   = crisis_clip_ckpt   or self.fusion_cfg.get('CRISIS_CLIP_CKPT')

        self.disaster_classes = cfg.get('DISASTER_CLASSES', ['earthquake', 'flood', 'wildfire', 'hurricane'])
        self.num_labels       = self.fusion_cfg['NUM_CLASSES']
        self.label2id         = {lbl: i for i, lbl in enumerate(self.disaster_classes)}
        self.id2label         = {i: lbl for lbl, i in self.label2id.items()}

        self.batch_size = (
            self.fusion_cfg['BATCH_SIZE_GPU']
            if device.type == 'cuda'
            else self.fusion_cfg['BATCH_SIZE_CPU']
        )

        logger.info(f"Classes ({self.num_labels}): {self.disaster_classes}")
        logger.info(f"Batch size: {self.batch_size}")

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def _find_splits_dir(self) -> Path:
        for candidate in self.SPLITS_CANDIDATES:
            p = self.processed_dir / candidate
            if p.exists() and any(p.glob('*.json')):
                logger.info(f"Using splits from: {p}")
                return p
        raise FileNotFoundError(
            "No split JSON files found. Run load_crisismmd.py then preprocess_data.py first."
        )

    def load_data(self) -> dict:
        splits_dir = self._find_splits_dir()
        splits = {}
        for split_name in ('train', 'val', 'test'):
            fp = splits_dir / f'{split_name}.json'
            if not fp.exists():
                logger.warning(f"Split file missing: {fp}")
                continue
            with open(fp, 'r', encoding='utf-8') as f:
                splits[split_name] = json.load(f)
            total    = len(splits[split_name])
            with_img = sum(1 for s in splits[split_name] if s.get('has_image'))
            logger.info(f"Loaded {split_name}: {total:,} total, {with_img:,} with images")
        return splits

    # ------------------------------------------------------------------
    # Class weights
    # ------------------------------------------------------------------

    def compute_class_weights(self, samples: list) -> torch.Tensor:
        """Inverse-frequency class weights over the 11-class label set."""
        label_counts: Counter = Counter()
        for s in samples:
            dt = s.get('disaster_type', '')
            if dt in self.label2id:
                label_counts[self.label2id[dt]] += 1

        total   = sum(label_counts.values())
        weights = torch.ones(self.num_labels)
        for label_id, count in label_counts.items():
            if count > 0:
                weights[label_id] = total / (self.num_labels * count)

        logger.info("Class weights:")
        for i, w in enumerate(weights):
            logger.info(f"  {self.id2label[i]:22s}: {w:.4f}  (n={label_counts.get(i, 0)})")
        return weights

    # ------------------------------------------------------------------
    # Epoch helpers
    # ------------------------------------------------------------------

    def _train_epoch(
        self,
        model: FusionModel,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        scaler,
        warmup_scheduler=None,
        cosine_scheduler=None,
        warmup_steps: int = 0,
        step_counter: list = None,
    ) -> float:
        model.train()
        total_loss  = 0.0
        if step_counter is None:
            step_counter = [0]

        for batch in loader:
            input_ids      = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            pixel_values   = batch['pixel_values'].to(device)
            has_image      = batch['has_image'].to(device)
            labels         = batch['labels'].to(device)

            optimizer.zero_grad()

            with torch.amp.autocast(device_type=device.type, enabled=(device.type == 'cuda')):
                logits = model(input_ids, attention_mask, pixel_values, has_image)
                loss   = criterion(logits, labels)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            # Warmup phase uses warmup_scheduler; after warmup switches to cosine
            step_counter[0] += 1
            if step_counter[0] <= warmup_steps and warmup_scheduler is not None:
                warmup_scheduler.step()
            elif cosine_scheduler is not None:
                cosine_scheduler.step()

            total_loss += loss.item()

        return total_loss / max(len(loader), 1)

    @torch.no_grad()
    def _evaluate_loader(self, model: FusionModel, loader: DataLoader) -> tuple:
        model.eval()
        all_preds, all_labels = [], []

        for batch in loader:
            input_ids      = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            pixel_values   = batch['pixel_values'].to(device)
            has_image      = batch['has_image'].to(device)
            labels         = batch['labels'].to(device)

            logits = model(input_ids, attention_mask, pixel_values, has_image)
            preds  = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        return np.array(all_labels), np.array(all_preds)

    # ------------------------------------------------------------------
    # Main train()
    # ------------------------------------------------------------------

    def train(self):
        logger.info("=" * 70)
        logger.info("STARTING FUSION MODEL TRAINING")
        logger.info("=" * 70)

        # Load data & tokenizer (fresh base model tokenizer)
        splits    = self.load_data()
        tokenizer = DistilBertTokenizer.from_pretrained(self.text_base_model)
        max_len   = self.fusion_cfg['MAX_TEXT_LENGTH']

        if 'train' not in splits:
            logger.error("No training data found.")
            return None

        train_ds = FusionDataset(splits['train'], self.label2id, tokenizer, 'train', max_len)
        val_ds   = FusionDataset(
            splits.get('val', splits.get('test', [])),
            self.label2id, tokenizer, 'val', max_len,
        )
        test_ds  = FusionDataset(
            splits.get('test', []), self.label2id, tokenizer, 'test', max_len
        )

        num_workers = min(4, os.cpu_count() or 1) if device.type == 'cuda' else 0
        train_loader = DataLoader(
            train_ds, batch_size=self.batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=(device.type == 'cuda'),
            persistent_workers=(num_workers > 0),
        )
        val_loader = DataLoader(
            val_ds, batch_size=self.batch_size * 2, shuffle=False,
            num_workers=num_workers, pin_memory=(device.type == 'cuda'),
        ) if len(val_ds) > 0 else None
        test_loader = DataLoader(
            test_ds, batch_size=self.batch_size * 2, shuffle=False,
            num_workers=num_workers, pin_memory=(device.type == 'cuda'),
        ) if len(test_ds) > 0 else None

        # Class weights from training set
        class_weights = self.compute_class_weights(splits['train'])
        criterion     = nn.CrossEntropyLoss(weight=class_weights.to(device))

        model = FusionModel(
            text_base_model=self.text_base_model,
            num_classes=self.num_labels,
            image_feature_dim=self.fusion_cfg['IMAGE_FEATURE_DIM'],
            text_feature_dim=self.fusion_cfg['TEXT_FEATURE_DIM'],
            fusion_hidden_dim=self.fusion_cfg['FUSION_HIDDEN_DIM'],
            dropout=self.fusion_cfg['DROPOUT'],
            text_encoder_ckpt=self.text_encoder_ckpt,
            image_encoder_ckpt=self.image_encoder_ckpt,
            crisis_clip_ckpt=self.crisis_clip_ckpt,
        )
        model.to(device)

        # Mixed-precision scaler (GPU only)
        scaler = torch.amp.GradScaler() if device.type == 'cuda' else None

        history = {'phase1': [], 'phase2': []}
        best_f1      = 0.0
        best_weights = None

        # ==============================================================
        # PHASE 1 — Frozen backbones, train fusion head + image_gate
        # ==============================================================
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 1: Frozen backbones")
        logger.info("=" * 70)

        model.freeze_backbones()
        logger.info(f"Trainable parameters: {model.count_parameters():,}")

        phase1_epochs = self.fusion_cfg['PHASE1_EPOCHS']
        phase1_lr     = self.fusion_cfg['PHASE1_LR']
        phase1_params = (
            list(model.fusion_head.parameters()) + [model.image_gate]
        )
        optimizer1 = torch.optim.AdamW(
            phase1_params, lr=phase1_lr,
            weight_decay=self.fusion_cfg['WEIGHT_DECAY'],
        )

        print(f"\n{'Phase':>6}  {'Epoch':>5}  {'Train Loss':>12}  {'Val F1':>9}  {'Time':>8}")
        print("-" * 50)

        for epoch in range(1, phase1_epochs + 1):
            t0         = time.time()
            train_loss = self._train_epoch(model, train_loader, optimizer1, criterion, scaler)
            elapsed    = time.time() - t0

            val_f1_str = "       N/A"
            val_f1     = 0.0
            if val_loader:
                true_y, pred_y = self._evaluate_loader(model, val_loader)
                present        = sorted(set(true_y) | set(pred_y))
                val_f1         = f1_score(true_y, pred_y, average='weighted',
                                          labels=present, zero_division=0)
                val_f1_str = f"{val_f1:>9.4f}"

                if val_f1 > best_f1:
                    best_f1      = val_f1
                    best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            history['phase1'].append({
                'epoch': epoch, 'train_loss': round(train_loss, 4), 'val_f1': round(val_f1, 4)
            })
            print(f"{'P1':>6}  {epoch:>5}  {train_loss:>12.4f}  {val_f1_str}  {elapsed:>7.1f}s")

        # ==============================================================
        # PHASE 2 — Partial unfreeze with differential LRs
        # ==============================================================
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 2: Partial unfreeze")
        logger.info("=" * 70)

        model.unfreeze_top_layers()
        logger.info(f"Trainable parameters: {model.count_parameters():,}")

        phase2_epochs   = self.fusion_cfg['PHASE2_EPOCHS']
        total_steps     = len(train_loader) * phase2_epochs
        warmup_steps    = max(1, int(total_steps * self.fusion_cfg['WARMUP_RATIO']))

        # Collect parameter groups for differential LRs
        text_top_params  = []
        for layer in model.text_encoder.transformer.layer[-2:]:
            text_top_params += list(layer.parameters())

        image_top_params = list(model.image_encoder.blocks[-1].parameters())

        fusion_params    = (
            list(model.fusion_head.parameters()) + [model.image_gate]
        )

        optimizer2 = torch.optim.AdamW([
            {'params': fusion_params,    'lr': self.fusion_cfg['PHASE2_FUSION_LR']},
            {'params': text_top_params,  'lr': self.fusion_cfg['PHASE2_TEXT_LR']},
            {'params': image_top_params, 'lr': self.fusion_cfg['PHASE2_IMAGE_LR']},
        ], weight_decay=self.fusion_cfg['WEIGHT_DECAY'])

        # Linear warmup scheduler
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer2, start_factor=0.1, end_factor=1.0,
            total_iters=warmup_steps,
        )
        # Cosine annealing after warmup
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer2, T_max=total_steps - warmup_steps, eta_min=1e-6
        )

        step_counter = [0]
        patience     = self.fusion_cfg.get('PATIENCE', 5)
        no_improve   = 0

        for epoch in range(1, phase2_epochs + 1):
            t0 = time.time()
            train_loss = self._train_epoch(
                model, train_loader, optimizer2, criterion, scaler,
                warmup_scheduler=warmup_sched,
                cosine_scheduler=cosine_sched,
                warmup_steps=warmup_steps,
                step_counter=step_counter,
            )
            elapsed = time.time() - t0

            val_f1_str = "       N/A"
            val_f1     = 0.0
            if val_loader:
                true_y, pred_y = self._evaluate_loader(model, val_loader)
                present        = sorted(set(true_y) | set(pred_y))
                val_f1         = f1_score(true_y, pred_y, average='weighted',
                                          labels=present, zero_division=0)
                val_f1_str = f"{val_f1:>9.4f}"

                if val_f1 > best_f1:
                    best_f1      = val_f1
                    best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    no_improve   = 0
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        logger.info(f"Early stopping at Phase 2 epoch {epoch} (patience={patience})")
                        history['phase2'].append({
                            'epoch': epoch, 'train_loss': round(train_loss, 4),
                            'val_f1': round(val_f1, 4)
                        })
                        break

            history['phase2'].append({
                'epoch': epoch, 'train_loss': round(train_loss, 4), 'val_f1': round(val_f1, 4)
            })
            print(f"{'P2':>6}  {epoch:>5}  {train_loss:>12.4f}  {val_f1_str}  {elapsed:>7.1f}s")

        print(f"\nBest val F1: {best_f1:.4f}")

        # Restore best weights
        if best_weights is not None:
            model.load_state_dict(best_weights)
            logger.info("Restored best model weights.")

        # ==============================================================
        # Test set evaluation
        # ==============================================================
        eval_results = {
            'model': 'fusion_distilbert_efficientnet_b0',
            'strategy': self.fusion_cfg['STRATEGY'],
            'accuracy': 0.0,
            'f1_weighted': 0.0,
            'f1_macro': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'num_samples': 0,
            'samples_with_image': 0,
            'samples_text_only': 0,
            'per_class_metrics': {},
            'confusion_matrix': [],
            'class_names': self.disaster_classes,
            'training_history': history,
        }

        if test_loader:
            print("\n" + "=" * 70)
            print("TEST SET RESULTS")
            print("=" * 70)

            true_y, pred_y = self._evaluate_loader(model, test_loader)
            present        = sorted(set(true_y) | set(pred_y))
            present_names  = [self.id2label[i] for i in present]

            accuracy                      = accuracy_score(true_y, pred_y)
            precision, recall, f1_w, _    = precision_recall_fscore_support(
                true_y, pred_y, average='weighted', zero_division=0
            )
            f1_macro = f1_score(true_y, pred_y, average='macro', zero_division=0)

            print(f"Accuracy       : {accuracy:.4f}  ({accuracy*100:.2f}%)")
            print(f"F1 (weighted)  : {f1_w:.4f}")
            print(f"F1 (macro)     : {f1_macro:.4f}")
            print(f"Precision      : {precision:.4f}")
            print(f"Recall         : {recall:.4f}")
            print(f"Samples        : {len(true_y)}")

            with_img = sum(
                1 for s in test_ds.samples if s.get('has_image')
            )
            print(f"With image     : {with_img}")
            print(f"Text-only      : {len(true_y) - with_img}")

            print("\n" + classification_report(
                true_y, pred_y, labels=present, target_names=present_names, zero_division=0
            ))

            # Per-class metrics dict
            per_class = {}
            p_arr, r_arr, f_arr, _ = precision_recall_fscore_support(
                true_y, pred_y, labels=present, zero_division=0
            )
            for i, label_id in enumerate(present):
                name = self.id2label[label_id]
                per_class[name] = {
                    'precision': round(float(p_arr[i]), 4),
                    'recall':    round(float(r_arr[i]), 4),
                    'f1':        round(float(f_arr[i]), 4),
                }

            cm = confusion_matrix(true_y, pred_y, labels=present).tolist()

            eval_results.update({
                'accuracy':          round(float(accuracy), 4),
                'f1_weighted':       round(float(f1_w), 4),
                'f1_macro':          round(float(f1_macro), 4),
                'precision':         round(float(precision), 4),
                'recall':            round(float(recall), 4),
                'num_samples':       len(true_y),
                'samples_with_image': int(with_img),
                'samples_text_only':  int(len(true_y) - with_img),
                'per_class_metrics': per_class,
                'confusion_matrix':  cm,
            })

        # ==============================================================
        # Save
        # ==============================================================
        self._save(model, eval_results, tokenizer)
        return model

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def _save(self, model: FusionModel, eval_results: dict, tokenizer):
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Model weights (full state dict for self-contained inference)
        weights_path = self.save_dir / 'fusion_weights.pt'
        torch.save(model.state_dict(), weights_path)

        # Save tokenizer so predict_fusion.py doesn't need to know the base model name
        tokenizer.save_pretrained(str(self.save_dir / 'tokenizer'))

        # Fusion config
        fusion_config = {
            'architecture':       'fusion_distilbert_efficientnet_b0',
            'strategy':           self.fusion_cfg['STRATEGY'],
            'base_text_model':    self.text_base_model,
            'disaster_classes':   self.disaster_classes,
            'text_feature_dim':   self.fusion_cfg['TEXT_FEATURE_DIM'],
            'image_feature_dim':  self.fusion_cfg['IMAGE_FEATURE_DIM'],
            'fusion_hidden_dim':  self.fusion_cfg['FUSION_HIDDEN_DIM'],
            'dropout':            self.fusion_cfg['DROPOUT'],
            'num_classes':        self.num_labels,
            'max_text_length':    self.fusion_cfg['MAX_TEXT_LENGTH'],
            'trainable_params':   model.count_parameters(trainable_only=False),
            'eval_metrics':       eval_results,
        }
        with open(self.save_dir / 'fusion_config.json', 'w') as f:
            json.dump(fusion_config, f, indent=2)

        # Label mapping (same format as text classifier)
        label_map = {
            'label2id':         self.label2id,
            'id2label':         {str(k): v for k, v in self.id2label.items()},
            'disaster_classes': self.disaster_classes,
        }
        with open(self.save_dir / 'label_mapping.json', 'w') as f:
            json.dump(label_map, f, indent=2)

        # Evaluation results at top-level models/ path
        eval_path = Path(self.fusion_cfg['EVAL_RESULTS_PATH'])
        eval_path.parent.mkdir(parents=True, exist_ok=True)
        with open(eval_path, 'w') as f:
            json.dump(eval_results, f, indent=2)

        logger.info(f"\n[SUCCESS] Fusion model saved: {self.save_dir}")
        logger.info(f"[SUCCESS] Evaluation results: {eval_path}")
        print(f"\nModel saved to   : {self.save_dir}")
        print(f"Eval results     : {eval_path}")
        print("Next: python scripts/predict_fusion.py --eval")


# ===========================================================================
# Entry point
# ===========================================================================

def main():
    print("=" * 70)
    print("DISASTER CLASSIFICATION - FUSION MODEL TRAINING")
    print("=" * 70)
    print("Architecture : DistilBERT + EfficientNet-B0 (feature concat)")
    print("Task         : 11-class disaster classification")
    print()

    if torch.cuda.is_available():
        print(f"[GPU] {torch.cuda.get_device_name(0)}")
    else:
        print("[CPU] No GPU detected — training will be slow")

    print()

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config/config.yaml')
    parser.add_argument('--text-encoder-ckpt', type=str, default=None,
                        help='Path to TAPT DistilBERT checkpoint (overrides config)')
    parser.add_argument('--image-encoder-ckpt', type=str, default=None,
                        help='Path to Incidents1M EfficientNet checkpoint (overrides config)')
    parser.add_argument('--crisis-clip-ckpt', type=str, default=None,
                        help='Path to Crisis-CLIP joint checkpoint — when set, both '
                             'encoders are loaded from it (overrides text/image ckpt args)')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed (overrides SPLITS.RANDOM_SEED; default 42). '
                             'Used for multi-seed ablation variance estimation.')
    args = parser.parse_args()

    # Resolve seed: CLI flag > config SPLITS.RANDOM_SEED > 42
    seed = args.seed
    if seed is None:
        try:
            with open(args.config) as _f:
                seed = yaml.safe_load(_f).get('SPLITS', {}).get('RANDOM_SEED', 42)
        except Exception:
            seed = 42
    set_seed(seed)

    trainer = FusionTrainer(
        config_path=args.config,
        text_encoder_ckpt=args.text_encoder_ckpt,
        image_encoder_ckpt=args.image_encoder_ckpt,
        crisis_clip_ckpt=args.crisis_clip_ckpt,
    )
    model   = trainer.train()

    if model is None:
        print("\n[ERROR] Training failed — check logs above.")
        return

    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    print("1. Quick predict:  python scripts/predict_fusion.py --text 'flooding in houston'")
    print("2. Full eval:      python scripts/predict_fusion.py --eval")
    print("=" * 70)


if __name__ == '__main__':
    main()
