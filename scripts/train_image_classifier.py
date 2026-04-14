"""
Image Classification Training Script
Trains a disaster classification model using EfficientNet-B0

Requires: pip install timm Pillow
"""

import sys
import json
import yaml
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
)
import logging
import time

sys.stdout.reconfigure(encoding='utf-8')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

try:
    import timm
except ImportError:
    logger.error("timm not installed. Run: pip install timm")
    sys.exit(1)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"Using device: {device}")
if torch.cuda.is_available():
    logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

# ImageNet normalization — EfficientNet was pretrained on ImageNet
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class DisasterImageDataset(Dataset):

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

    def __init__(self, samples: list, label2id: dict, split: str = 'train'):
        self.label2id  = label2id
        self.transform = self.TRAIN_TRANSFORMS if split == 'train' else self.EVAL_TRANSFORMS

        # Filter to samples that have valid images
        self.samples = []
        skipped = 0
        for s in samples:
            if not s.get('has_image') or not s.get('image_path'):
                skipped += 1
                continue
            if s.get('disaster_type') not in label2id:
                skipped += 1
                continue
            self.samples.append(s)

        logger.info(f"  [{split}] {len(self.samples)} samples with images ({skipped} skipped)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        label  = self.label2id[sample['disaster_type']]

        try:
            img = Image.open(sample['image_path']).convert('RGB')
            img = self.transform(img)
        except (UnidentifiedImageError, FileNotFoundError, OSError):
            # Return a black image on load failure — rare but avoids crashing training
            img = torch.zeros(3, 224, 224)

        return {'pixel_values': img, 'labels': torch.tensor(label, dtype=torch.long)}


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class EfficientNetClassifier(nn.Module):
    """
    EfficientNet-B0 with a custom classification head.
    ~5.3M params total, well within the <50M requirement.
    """

    def __init__(self, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.backbone = timm.create_model(
            'efficientnet_b0',
            pretrained=True,
            num_classes=0,      # remove original head
            global_pool='avg',
        )
        in_features = self.backbone.num_features  # 1280 for B0

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_classes),
        )

    def forward(self, pixel_values):
        features = self.backbone(pixel_values)  # [batch, 1280]
        return self.classifier(features)        # [batch, num_classes]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class ImageClassifierTrainer:

    SPLITS_CANDIDATES = ['splits_preprocessed', 'splits']

    def __init__(self, config_path: str = 'config/config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.processed_data_dir = Path(self.config['PATHS']['PROCESSED_DATA'])
        self.models_dir         = Path(self.config['PATHS']['MODELS_DIR'])
        self.models_dir.mkdir(parents=True, exist_ok=True)

        # Use only the 4 classes present in CrisisMMD
        self.disaster_classes = ['earthquake', 'flood', 'wildfire', 'hurricane']
        self.num_labels       = len(self.disaster_classes)
        self.label2id         = {lbl: i for i, lbl in enumerate(self.disaster_classes)}
        self.id2label         = {i: lbl for lbl, i in self.label2id.items()}

        logger.info(f"Classes: {self.disaster_classes}")

    def _find_splits_dir(self) -> Path:
        for candidate in self.SPLITS_CANDIDATES:
            p = self.processed_data_dir / candidate
            if p.exists() and any(p.glob('*.json')):
                logger.info(f"Using splits from: {p}")
                return p
        raise FileNotFoundError("No split JSON files found. Run load_crisismmd.py first.")

    def load_data(self) -> dict:
        splits_dir = self._find_splits_dir()
        splits = {}
        for split_name in ('train', 'val', 'test'):
            filepath = splits_dir / f'{split_name}.json'
            if not filepath.exists():
                continue
            with open(filepath, 'r', encoding='utf-8') as f:
                splits[split_name] = json.load(f)
            total  = len(splits[split_name])
            with_img = sum(1 for s in splits[split_name] if s.get('has_image'))
            logger.info(f"Loaded {split_name}: {total} total, {with_img} with images")
        return splits

    def compute_class_weights(self, dataset: DisasterImageDataset) -> torch.Tensor:
        label_counts = Counter(
            self.label2id[s['disaster_type']] for s in dataset.samples
        )
        total   = sum(label_counts.values())
        weights = torch.ones(self.num_labels)
        for label_id, count in label_counts.items():
            if count > 0:
                weights[label_id] = total / (self.num_labels * count)

        logger.info("Class weights (image train set):")
        for i, w in enumerate(weights):
            logger.info(f"  {self.id2label[i]:22s}: {w:.4f}  (n={label_counts.get(i, 0)})")
        return weights

    def train_epoch(self, model, loader, optimizer, criterion, scheduler=None) -> float:
        model.train()
        total_loss = 0.0
        for batch in loader:
            pixel_values = batch['pixel_values'].to(device)
            labels       = batch['labels'].to(device)

            optimizer.zero_grad()
            logits = model(pixel_values)
            loss   = criterion(logits, labels)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            total_loss += loss.item()
        return total_loss / len(loader)

    @torch.no_grad()
    def evaluate_loader(self, model, loader) -> tuple:
        model.eval()
        all_preds, all_labels = [], []

        for batch in loader:
            pixel_values = batch['pixel_values'].to(device)
            labels       = batch['labels'].to(device)
            logits       = model(pixel_values)
            preds        = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        return np.array(all_labels), np.array(all_preds)

    def train(self):
        logger.info("=" * 70)
        logger.info("STARTING IMAGE MODEL TRAINING")
        logger.info("=" * 70)

        splits = self.load_data()
        if 'train' not in splits:
            logger.error("No training data found.")
            return None

        train_dataset = DisasterImageDataset(splits['train'], self.label2id, split='train')
        val_dataset   = DisasterImageDataset(
            splits.get('val', splits.get('test', [])), self.label2id, split='val'
        )
        test_dataset  = DisasterImageDataset(
            splits.get('test', []), self.label2id, split='test'
        )

        if len(train_dataset) == 0:
            logger.error(
                "No training images found!\n"
                "  -> Run scripts/verify_images.py first to patch image paths.\n"
                "  -> If 0 images are found there, your data_image/ folder may be missing."
            )
            return None

        class_weights = self.compute_class_weights(train_dataset)

        train_loader = DataLoader(
            train_dataset, batch_size=32, shuffle=True,
            num_workers=4, pin_memory=True, persistent_workers=True,
        )
        val_loader = DataLoader(
            val_dataset, batch_size=64, shuffle=False,
            num_workers=2, pin_memory=True,
        ) if len(val_dataset) > 0 else None
        test_loader = DataLoader(
            test_dataset, batch_size=64, shuffle=False,
            num_workers=2, pin_memory=True,
        ) if len(test_dataset) > 0 else None

        model = EfficientNetClassifier(num_classes=self.num_labels, dropout=0.3)
        model.to(device)
        logger.info(f"EfficientNet-B0 parameters: {model.count_parameters():,}")

        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)

        # Cosine annealing over total steps
        total_steps = len(train_loader) * 10  # 10 epochs
        scheduler   = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=1e-6
        )

        # --- Training loop ---
        num_epochs  = 10
        best_f1     = 0.0
        best_epoch  = 0
        best_weights = None

        print(f"\n{'Epoch':>6}  {'Train Loss':>12}  {'Val Acc':>9}  {'Val F1':>9}  {'Time':>8}")
        print("-" * 55)

        for epoch in range(1, num_epochs + 1):
            t0 = time.time()

            train_loss = self.train_epoch(model, train_loader, optimizer, criterion, scheduler)
            elapsed    = time.time() - t0

            val_str = ""
            if val_loader:
                true_labels, predictions = self.evaluate_loader(model, val_loader)
                present = sorted(set(true_labels) | set(predictions))
                val_acc = accuracy_score(true_labels, predictions)
                val_f1  = f1_score(true_labels, predictions,
                                   average='weighted', labels=present, zero_division=0)
                val_str = f"  {val_acc:>9.4f}  {val_f1:>9.4f}"

                if val_f1 > best_f1:
                    best_f1      = val_f1
                    best_epoch   = epoch
                    best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                val_str = "  {'N/A':>9}  {'N/A':>9}"

            print(f"{epoch:>6}  {train_loss:>12.4f}{val_str}  {elapsed:>7.1f}s")

        print(f"\nBest val F1: {best_f1:.4f} at epoch {best_epoch}")

        # Restore best weights
        if best_weights is not None:
            model.load_state_dict(best_weights)

        # --- Test set evaluation ---
        if test_loader:
            print("\n" + "=" * 70)
            print("TEST SET RESULTS")
            print("=" * 70)
            true_labels, predictions = self.evaluate_loader(model, test_loader)
            present       = sorted(set(true_labels) | set(predictions))
            present_names = [self.id2label[i] for i in present]

            accuracy                = accuracy_score(true_labels, predictions)
            precision, recall, f1, _ = precision_recall_fscore_support(
                true_labels, predictions, average='weighted', zero_division=0
            )
            print(f"Accuracy  : {accuracy:.4f}  ({accuracy*100:.2f}%)")
            print(f"F1-Score  : {f1:.4f}")
            print(f"Precision : {precision:.4f}")
            print(f"Recall    : {recall:.4f}")
            print(f"Samples   : {len(true_labels)}")
            print("\n" + classification_report(
                true_labels, predictions,
                labels=present, target_names=present_names, zero_division=0,
            ))

        # --- Save ---
        self._save(model)
        return model

    def _save(self, model: EfficientNetClassifier):
        save_path = self.models_dir / 'trained' / 'image_classifier'
        save_path.mkdir(parents=True, exist_ok=True)

        torch.save(model.state_dict(), save_path / 'model_weights.pt')

        # Save config for loading later
        model_config = {
            'architecture':    'efficientnet_b0',
            'num_classes':     self.num_labels,
            'disaster_classes': self.disaster_classes,
            'label2id':        self.label2id,
            'id2label':        {str(k): v for k, v in self.id2label.items()},
            'input_size':      [224, 224],
            'imagenet_mean':   IMAGENET_MEAN,
            'imagenet_std':    IMAGENET_STD,
        }
        with open(save_path / 'model_config.json', 'w') as f:
            json.dump(model_config, f, indent=2)

        logger.info(f"[SUCCESS] Image model saved: {save_path}")
        print(f"\nModel saved to: {save_path}")
        print("Next: python scripts/evaluate_image_model.py")


def main():
    print("=" * 70)
    print("DISASTER CLASSIFICATION - IMAGE MODEL TRAINING")
    print("=" * 70)
    print("Architecture : EfficientNet-B0 (~5.3M params)")
    print("Task         : 4-class disaster classification")
    print()

    if torch.cuda.is_available():
        print(f"[GPU] {torch.cuda.get_device_name(0)}")
    else:
        print("[CPU] No GPU detected — training will be slow")

    trainer = ImageClassifierTrainer()
    result  = trainer.train()

    if result is None:
        print("\n[ERROR] Training failed or no images found.")
        print("  -> Run: python scripts/verify_images.py")


if __name__ == '__main__':
    main()