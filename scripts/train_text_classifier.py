"""
Text Classification Training Script
Trains a disaster classification model using DistilBERT

This script:
1. Loads preprocessed disaster data (from splits_preprocessed/)
2. Fine-tunes DistilBERT for disaster type classification
3. Handles class imbalance via weighted loss
4. Saves the trained model + label mapping
5. Reports per-class metrics on the test set
"""
import argparse
import torch
print(torch.cuda.is_available())
print(torch.version.cuda)
import json
import yaml
import torch
import torch.nn as nn
from pathlib import Path
from collections import Counter
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from torch.utils.data import Dataset
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    classification_report,
)
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"Using device: {device}")


# -----------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------

class DisasterDataset(Dataset):
    """PyTorch Dataset for disaster text classification"""

    def __init__(self, texts: list, labels: list, tokenizer, max_length: int = 128):
        self.texts      = texts
        self.labels     = labels
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            str(self.texts[idx]),
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
        )
        return {
            'input_ids':      encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels':         torch.tensor(self.labels[idx], dtype=torch.long),
        }


# -----------------------------------------------------------------------
# Weighted-loss Trainer (handles class imbalance)
# -----------------------------------------------------------------------

class WeightedTrainer(Trainer):
    """Trainer subclass that uses class-weighted cross-entropy loss"""

    def __init__(self, class_weights: torch.Tensor, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights.to(device)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels  = inputs.pop('labels')
        outputs = model(**inputs)
        logits  = outputs.logits
        loss    = nn.CrossEntropyLoss(weight=self.class_weights)(logits, labels)
        return (loss, outputs) if return_outputs else loss


# -----------------------------------------------------------------------
# Main trainer class
# -----------------------------------------------------------------------

class DisasterClassifierTrainer:
    """Trains and evaluates a DistilBERT disaster classification model"""

    # Try preprocessed splits first, fall back to raw splits
    SPLITS_CANDIDATES = ['splits_preprocessed', 'splits']

    def __init__(self, config_path: str = 'config/config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.processed_data_dir = Path(self.config['PATHS']['PROCESSED_DATA'])
        self.models_dir         = Path(self.config['PATHS']['MODELS_DIR'])
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.disaster_classes = self.config['DISASTER_CLASSES']
        self.num_labels       = len(self.disaster_classes)
        self.label2id         = {lbl: i for i, lbl in enumerate(self.disaster_classes)}
        self.id2label         = {i: lbl for lbl, i in self.label2id.items()}

        logger.info(f"Classes ({self.num_labels}): {self.disaster_classes}")

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def _find_splits_dir(self) -> Path:
        for candidate in self.SPLITS_CANDIDATES:
            p = self.processed_data_dir / candidate
            if p.exists() and any(p.glob('*.json')):
                logger.info(f"Using splits from: {p}")
                return p
        raise FileNotFoundError(
            f"No split JSON files found. Checked: "
            + ", ".join(str(self.processed_data_dir / c) for c in self.SPLITS_CANDIDATES)
        )

    def load_data(self) -> dict:
        splits_dir = self._find_splits_dir()
        splits     = {}

        for split_name in ('train', 'val', 'test'):
            filepath = splits_dir / f'{split_name}.json'
            if not filepath.exists():
                logger.warning(f"Split not found: {filepath}")
                continue
            with open(filepath, 'r', encoding='utf-8') as f:
                splits[split_name] = json.load(f)
            logger.info(f"Loaded {len(splits[split_name]):>6,} {split_name} samples")

        return splits

    # ------------------------------------------------------------------
    # Dataset preparation
    # ------------------------------------------------------------------

    def _encode_sample(self, item: dict) -> tuple[str, int] | None:
        """
        Return (text, label_id) for a sample, or None if it should be skipped.
        Skips samples whose disaster_type is not in the known classes.
        """
        text         = item.get('text', '').strip()
        disaster     = item.get('disaster_type', '')

        if not text:
            return None

        if disaster not in self.label2id:
            logger.debug(f"Unknown class '{disaster}' — skipping sample {item.get('id','?')}")
            return None

        return text, self.label2id[disaster]

    def prepare_datasets(self, splits: dict, tokenizer) -> dict:
        datasets = {}
        label_counts = Counter()

        for split_name, data in splits.items():
            texts, labels = [], []
            skipped = 0

            for item in data:
                result = self._encode_sample(item)
                if result is None:
                    skipped += 1
                    continue
                text, label = result
                texts.append(text)
                labels.append(label)
                if split_name == 'train':
                    label_counts[label] += 1

            if skipped:
                logger.warning(f"{split_name}: skipped {skipped} samples (unknown class or empty text)")

            datasets[split_name] = DisasterDataset(texts, labels, tokenizer)
            logger.info(f"{split_name}: {len(texts)} usable samples")

        return datasets, label_counts

    # ------------------------------------------------------------------
    # Class weights
    # ------------------------------------------------------------------

    def compute_class_weights(self, label_counts: Counter) -> torch.Tensor:
        """
        Inverse-frequency class weights so minority classes get more attention.
        weight_i = total_samples / (num_classes * count_i)
        """
        total = sum(label_counts.values())
        weights = torch.ones(self.num_labels)

        for label_id, count in label_counts.items():
            if count > 0:
                weights[label_id] = total / (self.num_labels * count)

        logger.info("Class weights:")
        for i, w in enumerate(weights):
            logger.info(f"  {self.id2label[i]:22s}: {w:.4f}  (n={label_counts.get(i, 0)})")

        return weights

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def compute_metrics(self, eval_pred):
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)

        accuracy               = accuracy_score(labels, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, predictions, average='weighted', zero_division=0
        )
        return {
            'accuracy':  accuracy,
            'f1':        f1,
            'precision': precision,
            'recall':    recall,
        }

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self):
        logger.info("=" * 70)
        logger.info("STARTING MODEL TRAINING")
        logger.info("=" * 70)

        # Load data
        splits = self.load_data()
        if 'train' not in splits:
            logger.error("No training data found — aborting.")
            return None, None, None

        # Tokenizer + model
        model_name = 'distilbert-base-uncased'
        logger.info(f"Loading {model_name}...")

        tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        model     = DistilBertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=self.num_labels,
            id2label=self.id2label,
            label2id=self.label2id,
        )
        model.to(device)
        logger.info(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

        # Prepare datasets
        datasets, label_counts = self.prepare_datasets(splits, tokenizer)
        if len(datasets.get('train', [])) == 0:
            logger.error("Training dataset is empty after filtering — aborting.")
            return None, None, None

        # Class weights
        class_weights = self.compute_class_weights(label_counts)

        # Determine batch size: larger on GPU
        batch_size = 16 if device.type == 'cuda' else 16

        # Training arguments
        training_args = TrainingArguments(
            output_dir=str(self.models_dir / 'checkpoints'),
            num_train_epochs=4,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=2e-5,
            warmup_ratio=0.1,           # 10% of steps for warmup
            weight_decay=0.01,
            logging_dir=str(self.models_dir / 'logs'),
            logging_steps=50,
            eval_strategy='epoch',  # current transformers spelling
            save_strategy='epoch',
            load_best_model_at_end=True,
            metric_for_best_model='f1',
            greater_is_better=True,
            save_total_limit=2,
            fp16=torch.cuda.is_available(),  # mixed precision on GPU only
            report_to='none',               # disable wandb/tensorboard unless configured
        )

        trainer = WeightedTrainer(
            class_weights=class_weights,
            model=model,
            args=training_args,
            train_dataset=datasets['train'],
            eval_dataset=datasets.get('val', datasets.get('test')),
            compute_metrics=self.compute_metrics,
        )

        logger.info("\n" + "=" * 70)
        logger.info("TRAINING STARTED")
        logger.info("=" * 70 + "\n")

        train_result = trainer.train()

        logger.info("\n" + "=" * 70)
        logger.info("TRAINING COMPLETE")
        logger.info("=" * 70)
        logger.info(f"Training loss: {train_result.training_loss:.4f}")

        # Evaluate on test set
        if 'test' in datasets:
            self._evaluate_test(trainer, datasets['test'], tokenizer)

        # Save
        self._save(trainer, model, tokenizer)

        return trainer, model, tokenizer

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------

    def _evaluate_test(self, trainer, test_dataset, tokenizer):
        logger.info("\nEvaluating on test set...")
        test_results = trainer.evaluate(test_dataset)

        logger.info("\n" + "=" * 70)
        logger.info("TEST SET RESULTS")
        logger.info("=" * 70)
        logger.info(f"Accuracy  : {test_results['eval_accuracy']:.4f}")
        logger.info(f"F1        : {test_results['eval_f1']:.4f}")
        logger.info(f"Precision : {test_results['eval_precision']:.4f}")
        logger.info(f"Recall    : {test_results['eval_recall']:.4f}")

        # Per-class breakdown
        preds_output = trainer.predict(test_dataset)
        predictions  = np.argmax(preds_output.predictions, axis=1)
        true_labels  = preds_output.label_ids

        logger.info("\nPer-class report:")
        # Only use labels/names that actually appear in this split
        present_labels = sorted(set(true_labels) | set(predictions))
        present_names  = [self.id2label[i] for i in present_labels]

        report = classification_report(
            true_labels,
            predictions,
            labels=present_labels,
            target_names=present_names,
            zero_division=0,
        )
        for line in report.splitlines():
            logger.info("  " + line)

        logger.info("=" * 70)

    # ------------------------------------------------------------------
    # Saving
    # ------------------------------------------------------------------

    def _save(self, trainer, model, tokenizer):
        save_path = self.models_dir / 'trained' / 'disaster_classifier'
        save_path.mkdir(parents=True, exist_ok=True)

        trainer.save_model(str(save_path))
        tokenizer.save_pretrained(str(save_path))

        # Save label mapping
        label_map_path = save_path / 'label_mapping.json'
        with open(label_map_path, 'w') as f:
            json.dump({
                'label2id':        self.label2id,
                'id2label':        {str(k): v for k, v in self.id2label.items()},
                'disaster_classes': self.disaster_classes,
            }, f, indent=2)

        logger.info(f"\n[SUCCESS] Model saved    : {save_path}")
        logger.info(f"[SUCCESS] Label mapping  : {label_map_path}")


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    print("=" * 70)
    print("DISASTER CLASSIFICATION - MODEL TRAINING")
    print("=" * 70)

    if torch.cuda.is_available():
        print(f"[GPU] {torch.cuda.get_device_name(0)}")
    else:
        print("[CPU] No GPU detected — training will be slower but functional")

    print()

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config/config.yaml')
    args = parser.parse_args()

    trainer_obj = DisasterClassifierTrainer(config_path=args.config)
    result = trainer_obj.train()

    if result[0] is None:
        print("\n[ERROR] Training failed — check logs above.")
        return

    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    print("1. Evaluate:     python scripts/evaluate_model.py")
    print("2. Predict:      python scripts/predict.py")
    print("3. View logs:    check models/logs/")
    print("=" * 70)


if __name__ == "__main__":
    main()