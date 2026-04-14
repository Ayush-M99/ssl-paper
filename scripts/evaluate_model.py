"""
Model Evaluation Script
Evaluates trained disaster classification model

This script:
1. Loads the trained model
2. Tests on test set (preprocessed)
3. Prints detailed overall + per-class + per-event metrics
4. Shows confusion matrix
5. Displays sample predictions
6. Saves full results to JSON
"""

import json
import yaml
import torch
from pathlib import Path
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)
from collections import defaultdict
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"Using device: {device}")

# Prefer preprocessed splits, fall back to raw
SPLITS_CANDIDATES = ['splits_preprocessed', 'splits']


class DisasterClassifierEvaluator:
    """Evaluates a trained disaster classification model"""

    def __init__(self, config_path: str = 'config/config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.processed_data_dir = Path(self.config['PATHS']['PROCESSED_DATA'])
        self.models_dir         = Path(self.config['PATHS']['MODELS_DIR'])
        self.model_path         = self.models_dir / 'trained' / 'disaster_classifier'

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. "
                "Please run train_text_classifier.py first."
            )

        logger.info(f"Model path: {self.model_path}")

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load_model(self):
        """Load model and tokenizer onto the correct device"""
        logger.info(f"Loading model from: {self.model_path}")

        tokenizer = DistilBertTokenizer.from_pretrained(str(self.model_path))
        model     = DistilBertForSequenceClassification.from_pretrained(
            str(self.model_path)
        )
        model.to(device)   # <-- GPU/CPU
        model.eval()

        label_map_path = self.model_path / 'label_mapping.json'
        with open(label_map_path, 'r') as f:
            label_mapping = json.load(f)

        self.id2label = {int(k): v for k, v in label_mapping['id2label'].items()}
        self.label2id = label_mapping['label2id']

        logger.info(f"Loaded — {len(self.id2label)} classes")
        return model, tokenizer

    def _find_splits_dir(self) -> Path:
        for candidate in SPLITS_CANDIDATES:
            p = self.processed_data_dir / candidate
            if (p / 'test.json').exists():
                logger.info(f"Using test data from: {p}")
                return p
        raise FileNotFoundError(
            "test.json not found. Checked: "
            + ", ".join(str(self.processed_data_dir / c) for c in SPLITS_CANDIDATES)
        )

    def load_test_data(self) -> list:
        test_path = self._find_splits_dir() / 'test.json'
        with open(test_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        logger.info(f"Loaded {len(data)} test samples")
        return data

    # ------------------------------------------------------------------
    # Prediction (batched)
    # ------------------------------------------------------------------

    def predict_batch(
        self,
        model,
        tokenizer,
        texts: list,
        batch_size: int = 32,
    ) -> tuple[list, list]:
        """
        Run batched inference.
        Returns:
            predictions   — list of predicted label indices
            all_probs     — list of full probability vectors (one per sample)
        """
        all_preds = []
        all_probs = []

        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start: start + batch_size]

            inputs = tokenizer(
                batch_texts,
                return_tensors='pt',
                max_length=128,
                padding=True,
                truncation=True,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)
                probs   = torch.softmax(outputs.logits, dim=1).cpu().numpy()

            preds = np.argmax(probs, axis=1).tolist()
            all_preds.extend(preds)
            all_probs.extend(probs.tolist())

            if (start // batch_size) % 10 == 0:
                logger.info(f"  Predicted {min(start + batch_size, len(texts))}/{len(texts)}")

        return all_preds, all_probs

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def _filter_valid(self, test_data: list) -> tuple[list, list, list]:
        """
        Return (texts, true_label_ids, filtered_items) skipping samples
        whose disaster_type is not in the trained label set.
        """
        texts, labels, items = [], [], []
        skipped = 0

        for item in test_data:
            disaster = item.get('disaster_type', '')
            text     = item.get('text', '').strip()

            if not text or disaster not in self.label2id:
                skipped += 1
                continue

            texts.append(text)
            labels.append(self.label2id[disaster])
            items.append(item)

        if skipped:
            logger.warning(f"Skipped {skipped} samples (unknown class or empty text)")

        return texts, labels, items

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self) -> dict:
        logger.info("=" * 70)
        logger.info("MODEL EVALUATION")
        logger.info("=" * 70)

        model, tokenizer = self.load_model()
        test_data        = self.load_test_data()

        texts, true_labels, valid_items = self._filter_valid(test_data)

        if not texts:
            logger.error("No valid test samples found after filtering.")
            return {}

        logger.info(f"\nRunning inference on {len(texts)} samples...")
        predictions, all_probs = self.predict_batch(model, tokenizer, texts)

        class_names = [self.id2label[i] for i in range(len(self.id2label))]

        # ---- Overall metrics ----------------------------------------
        accuracy               = accuracy_score(true_labels, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels, predictions, average='weighted', zero_division=0
        )

        print("\n" + "=" * 70)
        print("OVERALL PERFORMANCE")
        print("=" * 70)
        print(f"Accuracy  : {accuracy:.4f}  ({accuracy*100:.2f}%)")
        print(f"F1-Score  : {f1:.4f}")
        print(f"Precision : {precision:.4f}")
        print(f"Recall    : {recall:.4f}")
        print(f"Samples   : {len(texts)}")
        print("=" * 70)

        # ---- Per-class report ---------------------------------------
        print("\n" + "=" * 70)
        print("PER-CLASS PERFORMANCE")
        print("=" * 70)
# Find this:
# print(classification_report(
#     true_labels, predictions,
#     target_names=class_names,
#     zero_division=0,
# ))

        # Replace with:
        present_labels = sorted(set(true_labels) | set(predictions))
        present_names  = [self.id2label[i] for i in present_labels]

        print(classification_report(
            true_labels, predictions,
            labels=present_labels,
            target_names=present_names,
            zero_division=0,
        ))

        # ---- Confusion matrix ---------------------------------------
        cm = confusion_matrix(true_labels, predictions)
        print("=" * 70)
        print("CONFUSION MATRIX  (rows=true, cols=predicted)")
        print("=" * 70)
        col_w = 12
        header = f"{'':14s}" + "".join(f"{n[:col_w]:>{col_w}}" for n in class_names)
        print(header)
        print("-" * len(header))
        for i, row in enumerate(cm):
            row_str = f"{class_names[i][:14]:14s}" + "".join(f"{v:>{col_w}}" for v in row)
            print(row_str)
        print("=" * 70)

        # ---- Per-event breakdown ------------------------------------
        self._print_per_event_metrics(valid_items, true_labels, predictions)

        # ---- Sample predictions -------------------------------------
        self._print_sample_predictions(texts, true_labels, predictions, all_probs, class_names)

        # ---- Save results -------------------------------------------
        results = {
            'accuracy':         float(accuracy),
            'f1_score':         float(f1),
            'precision':        float(precision),
            'recall':           float(recall),
            'num_samples':      len(texts),
            'confusion_matrix': cm.tolist(),
            'class_names':      class_names,
        }

        results_path = self.models_dir / 'evaluation_results.json'
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        logger.info(f"\n[SUCCESS] Results saved to: {results_path}")

        return results

    # ------------------------------------------------------------------
    # Per-event breakdown
    # ------------------------------------------------------------------

    def _print_per_event_metrics(self, items, true_labels, predictions):
        """Show accuracy per disaster event (e.g. hurricane_harvey)"""
        event_data = defaultdict(lambda: {'true': [], 'pred': []})

        for item, true, pred in zip(items, true_labels, predictions):
            event = item.get('event_name', 'unknown')
            event_data[event]['true'].append(true)
            event_data[event]['pred'].append(pred)

        print("\n" + "=" * 70)
        print("PER-EVENT ACCURACY")
        print("=" * 70)
        print(f"  {'Event':28s}  {'Samples':>7}  {'Accuracy':>9}  {'F1':>7}")
        print("-" * 60)

        for event, d in sorted(event_data.items()):
            acc = accuracy_score(d['true'], d['pred'])
            f1  = f1_score(d['true'], d['pred'], average='weighted', zero_division=0)
            print(f"  {event[:28]:28s}  {len(d['true']):>7}  {acc:>9.4f}  {f1:>7.4f}")

        print("=" * 70)

    # ------------------------------------------------------------------
    # Sample predictions
    # ------------------------------------------------------------------

    def _print_sample_predictions(
        self, texts, true_labels, predictions, all_probs, class_names, n: int = 5
    ):
        print("\n" + "=" * 70)
        print(f"SAMPLE PREDICTIONS (first {n})")
        print("=" * 70)

        for i in range(min(n, len(texts))):
            true_lbl = self.id2label[true_labels[i]]
            pred_lbl = self.id2label[predictions[i]]
            correct  = " CORRECT" if true_lbl == pred_lbl else "✗ WRONG"
            probs    = all_probs[i]

            print(f"\nSample {i+1}: {correct}")
            print(f"  Text      : {texts[i][:120]}{'...' if len(texts[i]) > 120 else ''}")
            print(f"  True      : {true_lbl}")
            print(f"  Predicted : {pred_lbl}  (confidence: {max(probs):.2%})")
            print(f"  All probs : " + "  ".join(
                f"{name}={p:.2%}" for name, p in zip(class_names, probs)
            ))
            print("-" * 70)


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    print("=" * 70)
    print("DISASTER CLASSIFICATION - MODEL EVALUATION")
    print("=" * 70)

    try:
        evaluator = DisasterClassifierEvaluator()
        results   = evaluator.evaluate()

        if results:
            print("\n" + "=" * 70)
            print("EVALUATION COMPLETE!")
            print("=" * 70)
            print("Results saved to: models/evaluation_results.json")
            print("\nNext steps:")
            print("  python scripts/predict.py   — run predictions on new text")
            print("=" * 70)

    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
    except Exception as e:
        print(f"\n[ERROR] Evaluation failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()