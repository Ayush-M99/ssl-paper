"""
Image Model Evaluation Script
Mirrors evaluate_model.py structure for easy comparison.
Supports full test set evaluation AND manual single/batch image prediction.

Usage:
    python scripts/evaluate_image_model.py                          # full test set evaluation
    python scripts/evaluate_image_model.py --predict                # interactive mode
    python scripts/evaluate_image_model.py --image path/to/img.jpg  # single image
    python scripts/evaluate_image_model.py --images img1.jpg img2.jpg img3.jpg  # batch
"""

import sys
import json
import yaml
import torch
import torch.nn as nn
from pathlib import Path
# from collections import defaultdictgh repo create realtime-socialmedia-classification --public --source . --remote origin --push
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image, UnidentifiedImageError
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)
import logging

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

EVAL_TRANSFORMS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ---------------------------------------------------------------------------
# Model (keep in sync with train_image_classifier.py)
# ---------------------------------------------------------------------------

class EfficientNetClassifier(nn.Module):

    def __init__(self, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.backbone = timm.create_model(
            'efficientnet_b0', pretrained=False, num_classes=0, global_pool='avg'
        )
        in_features = self.backbone.num_features
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_classes),
        )

    def forward(self, pixel_values):
        return self.classifier(self.backbone(pixel_values))


# ---------------------------------------------------------------------------
# Dataset (eval only)
# ---------------------------------------------------------------------------

class ImageEvalDataset(torch.utils.data.Dataset):

    def __init__(self, samples: list, label2id: dict):
        self.label2id = label2id
        self.samples  = [
            s for s in samples
            if s.get('has_image') and s.get('image_path')
            and s.get('disaster_type') in label2id
        ]
        logger.info(f"  Eval dataset: {len(self.samples)} samples with images")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        label  = self.label2id[sample['disaster_type']]
        try:
            img = Image.open(sample['image_path']).convert('RGB')
            img = EVAL_TRANSFORMS(img)
        except (UnidentifiedImageError, FileNotFoundError, OSError):
            img = torch.zeros(3, 224, 224)
        return {
            'pixel_values': img,
            'labels':       torch.tensor(label, dtype=torch.long),
            'meta':         json.dumps({
                'event_name':    sample.get('event_name', 'unknown'),
                'disaster_type': sample.get('disaster_type', ''),
                'image_path':    sample.get('image_path', ''),
            }),
        }


# ---------------------------------------------------------------------------
# Full Test Set Evaluator
# ---------------------------------------------------------------------------

class ImageModelEvaluator:

    SPLITS_CANDIDATES = ['splits_preprocessed', 'splits']

    def __init__(self, config_path: str = 'config/config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.processed_data_dir = Path(self.config['PATHS']['PROCESSED_DATA'])
        self.models_dir         = Path(self.config['PATHS']['MODELS_DIR'])
        self.model_path         = self.models_dir / 'trained' / 'image_classifier'

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Image model not found at {self.model_path}.\n"
                "  -> Run: python scripts/train_image_classifier.py"
            )

    def load_model(self) -> tuple:
        with open(self.model_path / 'model_config.json', 'r') as f:
            model_config = json.load(f)

        self.id2label    = {int(k): v for k, v in model_config['id2label'].items()}
        self.label2id    = model_config['label2id']
        self.num_classes = model_config['num_classes']

        model = EfficientNetClassifier(num_classes=self.num_classes)
        state_dict = torch.load(
            self.model_path / 'model_weights.pt',
            map_location=device,
            weights_only=True,
        )
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()

        logger.info(f"Model loaded from {self.model_path}")
        return model, model_config

    def _find_test_path(self) -> Path:
        for candidate in self.SPLITS_CANDIDATES:
            p = self.processed_data_dir / candidate / 'test.json'
            if p.exists():
                return p
        raise FileNotFoundError("test.json not found.")

    def evaluate(self) -> dict:
        model, model_config = self.load_model()

        test_path = self._find_test_path()
        with open(test_path, 'r', encoding='utf-8') as f:
            test_data = json.load(f)
        logger.info(f"Loaded {len(test_data)} test samples")

        dataset = ImageEvalDataset(test_data, self.label2id)
        if len(dataset) == 0:
            logger.error("No test images available. Run verify_images.py first.")
            return {}

        loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=2)

        all_preds, all_labels, all_probs, all_meta = [], [], [], []

        with torch.no_grad():
            for batch in loader:
                pixel_values = batch['pixel_values'].to(device)
                labels       = batch['labels'].to(device)
                logits       = model(pixel_values)
                probs        = torch.softmax(logits, dim=1).cpu().numpy()
                preds        = np.argmax(probs, axis=1)

                all_preds.extend(preds.tolist())
                all_labels.extend(labels.cpu().numpy().tolist())
                all_probs.extend(probs.tolist())
                all_meta.extend(batch['meta'])

        true_labels   = np.array(all_labels)
        predictions   = np.array(all_preds)
        present       = sorted(set(true_labels) | set(predictions))
        present_names = [self.id2label[i] for i in present]

        accuracy                 = accuracy_score(true_labels, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels, predictions, average='weighted', zero_division=0
        )

        print("\n" + "=" * 70)
        print("IMAGE MODEL - OVERALL PERFORMANCE")
        print("=" * 70)
        print(f"Accuracy  : {accuracy:.4f}  ({accuracy*100:.2f}%)")
        print(f"F1-Score  : {f1:.4f}")
        print(f"Precision : {precision:.4f}")
        print(f"Recall    : {recall:.4f}")
        print(f"Samples   : {len(true_labels)}")

        print("\n" + "=" * 70)
        print("PER-CLASS PERFORMANCE")
        print("=" * 70)
        print(classification_report(
            true_labels, predictions,
            labels=present, target_names=present_names, zero_division=0,
        ))

        cm = confusion_matrix(true_labels, predictions, labels=present)
        print("=" * 70)
        print("CONFUSION MATRIX")
        print("=" * 70)
        col_w = 12
        print(f"{'':14s}" + "".join(f"{n[:col_w]:>{col_w}}" for n in present_names))
        for i, row in enumerate(cm):
            row_str = f"{present_names[i][:14]:14s}" + "".join(f"{v:>{col_w}}" for v in row)
            print(row_str)

        meta_parsed = [json.loads(m) for m in all_meta]
        self._print_per_event(meta_parsed, true_labels.tolist(), predictions.tolist())
        self._print_samples(meta_parsed, true_labels.tolist(), predictions.tolist(), all_probs)

        results = {
            'model':            'efficientnet_b0',
            'accuracy':         float(accuracy),
            'f1_score':         float(f1),
            'precision':        float(precision),
            'recall':           float(recall),
            'num_samples':      int(len(true_labels)),
            'confusion_matrix': cm.tolist(),
            'class_names':      present_names,
        }
        results_path = self.models_dir / 'image_evaluation_results.json'
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved: {results_path}")
        return results

    def _print_per_event(self, meta_list, true_labels, predictions):
        event_data = defaultdict(lambda: {'true': [], 'pred': []})
        for meta, true, pred in zip(meta_list, true_labels, predictions):
            event_data[meta['event_name']]['true'].append(true)
            event_data[meta['event_name']]['pred'].append(pred)

        print("\n" + "=" * 70)
        print("PER-EVENT ACCURACY")
        print("=" * 70)
        print(f"  {'Event':28s}  {'Samples':>7}  {'Accuracy':>9}  {'F1':>7}")
        for event, d in sorted(event_data.items()):
            present = sorted(set(d['true']) | set(d['pred']))
            acc = accuracy_score(d['true'], d['pred'])
            f1  = f1_score(d['true'], d['pred'],
                           average='weighted', labels=present, zero_division=0)
            print(f"  {event[:28]:28s}  {len(d['true']):>7}  {acc:>9.4f}  {f1:>7.4f}")

    def _print_samples(self, meta_list, true_labels, predictions, all_probs, n: int = 5):
        print("\n" + "=" * 70)
        print(f"SAMPLE PREDICTIONS (first {n})")
        print("=" * 70)
        for i in range(min(n, len(true_labels))):
            true_lbl = self.id2label[true_labels[i]]
            pred_lbl = self.id2label[predictions[i]]
            correct  = "[CORRECT]" if true_lbl == pred_lbl else "[WRONG]"
            conf     = max(all_probs[i])
            print(f"\nSample {i+1}: {correct}")
            print(f"  Image     : {meta_list[i].get('image_path', '')[-60:]}")
            print(f"  True      : {true_lbl}")
            print(f"  Predicted : {pred_lbl}  (confidence: {conf:.2%})")
            prob_str = "  ".join(
                f"{self.id2label[j]}={all_probs[i][j]:.2%}"
                for j in range(len(self.id2label))
            )
            print(f"  All probs : {prob_str}")


# ---------------------------------------------------------------------------
# Interactive / Manual Predictor
# ---------------------------------------------------------------------------

class DisasterImagePredictor:
    """Predict disaster type from any image path — interactive or scripted."""

    def __init__(self, config_path: str = 'config/config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.models_dir = Path(self.config['PATHS']['MODELS_DIR'])
        self.model_path = self.models_dir / 'trained' / 'image_classifier'

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Image model not found at {self.model_path}.\n"
                "  -> Run: python scripts/train_image_classifier.py"
            )

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._load_model()

    def _load_model(self):
        with open(self.model_path / 'model_config.json', 'r') as f:
            model_config = json.load(f)

        self.id2label    = {int(k): v for k, v in model_config['id2label'].items()}
        self.label2id    = model_config['label2id']
        self.num_classes = model_config['num_classes']

        self.model = EfficientNetClassifier(num_classes=self.num_classes)
        state_dict = torch.load(
            self.model_path / 'model_weights.pt',
            map_location=self.device,
            weights_only=True,
        )
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        print(f"Model loaded. Classes: {list(self.id2label.values())}")

    def predict_image(self, image_path: str) -> dict:
        # Strip surrounding quotes — happens when dragging files into terminal
        path = Path(image_path.strip().strip('"').strip("'"))

        if not path.exists():
            return {'error': f'File not found: {path}'}

        try:
            img = Image.open(path).convert('RGB')
        except (UnidentifiedImageError, OSError) as e:
            return {'error': f'Could not open image: {e}'}

        tensor = EVAL_TRANSFORMS(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs  = torch.softmax(logits, dim=1).cpu().numpy()[0]

        pred_id    = int(np.argmax(probs))
        pred_label = self.id2label[pred_id]
        confidence = float(probs[pred_id])
        all_probs  = {self.id2label[j]: float(probs[j]) for j in range(len(self.id2label))}

        return {
            'image_path':        str(path),
            'predicted_class':   pred_label,
            'confidence':        confidence,
            'all_probabilities': all_probs,
        }

    def print_result(self, result: dict):
        if 'error' in result:
            print(f"  [ERROR] {result['error']}")
            return

        label = result['predicted_class']
        conf  = result['confidence']
        bar   = '[' + '#' * int(conf * 20) + '-' * (20 - int(conf * 20)) + ']'

        print(f"\n  Image      : {result['image_path'][-70:]}")
        print(f"  Prediction : {label.upper()}")
        print(f"  Confidence : {bar} {conf:.1%}")
        print(f"  All probs  :")
        for cls, prob in sorted(result['all_probabilities'].items(),
                                key=lambda x: x[1], reverse=True):
            filled   = int(prob * 20)
            mini_bar = '[' + '#' * filled + '-' * (20 - filled) + ']'
            print(f"    {cls:15s} {mini_bar} {prob:.1%}")

    def run_interactive(self):
        print("\nPaste an image path to classify it.")
        print("You can also paste multiple comma-separated paths at once.")
        print("Type 'quit' to exit.\n")

        while True:
            try:
                raw = input("Image path > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break

            if not raw or raw.lower() in ('quit', 'exit', 'q'):
                print("Exiting.")
                break

            # Support comma-separated paths for quick batch input
            paths = [p.strip().strip('"').strip("'") for p in raw.split(',') if p.strip()]
            for path in paths:
                result = self.predict_image(path)
                self.print_result(result)

    def run_batch(self, image_paths: list):
        print(f"\nRunning batch prediction on {len(image_paths)} images...\n")
        results = []
        for i, path in enumerate(image_paths, 1):
            print(f"--- Image {i}/{len(image_paths)} ---")
            result = self.predict_image(path)
            self.print_result(result)
            results.append(result)

        output_path = self.models_dir / 'manual_predictions.json'
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Disaster Image Classifier')
    group  = parser.add_mutually_exclusive_group()
    group.add_argument('--evaluate', action='store_true',
                       help='Run full evaluation on test set (default behavior)')
    group.add_argument('--predict',  action='store_true',
                       help='Interactive single-image prediction mode')
    group.add_argument('--image',    type=str,
                       help='Predict a single image by path')
    group.add_argument('--images',   type=str, nargs='+',
                       help='Predict multiple images by path')
    args = parser.parse_args()

    # Default to full evaluation if no flag given
    if not any([args.predict, args.image, args.images]):
        args.evaluate = True

    print("=" * 70)
    print("DISASTER CLASSIFICATION - IMAGE MODEL")
    print("=" * 70)

    try:
        if args.evaluate:
            evaluator = ImageModelEvaluator()
            results   = evaluator.evaluate()
            if results:
                print("\nEvaluation complete!")
                print("Results saved to: models/image_evaluation_results.json")


        elif args.predict:
            predictor = DisasterImagePredictor()
            predictor.run_interactive()

        elif args.image:
            predictor = DisasterImagePredictor()
            result    = predictor.predict_image(args.image)
            predictor.print_result(result)

        elif args.images:
            predictor = DisasterImagePredictor()
            predictor.run_batch(args.images)

    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
    except Exception as e:
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()