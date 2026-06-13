"""
Fusion Model Inference Script
Runs the trained multimodal fusion model on new text+image inputs.

Usage:
  # Single prediction (text only)
  python scripts/predict_fusion.py --text "Massive flooding in Houston neighborhoods"

  # Single prediction (text + image)
  python scripts/predict_fusion.py --text "Wildfire destroys homes" --image path/to/img.jpg

  # Batch from TSV file (columns: text<TAB>image_path, image_path optional)
  python scripts/predict_fusion.py --file tweets.tsv

  # Force text-only mode (ignore image paths even if provided)
  python scripts/predict_fusion.py --file tweets.tsv --text-only

  # Full test-set evaluation (saves to models/fusion_evaluation_results.json)
  python scripts/predict_fusion.py --eval
"""

import sys
import os
import json
import yaml
import argparse
import torch
import numpy as np
from pathlib import Path
from torchvision import transforms
from PIL import Image, UnidentifiedImageError
import logging
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
from torch.utils.data import DataLoader

sys.stdout.reconfigure(encoding='utf-8')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger(__name__)

try:
    from transformers import DistilBertTokenizer
except ImportError:
    logger.error("transformers not installed. Run: pip install transformers")
    sys.exit(1)

# Pull in EfficientNetClassifier and FusionModel / FusionDataset from training scripts
_SCRIPTS_DIR = Path(__file__).parent
sys.path.insert(0, str(_SCRIPTS_DIR))
from train_image_classifier import EfficientNetClassifier   # noqa: E402  (needed by FusionModel)
from train_fusion_model import FusionModel, FusionDataset   # noqa: E402

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

EVAL_TRANSFORMS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# Visual label prefix map for terminal output
DISASTER_EMOJI = {
    'earthquake':       '[EARTHQUAKE]',
    'flood':            '[FLOOD]',
    'wildfire':         '[WILDFIRE]',
    'hurricane':        '[HURRICANE]',
    'tornado':          '[TORNADO]',
    'tsunami':          '[TSUNAMI]',
    'landslide':        '[LANDSLIDE]',
    'volcanic_eruption':'[VOLCANIC]',
    'drought':          '[DROUGHT]',
    'avalanche':        '[AVALANCHE]',
    'not_disaster':     '[NOT DISASTER]',
}


# ===========================================================================
# Predictor
# ===========================================================================

class FusionPredictor:
    """
    Loads a trained FusionModel and runs inference on text+image items.

    Each item is a dict: {"text": str, "image_path": str | None}
    """

    def __init__(self, config_path: str = 'config/config.yaml'):
        with open(config_path, 'r') as f:
            cfg = yaml.safe_load(f)

        self.cfg        = cfg
        self.fusion_cfg = cfg['FUSION_MODEL']

        models_dir      = Path(cfg['PATHS']['MODELS_DIR'])
        self.save_dir   = models_dir / self.fusion_cfg['SAVE_SUBPATH']

        # Load fusion config (saved at training time — contains base_text_model + disaster_classes)
        fusion_config_path = self.save_dir / 'fusion_config.json'
        if not fusion_config_path.exists():
            raise FileNotFoundError(
                f"Fusion config not found at {fusion_config_path}. "
                "Train the fusion model first: python scripts/train_fusion_model.py"
            )
        with open(fusion_config_path, 'r') as f:
            saved_cfg = json.load(f)

        self.disaster_classes = saved_cfg['disaster_classes']
        self.label2id         = {lbl: i for i, lbl in enumerate(self.disaster_classes)}
        self.id2label         = {i: lbl for i, lbl in enumerate(self.disaster_classes)}
        self.num_labels       = saved_cfg['num_classes']

        # Tokenizer — load from saved tokenizer dir (no dependency on original fine-tuned model)
        tokenizer_path = self.save_dir / 'tokenizer'
        self.tokenizer = DistilBertTokenizer.from_pretrained(str(tokenizer_path))
        self.max_len   = saved_cfg['max_text_length']

        # Build model and load weights
        weights_path = self.save_dir / 'fusion_weights.pt'
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Model weights not found at {weights_path}. "
                "Train the fusion model first: python scripts/train_fusion_model.py"
            )

        self.model = FusionModel(
            text_base_model=saved_cfg['base_text_model'],
            num_classes=saved_cfg['num_classes'],
            image_feature_dim=saved_cfg['image_feature_dim'],
            text_feature_dim=saved_cfg['text_feature_dim'],
            fusion_hidden_dim=saved_cfg['fusion_hidden_dim'],
            dropout=saved_cfg['dropout'],
        )
        state = torch.load(weights_path, map_location='cpu', weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(device)
        self.model.eval()

        logger.info(
            f"Loaded FusionModel from {self.save_dir}  "
            f"({self.model.count_parameters(trainable_only=False):,} params)"
        )

    # ------------------------------------------------------------------

    def _load_image(self, image_path: str | None, text_only: bool) -> tuple:
        """Return (pixel_values tensor, has_image bool)."""
        if text_only or not image_path:
            return torch.zeros(3, 224, 224), False

        img_path = Path(os.path.normpath(image_path))
        try:
            img = Image.open(img_path).convert('RGB')
            return EVAL_TRANSFORMS(img), True
        except (UnidentifiedImageError, FileNotFoundError, OSError):
            return torch.zeros(3, 224, 224), False

    def predict(
        self,
        items: list[dict],
        batch_size: int = 16,
        text_only: bool = False,
    ) -> list[dict]:
        """
        Predict disaster type for a list of items.

        Args:
            items:      list of {"text": str, "image_path": str | None}
            batch_size: inference batch size
            text_only:  if True, ignore all image_path values

        Returns:
            list of prediction dicts with keys:
              text, image_path, image_used, predicted_class, confidence,
              top_k_predictions (list of (class, prob)), all_probabilities, fusion_strategy
        """
        results = []
        strategy = self.fusion_cfg['STRATEGY']

        for start in range(0, len(items), batch_size):
            batch_items = items[start: start + batch_size]

            # --- Tokenise text ---
            texts = [str(it.get('text', '')) for it in batch_items]
            encoding = self.tokenizer(
                texts,
                add_special_tokens=True,
                max_length=self.max_len,
                padding='max_length',
                truncation=True,
                return_tensors='pt',
            )
            input_ids      = encoding['input_ids'].to(device)
            attention_mask = encoding['attention_mask'].to(device)

            # --- Load images ---
            pixel_list, has_list = [], []
            for it in batch_items:
                pv, hi = self._load_image(it.get('image_path'), text_only)
                pixel_list.append(pv)
                has_list.append(hi)

            pixel_values = torch.stack(pixel_list).to(device)
            has_image    = torch.tensor(has_list, dtype=torch.bool).to(device)

            # --- Inference ---
            with torch.no_grad():
                logits = self.model(input_ids, attention_mask, pixel_values, has_image)
                probs  = torch.softmax(logits, dim=1).cpu().numpy()

            # --- Build results ---
            for i, it in enumerate(batch_items):
                p = probs[i]
                top_k_idx = np.argsort(p)[::-1][:3]

                results.append({
                    'text':              it.get('text', ''),
                    'image_path':        it.get('image_path'),
                    'image_used':        has_list[i],
                    'predicted_class':   self.id2label[int(top_k_idx[0])],
                    'confidence':        float(p[top_k_idx[0]]),
                    'top_k_predictions': [
                        (self.id2label[int(j)], float(p[j])) for j in top_k_idx
                    ],
                    'all_probabilities': {
                        self.id2label[j]: float(p[j]) for j in range(self.num_labels)
                    },
                    'fusion_strategy':   strategy,
                })

        return results

    # ------------------------------------------------------------------
    # Feature extraction (for t-SNE / UMAP embedding visualization)
    # ------------------------------------------------------------------

    def extract_features(
        self,
        items: list[dict],
        batch_size: int = 32,
        text_only: bool = False,
        which: str = 'joint',
    ) -> np.ndarray:
        """Return an [N, D] array of embeddings for the given items.

        which: 'joint' (2048-d gated concat), 'image' (1280-d), or 'text' (768-d).
        """
        feats = []
        for start in range(0, len(items), batch_size):
            batch_items = items[start: start + batch_size]
            texts = [str(it.get('text', '')) for it in batch_items]
            encoding = self.tokenizer(
                texts, add_special_tokens=True, max_length=self.max_len,
                padding='max_length', truncation=True, return_tensors='pt',
            )
            input_ids      = encoding['input_ids'].to(device)
            attention_mask = encoding['attention_mask'].to(device)

            pixel_list, has_list = [], []
            for it in batch_items:
                pv, hi = self._load_image(it.get('image_path'), text_only)
                pixel_list.append(pv)
                has_list.append(hi)
            pixel_values = torch.stack(pixel_list).to(device)
            has_image    = torch.tensor(has_list, dtype=torch.bool).to(device)

            with torch.no_grad():
                out = self.model.forward_features(
                    input_ids, attention_mask, pixel_values, has_image)
            feats.append(out[which].cpu().numpy())

        return np.concatenate(feats, axis=0) if feats else np.empty((0, 0))

    # ------------------------------------------------------------------
    # Full test-set evaluation
    # ------------------------------------------------------------------

    def evaluate_test_set(self, config_path: str = 'config/config.yaml', text_only: bool = False):
        """Run evaluation on the test split and save results JSON."""
        with open(config_path, 'r') as f:
            cfg = yaml.safe_load(f)

        processed_dir   = Path(cfg['PATHS']['PROCESSED_DATA'])
        eval_results_path = Path(self.fusion_cfg['EVAL_RESULTS_PATH'])

        # Find test split
        test_path = None
        for candidate in ('splits_preprocessed', 'splits'):
            fp = processed_dir / candidate / 'test.json'
            if fp.exists():
                test_path = fp
                break
        if test_path is None:
            logger.error("Test split not found.")
            return

        with open(test_path, 'r', encoding='utf-8') as f:
            test_samples = json.load(f)

        logger.info(f"Evaluating on {len(test_samples):,} test samples...")

        # Build items list — only samples whose disaster_type is in the 4-class label mapping
        items = [
            {'text': s.get('text', ''), 'image_path': s.get('image_path'), 'label': s.get('disaster_type')}
            for s in test_samples
            if s.get('disaster_type') in self.label2id and s.get('text', '').strip()
        ]
        logger.info(f"Filtered to {len(items):,} samples matching {self.disaster_classes}")

        predictions = self.predict(items, text_only=text_only)

        true_y = [self.label2id[it['label']] for it in items]
        pred_y = [self.label2id[r['predicted_class']] for r in predictions]

        present       = sorted(set(true_y) | set(pred_y))
        present_names = [self.id2label[i] for i in present]

        accuracy               = accuracy_score(true_y, pred_y)
        prec, rec, f1_w, _     = precision_recall_fscore_support(
            true_y, pred_y, average='weighted', zero_division=0
        )
        f1_macro = f1_score(true_y, pred_y, average='macro', zero_division=0)

        print("\n" + "=" * 70)
        print("FUSION MODEL — TEST SET EVALUATION")
        print("=" * 70)
        print(f"Accuracy       : {accuracy:.4f}  ({accuracy*100:.2f}%)")
        print(f"F1 (weighted)  : {f1_w:.4f}")
        print(f"F1 (macro)     : {f1_macro:.4f}")
        print(f"Precision      : {prec:.4f}")
        print(f"Recall         : {rec:.4f}")
        print(f"Samples        : {len(true_y)}")
        with_img = sum(1 for r in predictions if r['image_used'])
        print(f"With image     : {with_img}")
        print(f"Text-only      : {len(true_y) - with_img}")

        print("\n" + classification_report(
            true_y, pred_y, labels=present, target_names=present_names, zero_division=0
        ))

        # Per-class metrics
        p_arr, r_arr, f_arr, _ = precision_recall_fscore_support(
            true_y, pred_y, labels=present, zero_division=0
        )
        per_class = {
            self.id2label[present[i]]: {
                'precision': round(float(p_arr[i]), 4),
                'recall':    round(float(r_arr[i]), 4),
                'f1':        round(float(f_arr[i]), 4),
            }
            for i in range(len(present))
        }

        cm = confusion_matrix(true_y, pred_y, labels=present).tolist()

        eval_results = {
            'model':             'fusion_distilbert_efficientnet_b0',
            'strategy':          self.fusion_cfg['STRATEGY'],
            'text_only_mode':    text_only,
            'accuracy':          round(float(accuracy), 4),
            'f1_weighted':       round(float(f1_w), 4),
            'f1_macro':          round(float(f1_macro), 4),
            'precision':         round(float(prec), 4),
            'recall':            round(float(rec), 4),
            'num_samples':       len(true_y),
            'samples_with_image': int(with_img),
            'samples_text_only':  int(len(true_y) - with_img),
            'per_class_metrics': per_class,
            'confusion_matrix':  cm,
            'class_names':       present_names,
        }

        eval_results_path.parent.mkdir(parents=True, exist_ok=True)
        with open(eval_results_path, 'w') as f:
            json.dump(eval_results, f, indent=2)

        print(f"\nEval results saved: {eval_results_path}")


# ===========================================================================
# CLI
# ===========================================================================

def _print_result(r: dict):
    label   = r['predicted_class']
    icon    = DISASTER_EMOJI.get(label, f'[{label.upper()}]')
    conf    = r['confidence']
    img_str = "(with image)" if r['image_used'] else "(text only)"

    print(f"\n  Prediction : {icon} {label}  ({conf*100:.1f}% confidence)  {img_str}")
    print(f"  Text       : {r['text'][:120]}")
    print("  Top-3:")
    for cls, prob in r['top_k_predictions']:
        bar = '#' * int(prob * 30)
        print(f"    {cls:22s}  {prob*100:5.1f}%  {bar}")


def main():
    parser = argparse.ArgumentParser(
        description='Fusion model inference for disaster classification'
    )
    parser.add_argument('--text',      type=str,  default=None,
                        help='Single text input to classify')
    parser.add_argument('--image',     type=str,  default=None,
                        help='Image path to pair with --text')
    parser.add_argument('--file',      type=str,  default=None,
                        help='TSV file with columns: text[TAB]image_path (image optional)')
    parser.add_argument('--eval',      action='store_true',
                        help='Run full evaluation on the test split')
    parser.add_argument('--text-only', action='store_true', dest='text_only',
                        help='Ignore image paths even if provided')
    parser.add_argument('--config',    type=str,  default='config/config.yaml',
                        help='Path to config.yaml')
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()

    print("=" * 70)
    print("DISASTER CLASSIFICATION — FUSION MODEL INFERENCE")
    print("=" * 70)

    predictor = FusionPredictor(config_path=args.config)

    if args.eval:
        predictor.evaluate_test_set(config_path=args.config, text_only=args.text_only)
        return

    if args.text:
        items = [{'text': args.text, 'image_path': args.image}]
        results = predictor.predict(items, batch_size=1, text_only=args.text_only)
        for r in results:
            _print_result(r)
        return

    if args.file:
        items = []
        with open(args.file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.rstrip('\n')
                if not line:
                    continue
                parts = line.split('\t')
                text  = parts[0].strip()
                image = parts[1].strip() if len(parts) > 1 else None
                if text:
                    items.append({'text': text, 'image_path': image})

        if not items:
            print("No items found in file.")
            return

        results = predictor.predict(items, batch_size=args.batch_size, text_only=args.text_only)
        for r in results:
            _print_result(r)
        return

    parser.print_help()


if __name__ == '__main__':
    main()
