"""
Predict Disaster Type from Text
Loads trained DistilBERT model and classifies new tweets

Usage:
    # Interactive mode
    python scripts/predict.py

    # Single text
    python scripts/predict.py --text "Roads flooded in Houston, can't get through"

    # Batch from file (one tweet per line)
    python scripts/predict.py --file tweets.txt
"""

import sys
import json
import yaml
import torch
import argparse
from pathlib import Path
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

# -----------------------------------------------------------------------
# Predictor
# -----------------------------------------------------------------------

class DisasterPredictor:
    """Loads trained model and runs predictions"""

    def __init__(self, config_path: str = 'config/config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.models_dir = Path(self.config['PATHS']['MODELS_DIR'])
        self.model_path = self.models_dir / 'trained' / 'disaster_classifier'

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. "
                "Please run train_text_classifier.py first."
            )

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._load_model()

    def _load_model(self):
        """Load model, tokenizer, and label mapping"""
        print(f"Loading model from: {self.model_path}")

        self.tokenizer = DistilBertTokenizer.from_pretrained(str(self.model_path))
        self.model     = DistilBertForSequenceClassification.from_pretrained(
            str(self.model_path)
        )
        self.model.to(self.device)
        self.model.eval()

        label_map_path = self.model_path / 'label_mapping.json'
        with open(label_map_path, 'r') as f:
            label_mapping = json.load(f)

        self.id2label = {int(k): v for k, v in label_mapping['id2label'].items()}
        self.label2id = label_mapping['label2id']

        print(f"Model loaded. Classes: {list(self.id2label.values())}")
        print(f"Device: {self.device}\n")

    def predict(self, texts: list[str], batch_size: int = 32) -> list[dict]:
        """
        Predict disaster type for a list of texts.

        Returns a list of dicts with keys:
            text, predicted_class, confidence, all_probabilities
        """
        all_results = []

        for start in range(0, len(texts), batch_size):
            batch = texts[start: start + batch_size]

            inputs = self.tokenizer(
                batch,
                return_tensors='pt',
                max_length=128,
                padding=True,
                truncation=True,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)
                probs   = torch.softmax(outputs.logits, dim=1).cpu().numpy()

            for i, text in enumerate(batch):
                # Top-K predictions
                top_k = 3
                top_indices = np.argsort(probs[i])[::-1][:top_k]

                top_predictions = [
                    (self.id2label[idx], float(probs[i][idx]))
                    for idx in top_indices
                ]

                # Top-1 prediction
                pred_id = top_indices[0]
                pred_label = self.id2label[pred_id]
                confidence = float(probs[i][pred_id])

                # All probabilities
                all_probs = {
                    self.id2label[j]: float(probs[i][j])
                    for j in range(len(self.id2label))
                }

                all_results.append({
                    'text': text,
                    'predicted_class': pred_label,
                    'confidence': confidence,
                    'top_k_predictions': top_predictions,   # 👈 ADD THIS
                    'all_probabilities': all_probs,
                })

        return all_results

    def predict_one(self, text: str) -> dict:
        return self.predict([text])[0]


# -----------------------------------------------------------------------
# Display helpers
# -----------------------------------------------------------------------

DISASTER_EMOJI = {
    'earthquake':       '[EQ]  ',
    'flood':            '[FL]  ',
    'wildfire':         '[WF]  ',
    'hurricane':        '[HU]  ',
    'tornado':          '[TO]  ',
    'tsunami':          '[TS]  ',
    'landslide':        '[LS]  ',
    'volcanic_eruption':'[VO]  ',
    'drought':          '[DR]  ',
    'avalanche':        '[AV]  ',
    'not_disaster':     '[ND]  ',
}

def confidence_bar(confidence: float, width: int = 20) -> str:
    filled = int(confidence * width)
    return '[' + '#' * filled + '-' * (width - filled) + ']'

def print_result(result: dict, verbose: bool = True):
    label = result['predicted_class']
    conf  = result['confidence']
    icon  = DISASTER_EMOJI.get(label, '      ')

    print(f"\n  Text       : {result['text'][:100]}{'...' if len(result['text']) > 100 else ''}")
    print(f"  Prediction : {icon}{label.upper()}")
    print(f"  Confidence : {confidence_bar(conf)} {conf:.1%}")

    # ✅ Top-K predictions (NEW)
    print("  Top Predictions:")
    for cls, prob in result.get('top_k_predictions', []):
        bar = confidence_bar(prob, width=15)
        print(f"               {cls:20s} {bar} {prob:.1%}")

    # Optional: show all probs only if needed
    if verbose:
        print("  All probs  :")
        sorted_probs = sorted(
            result['all_probabilities'].items(),
            key=lambda x: x[1],
            reverse=True
        )
        for cls, prob in sorted_probs:
            if prob > 0.001:
                bar = confidence_bar(prob, width=15)
                print(f"               {cls:20s} {bar} {prob:.1%}")

    print()

# -----------------------------------------------------------------------
# Modes
# -----------------------------------------------------------------------

def run_interactive(predictor: DisasterPredictor):
    """Interactive loop — type tweets, get predictions"""
    print("=" * 60)
    print("INTERACTIVE DISASTER CLASSIFIER")
    print("=" * 60)
    print("Type a tweet and press Enter to classify.")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            text = input("Tweet > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not text:
            continue
        if text.lower() in ('quit', 'exit', 'q'):
            print("Exiting.")
            break

        result = predictor.predict_one(text)
        print_result(result, verbose=True)


def run_single(predictor: DisasterPredictor, text: str):
    """Classify a single text passed via --text"""
    print("=" * 60)
    print("DISASTER CLASSIFICATION RESULT")
    print("=" * 60)
    result = predictor.predict_one(text)
    print_result(result, verbose=True)


def run_batch(predictor: DisasterPredictor, filepath: str):
    """Classify all tweets in a file (one per line)"""
    path = Path(filepath)
    if not path.exists():
        print(f"[ERROR] File not found: {filepath}")
        return

    with open(path, 'r', encoding='utf-8') as f:
        texts = [line.strip() for line in f if line.strip()]

    if not texts:
        print("[ERROR] No lines found in file.")
        return

    print(f"=" * 60)
    print(f"BATCH CLASSIFICATION ({len(texts)} tweets)")
    print("=" * 60)

    results = predictor.predict(texts)

    for i, result in enumerate(results, 1):
        print(f"\n--- Tweet {i} ---")
        print_result(result, verbose=False)

    # Summary
    from collections import Counter
    counts = Counter(r['predicted_class'] for r in results)
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for cls, count in sorted(counts.items(), key=lambda x: -x[1]):
        icon = DISASTER_EMOJI.get(cls, '      ')
        print(f"  {icon}{cls:20s}: {count} tweets ({count/len(results):.1%})")

    # Save results
    output_path = path.with_suffix('.predictions.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {output_path}")


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Disaster type classifier')
    group  = parser.add_mutually_exclusive_group()
    group.add_argument('--text', type=str, help='Single tweet to classify')
    group.add_argument('--file', type=str, help='File with one tweet per line')
    args = parser.parse_args()

    try:
        predictor = DisasterPredictor()
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        return

    if args.text:
        run_single(predictor, args.text)
    elif args.file:
        run_batch(predictor, args.file)
    else:
        run_interactive(predictor)


if __name__ == '__main__':
    main()