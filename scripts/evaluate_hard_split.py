"""
Hard-Split Evaluation — Event-Label Bias Quantification

CrisisMMD labels are tied to originating events (e.g., Hurricane Harvey tweets
-> hurricane class). The trained fusion model achieves 99.26% test accuracy
with the image branch contributing negligibly, because the text encoder has
learned event-specific shortcut tokens ("houston" -> hurricane).

This script quantifies that shortcut-learning effect by evaluating four
configurations on the same test samples:

    1. text-only   | original text
    2. fusion      | original text
    3. text-only   | keyword-stripped text
    4. fusion      | keyword-stripped text

The gap between (4) and (3) reveals the image branch's true standalone
contribution when text-side memorization shortcuts are removed.

Usage:
    python scripts/evaluate_hard_split.py
    python scripts/evaluate_hard_split.py --max-samples 500
    python scripts/evaluate_hard_split.py --config config/config.yaml
"""

import sys
import re
import json
import yaml
import argparse
import random
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

sys.stdout.reconfigure(encoding='utf-8')

# Reuse the existing predictor so we don't duplicate model loading logic
_SCRIPTS_DIR = Path(__file__).parent
sys.path.insert(0, str(_SCRIPTS_DIR))
from predict_fusion import FusionPredictor   # noqa: E402


# ===========================================================================
# Keyword lists
# ===========================================================================

# Disaster-type tokens (directly class-revealing words)
DISASTER_TOKENS = [
    "earthquake", "earthquakes", "quake", "quakes", "tremor", "tremors",
    "seismic", "aftershock", "aftershocks",
    "flood", "flooding", "flooded", "floods", "inundation", "floodwater",
    "floodwaters",
    "wildfire", "wildfires", "bushfire", "bushfires",
    "forest fire", "forest fires", "brush fire", "brush fires",
    "hurricane", "hurricanes", "cyclone", "cyclones",
    "typhoon", "typhoons", "tropical storm", "tropical storms",
    "tornado", "tornadoes", "twister", "twisters", "funnel cloud", "funnel clouds",
    "supercell", "supercells",
]

# Event / location tokens (deterministic event predictors in CrisisMMD)
EVENT_TOKENS = [
    # Hurricane Harvey / Irma / Maria
    "harvey", "irma", "maria",
    "houston", "florida", "puerto rico", "texas",
    "miami", "tampa", "keys",
    # Mexico / Iraq-Iran earthquakes
    "mexico", "mexico city", "oaxaca", "puebla",
    "iraq", "iran", "kermanshah",
    # California wildfires
    "california", "napa", "sonoma", "santa rosa", "ventura",
    # Sri Lanka floods
    "srilanka", "sri lanka", "colombo", "ceylon",
    # ISCRAM 2013 Joplin tornado (NEW in v2)
    "joplin", "missouri", "mo tornado", "joplin mo",
]

# Sort longer phrases first so "sri lanka" is removed before "lanka"
ALL_TOKENS = sorted(
    set(DISASTER_TOKENS) | set(EVENT_TOKENS),
    key=lambda s: -len(s),
)

_STRIP_PATTERN = re.compile(
    r'\b(?:' + '|'.join(re.escape(t) for t in ALL_TOKENS) + r')\b',
    flags=re.IGNORECASE,
)
_WS_PATTERN = re.compile(r'\s+')


def strip_keywords(text: str) -> str:
    """Remove disaster-type and event/location tokens from the text."""
    if not text:
        return text
    stripped = _STRIP_PATTERN.sub(' ', text)
    stripped = _WS_PATTERN.sub(' ', stripped).strip()
    return stripped


# ===========================================================================
# Metric computation
# ===========================================================================

def compute_metrics(true_y, pred_y, id2label, label2id):
    """Return a dict of scalar + per-class metrics + confusion matrix."""
    present       = sorted(set(true_y) | set(pred_y))
    present_names = [id2label[i] for i in present]

    accuracy = float(accuracy_score(true_y, pred_y))
    prec, rec, f1_w, _ = precision_recall_fscore_support(
        true_y, pred_y, average='weighted', zero_division=0,
    )
    f1_m = f1_score(true_y, pred_y, average='macro', zero_division=0)

    p_arr, r_arr, f_arr, _ = precision_recall_fscore_support(
        true_y, pred_y, labels=present, zero_division=0,
    )
    per_class = {
        id2label[present[i]]: {
            'precision': round(float(p_arr[i]), 4),
            'recall':    round(float(r_arr[i]), 4),
            'f1':        round(float(f_arr[i]), 4),
        }
        for i in range(len(present))
    }

    cm = confusion_matrix(true_y, pred_y, labels=present).tolist()

    return {
        'accuracy':         round(accuracy, 4),
        'f1_weighted':      round(float(f1_w), 4),
        'f1_macro':         round(float(f1_m), 4),
        'precision':        round(float(prec), 4),
        'recall':           round(float(rec), 4),
        'per_class':        per_class,
        'confusion_matrix': cm,
        'class_names':      present_names,
    }


# ===========================================================================
# Main evaluation
# ===========================================================================

def run_config(predictor, items, text_only, use_stripped, label_key='label'):
    """
    Run one of the four evaluation configs.
    Returns (predictions_list, metrics_dict).
    """
    # Build items with the right text column
    text_field = 'stripped_text' if use_stripped else 'text'
    eval_items = [
        {'text': it[text_field], 'image_path': it.get('image_path')}
        for it in items
    ]
    preds = predictor.predict(eval_items, batch_size=16, text_only=text_only)

    true_y = [predictor.label2id[it[label_key]] for it in items]
    pred_y = [predictor.label2id[r['predicted_class']] for r in preds]

    metrics = compute_metrics(true_y, pred_y, predictor.id2label, predictor.label2id)
    return preds, metrics


def main():
    parser = argparse.ArgumentParser(
        description='Hard-split evaluation quantifying event-label bias',
    )
    parser.add_argument('--config',      type=str, default='config/config.yaml')
    parser.add_argument('--max-samples', type=int, default=None,
                        help='Limit number of test samples (for smoke testing)')
    parser.add_argument('--output',      type=str, default=None,
                        help='Override output JSON path')
    parser.add_argument('--seed',        type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    # -------------------------------------------------------------------
    # Load predictor + config
    # -------------------------------------------------------------------
    print("=" * 70)
    print("HARD-SPLIT EVALUATION - EVENT-LABEL BIAS QUANTIFICATION")
    print("=" * 70)

    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    predictor = FusionPredictor(config_path=args.config)

    processed_dir = Path(cfg['PATHS']['PROCESSED_DATA'])
    output_path = Path(args.output) if args.output else \
        Path(cfg['PATHS']['MODELS_DIR']) / 'hard_split_evaluation_results.json'

    # -------------------------------------------------------------------
    # Load test split
    # -------------------------------------------------------------------
    test_path = None
    for candidate in ('splits_preprocessed', 'splits'):
        fp = processed_dir / candidate / 'test.json'
        if fp.exists():
            test_path = fp
            break
    if test_path is None:
        print("[ERROR] Test split not found.")
        sys.exit(1)

    with open(test_path, 'r', encoding='utf-8') as f:
        test_samples = json.load(f)

    # Filter to samples with non-empty text and known labels
    items = []
    for s in test_samples:
        text = s.get('text', '') or ''
        if not text.strip():
            continue
        label = s.get('disaster_type')
        if label not in predictor.label2id:
            continue
        items.append({
            'text':          text,
            'stripped_text': strip_keywords(text),
            'image_path':    s.get('image_path'),
            'label':         label,
        })

    if args.max_samples is not None:
        items = items[:args.max_samples]

    num_with_image = sum(1 for it in items if it.get('image_path'))
    print(f"Test samples (filtered) : {len(items)}")
    print(f"  with image            : {num_with_image}")
    print(f"  text-only             : {len(items) - num_with_image}")
    print(f"Classes                 : {predictor.disaster_classes}")
    print(f"Keywords stripped       : {len(ALL_TOKENS)} "
          f"({len(DISASTER_TOKENS)} disaster + {len(EVENT_TOKENS)} event)")
    print()

    # -------------------------------------------------------------------
    # Run the 4 configurations
    # -------------------------------------------------------------------
    configs = [
        ('text_only_original', True,  False, 'Text-only  | original'),
        ('fusion_original',    False, False, 'Fusion     | original'),
        ('text_only_stripped', True,  True,  'Text-only  | stripped'),
        ('fusion_stripped',    False, True,  'Fusion     | stripped'),
    ]

    all_preds = {}
    results   = {}
    for key, text_only, use_stripped, label in configs:
        print(f"Running: {label} ...")
        preds, metrics = run_config(predictor, items, text_only, use_stripped)
        all_preds[key] = preds
        results[key]   = metrics
        print(f"  -> acc={metrics['accuracy']:.4f}  "
              f"f1_w={metrics['f1_weighted']:.4f}  "
              f"f1_m={metrics['f1_macro']:.4f}")

    # -------------------------------------------------------------------
    # Deltas
    # -------------------------------------------------------------------
    d_drop = results['text_only_original']['accuracy'] - results['text_only_stripped']['accuracy']
    d_img_orig = results['fusion_original']['accuracy'] - results['text_only_original']['accuracy']
    d_img_strip = results['fusion_stripped']['accuracy'] - results['text_only_stripped']['accuracy']

    deltas = {
        'accuracy_drop_from_stripping_text':  round(d_drop, 4),
        'image_branch_contribution_original': round(d_img_orig, 4),
        'image_branch_contribution_stripped': round(d_img_strip, 4),
    }

    # -------------------------------------------------------------------
    # Qualitative examples (find samples that FLIP after stripping)
    # -------------------------------------------------------------------
    qualitative = []
    for i, it in enumerate(items):
        to_o = all_preds['text_only_original'][i]['predicted_class']
        fu_o = all_preds['fusion_original'][i]['predicted_class']
        to_s = all_preds['text_only_stripped'][i]['predicted_class']
        fu_s = all_preds['fusion_stripped'][i]['predicted_class']

        # Interesting if stripping flips the prediction
        if to_o != to_s or fu_o != fu_s:
            qualitative.append({
                'original_text':              it['text'][:200],
                'stripped_text':              it['stripped_text'][:200],
                'true_label':                 it['label'],
                'text_only_original_pred':    to_o,
                'fusion_original_pred':       fu_o,
                'text_only_stripped_pred':    to_s,
                'fusion_stripped_pred':       fu_s,
                'image_used':                 bool(all_preds['fusion_stripped'][i]['image_used']),
            })
        if len(qualitative) >= 15:
            break

    # -------------------------------------------------------------------
    # Print summary table
    # -------------------------------------------------------------------
    print()
    print("=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(f"{'Configuration':<30}  {'Accuracy':>9}  {'F1_w':>7}  {'F1_m':>7}")
    print("-" * 60)
    for key, _, _, label in configs:
        m = results[key]
        print(f"{label:<30}  {m['accuracy']*100:>8.2f}%  "
              f"{m['f1_weighted']:>7.4f}  {m['f1_macro']:>7.4f}")
    print()
    print("Deltas:")
    print(f"  Accuracy drop from text-stripping       : {d_drop*100:+.2f}%")
    print(f"  Image branch contrib (original text)    : {d_img_orig*100:+.2f}%")
    print(f"  Image branch contrib (stripped text)    : {d_img_strip*100:+.2f}%")
    print()

    if qualitative:
        print("=" * 70)
        print("QUALITATIVE FLIPS (up to 10)")
        print("=" * 70)
        for q in qualitative[:10]:
            print(f"\n  True label : {q['true_label']}")
            print(f"  Original   : {q['original_text']!r}")
            print(f"  Stripped   : {q['stripped_text']!r}")
            print(f"  Text-only  :  {q['text_only_original_pred']}  ->  {q['text_only_stripped_pred']}")
            print(f"  Fusion     :  {q['fusion_original_pred']}  ->  {q['fusion_stripped_pred']}"
                  f"  (image_used={q['image_used']})")

    # -------------------------------------------------------------------
    # Save JSON
    # -------------------------------------------------------------------
    out = {
        'config': {
            'disaster_tokens_stripped': DISASTER_TOKENS,
            'event_tokens_stripped':    EVENT_TOKENS,
            'max_samples':              args.max_samples,
            'seed':                     args.seed,
        },
        'num_test_samples':    len(items),
        'num_with_image':      int(num_with_image),
        'num_text_only':       int(len(items) - num_with_image),
        'disaster_classes':    predictor.disaster_classes,
        'results':             results,
        'deltas':              deltas,
        'qualitative_examples': qualitative,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)

    print(f"\nResults saved: {output_path}")


if __name__ == '__main__':
    main()
