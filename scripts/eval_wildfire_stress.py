"""
Wildfire visual stress test (Paper 2, Phase C-eval).

Evaluates the fusion model under text-absent conditions: images from the
Incidents1M 4-class wildfire subset are fed with an empty text string.
This measures whether the image branch can classify wildfires on its own
when no textual shortcut is available.

Gate: wildfire F1 >= 0.6856 + 0.03 = 0.7156 (vs. v1 hard-split baseline).

Image source: data/incidents1m/4class/images/wildfire/
   (built by scripts/ingest_incidents1m.py)

Usage:
    python scripts/eval_wildfire_stress.py
    python scripts/eval_wildfire_stress.py --config config/config_v2_ssl.yaml
    python scripts/eval_wildfire_stress.py --config models/ablation_v2_ssl/V3/config.yaml \\
        --output models/ablation_v2_ssl/V3/wildfire_stress.json
    python scripts/eval_wildfire_stress.py --max-samples 500
"""

import sys
import json
import argparse
from pathlib import Path

import yaml
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

sys.stdout.reconfigure(encoding='utf-8')

_SCRIPTS_DIR = Path(__file__).parent
sys.path.insert(0, str(_SCRIPTS_DIR))
from predict_fusion import FusionPredictor  # noqa: E402

WILDFIRE_CLASS  = 'wildfire'
WILDFIRE_GATE   = 0.7156   # v1 baseline 0.6856 + 0.03

VALID_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def collect_wildfire_images(images_root: Path, max_samples: int | None) -> list[str]:
    """Collect all image paths from the wildfire subdirectory (flat or sharded)."""
    wildfire_dir = images_root / WILDFIRE_CLASS
    if not wildfire_dir.exists():
        # Try alternate layout: images are directly under images_root/wildfire/
        wildfire_dir = images_root
        if not wildfire_dir.exists():
            return []

    paths = []
    for ext in VALID_EXTENSIONS:
        paths.extend(wildfire_dir.rglob(f'*{ext}'))
        paths.extend(wildfire_dir.rglob(f'*{ext.upper()}'))

    paths = sorted(set(str(p) for p in paths))

    if max_samples and len(paths) > max_samples:
        import random
        random.seed(42)
        random.shuffle(paths)
        paths = paths[:max_samples]

    return paths


def main():
    parser = argparse.ArgumentParser(
        description='Wildfire visual stress test — image-only, empty text',
    )
    parser.add_argument('--config',      default='config/config.yaml')
    parser.add_argument('--images-dir',  default=None,
                        help='Override path to Incidents1M 4-class images dir')
    parser.add_argument('--max-samples', type=int, default=None,
                        help='Cap number of images evaluated (for quick tests)')
    parser.add_argument('--batch-size',  type=int, default=32)
    parser.add_argument('--output',      default=None,
                        help='Override output JSON path')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    print('=' * 70)
    print('WILDFIRE VISUAL STRESS TEST — IMAGE-ONLY (text="")')
    print('Source: Incidents1M 4-class wildfire images')
    print('=' * 70)

    # Resolve images directory
    if args.images_dir:
        images_root = Path(args.images_dir)
    else:
        # Try config path first
        incidents_dir = cfg.get('PATHS', {}).get('INCIDENTS1M_4CLASS', 'data/incidents1m/4class')
        images_root = Path(incidents_dir) / 'images'

    print(f'Images root: {images_root}')

    image_paths = collect_wildfire_images(images_root, args.max_samples)

    if len(image_paths) == 0:
        print(f'[ERROR] No wildfire images found under {images_root / WILDFIRE_CLASS}')
        print('        Run scripts/ingest_incidents1m.py first.')
        sys.exit(1)

    print(f'Wildfire images found: {len(image_paths):,}')

    # Build items with empty text — this is the stress test core
    items = [
        {'text': '', 'image_path': img_path, 'label': WILDFIRE_CLASS}
        for img_path in image_paths
    ]

    predictor = FusionPredictor(config_path=args.config)

    if WILDFIRE_CLASS not in predictor.label2id:
        print(f'[ERROR] Class "wildfire" not in model: {predictor.disaster_classes}')
        sys.exit(1)

    print(f'Running inference (text_only=False, text="")  batch_size={args.batch_size}')
    preds = predictor.predict(items, batch_size=args.batch_size, text_only=False)

    # All ground-truth labels are wildfire
    true_y = [predictor.label2id[WILDFIRE_CLASS]] * len(items)
    pred_y = [predictor.label2id[r['predicted_class']] for r in preds]

    acc  = accuracy_score(true_y, pred_y)
    f1_m = f1_score(true_y, pred_y, average='macro',    zero_division=0)
    f1_w = f1_score(true_y, pred_y, average='weighted', zero_division=0)
    prec, rec, _, _ = precision_recall_fscore_support(
        true_y, pred_y, average='weighted', zero_division=0,
    )

    # Wildfire-specific F1 (class 0 vs rest in a binary sense = just recall here)
    wf_id   = predictor.label2id[WILDFIRE_CLASS]
    present = sorted(set(true_y) | set(pred_y))
    p_arr, r_arr, f_arr, support = precision_recall_fscore_support(
        true_y, pred_y, labels=present, zero_division=0,
    )
    wildfire_idx = present.index(wf_id) if wf_id in present else -1
    wildfire_f1  = float(f_arr[wildfire_idx]) if wildfire_idx >= 0 else 0.0

    present_names = [predictor.id2label[i] for i in present]
    cm = confusion_matrix(true_y, pred_y, labels=present).tolist()

    per_class = {
        predictor.id2label[present[i]]: {
            'precision': round(float(p_arr[i]), 4),
            'recall':    round(float(r_arr[i]), 4),
            'f1':        round(float(f_arr[i]), 4),
            'support':   int(support[i]),
        }
        for i in range(len(present))
    }

    # Prediction distribution
    pred_dist = {}
    for r in preds:
        c = r['predicted_class']
        pred_dist[c] = pred_dist.get(c, 0) + 1

    # Count how many images were actually used (should be ~all since paths are real)
    img_used = sum(1 for r in preds if r['image_used'])

    print(f'\nImages with valid pixel load  : {img_used:,} / {len(items):,}')
    print(f'\nAccuracy          : {acc*100:.2f}%')
    print(f'Wildfire F1       : {wildfire_f1:.4f}   (gate >= {WILDFIRE_GATE:.4f})')
    print(f'F1 macro          : {f1_m:.4f}')
    print(f'F1 weighted       : {f1_w:.4f}')
    print(f'Precision (w)     : {prec:.4f}')
    print(f'Recall (w)        : {rec:.4f}')

    print('\nPrediction distribution (true class = wildfire):')
    for cls, count in sorted(pred_dist.items(), key=lambda x: -x[1]):
        pct = 100 * count / len(items)
        marker = '[CORRECT]' if cls == WILDFIRE_CLASS else '[WRONG]  '
        print(f'  {marker} {cls:15s}: {count:4d} ({pct:5.1f}%)')

    print('\n' + classification_report(
        true_y, pred_y, labels=present, target_names=present_names, zero_division=0,
    ))

    gate_passed = wildfire_f1 >= WILDFIRE_GATE
    print(f'Gate (wildfire F1 >= {WILDFIRE_GATE:.4f}): {"PASS" if gate_passed else "FAIL"}')

    out_data = {
        'protocol':          'wildfire_visual_stress',
        'images_root':       str(images_root),
        'n_images':          len(items),
        'images_loaded':     int(img_used),
        'text_mode':         'empty_string',
        'accuracy':          round(float(acc), 4),
        'wildfire_f1':       round(float(wildfire_f1), 4),
        'f1_macro':          round(float(f1_m), 4),
        'f1_weighted':       round(float(f1_w), 4),
        'precision':         round(float(prec), 4),
        'recall':            round(float(rec), 4),
        'gate_threshold':    WILDFIRE_GATE,
        'gate_passed':       bool(gate_passed),
        'per_class':         per_class,
        'confusion_matrix':  cm,
        'class_names':       present_names,
        'pred_distribution': pred_dist,
    }

    if args.output:
        out_path = Path(args.output)
    else:
        models_dir = Path(cfg.get('PATHS', {}).get('MODELS_DIR', 'models'))
        out_path = models_dir / 'wildfire_stress_results.json'

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out_data, f, indent=2)
    print(f'\nResults saved: {out_path}')


if __name__ == '__main__':
    main()
