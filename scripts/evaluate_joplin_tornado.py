"""
Cross-event evaluation on the held-out Joplin 2011 Tornado test set (Paper 2).

The ISCRAM 2013 Joplin data was integrated in Paper 1's v2 splits but a 20%
slice was reserved for this cross-event probe:
    data/processed_v2/cross_event_test/joplin_tornado_test.json

Runs in text-only mode (no images in the ISCRAM 2013 corpus) to test whether
the fusion model — trained on CrisisMMD 2017 events — generalises to Joplin 2011.

Usage:
    python scripts/evaluate_joplin_tornado.py
    python scripts/evaluate_joplin_tornado.py --config config/config_v2_ssl.yaml
    python scripts/evaluate_joplin_tornado.py --config models/ablation_v2_ssl/V3/config.yaml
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

DEFAULT_TEST_FILE = Path('data/processed_v2/cross_event_test/joplin_tornado_test.json')
DISASTER_TYPE = 'tornado'


def load_joplin_samples(path: Path) -> list[dict]:
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    samples = []
    for item in data:
        text = (item.get('text') or '').strip()
        if text:
            samples.append({
                'text':         text,
                'image_path':   None,
                'disaster_type': item.get('disaster_type', DISASTER_TYPE),
            })
    return samples


def main():
    parser = argparse.ArgumentParser(
        description='Cross-event evaluation on Joplin 2011 tornado test set',
    )
    parser.add_argument('--config',    default='config/config.yaml')
    parser.add_argument('--test-file', default=str(DEFAULT_TEST_FILE))
    parser.add_argument('--output',    default=None,
                        help='Override output JSON path')
    args = parser.parse_args()

    test_path = Path(args.test_file)
    if not test_path.exists():
        print(f'[ERROR] Joplin test file not found: {test_path}')
        print('        Run scripts/integrate_text_corpora.py first.')
        sys.exit(1)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    print('=' * 70)
    print('CROSS-EVENT GENERALIZATION — JOPLIN 2011 TORNADO')
    print('Model trained on CrisisMMD 2017 + ACL_ICWSM; tested on Joplin 2011')
    print('=' * 70)

    predictor = FusionPredictor(config_path=args.config)

    if DISASTER_TYPE not in predictor.label2id:
        print(f'[ERROR] Class "{DISASTER_TYPE}" not in model label set: {predictor.disaster_classes}')
        sys.exit(1)

    samples = load_joplin_samples(test_path)
    print(f'Joplin test tweets : {len(samples):,}')

    if len(samples) == 0:
        print('[ERROR] No samples found.')
        sys.exit(1)

    preds = predictor.predict(samples, batch_size=32, text_only=True)

    true_y = [predictor.label2id[DISASTER_TYPE]] * len(samples)
    pred_y = [predictor.label2id[r['predicted_class']] for r in preds]

    acc    = accuracy_score(true_y, pred_y)
    f1_m   = f1_score(true_y, pred_y, average='macro', zero_division=0)
    f1_w   = f1_score(true_y, pred_y, average='weighted', zero_division=0)
    prec, rec, _, _ = precision_recall_fscore_support(
        true_y, pred_y, average='weighted', zero_division=0,
    )

    present       = sorted(set(true_y) | set(pred_y))
    present_names = [predictor.id2label[i] for i in present]

    # Per-class breakdown
    p_arr, r_arr, f_arr, _ = precision_recall_fscore_support(
        true_y, pred_y, labels=present, zero_division=0,
    )
    per_class = {
        predictor.id2label[present[i]]: {
            'precision': round(float(p_arr[i]), 4),
            'recall':    round(float(r_arr[i]), 4),
            'f1':        round(float(f_arr[i]), 4),
        }
        for i in range(len(present))
    }

    cm = confusion_matrix(true_y, pred_y, labels=present).tolist()

    # Prediction distribution
    pred_dist = {}
    for r in preds:
        c = r['predicted_class']
        pred_dist[c] = pred_dist.get(c, 0) + 1

    print(f'\nAccuracy         : {acc*100:.2f}%')
    print(f'F1 macro         : {f1_m:.4f}')
    print(f'F1 weighted      : {f1_w:.4f}')
    print(f'Precision (w)    : {prec:.4f}')
    print(f'Recall (w)       : {rec:.4f}')
    print('\nPrediction distribution:')
    for cls, count in sorted(pred_dist.items(), key=lambda x: -x[1]):
        pct = 100 * count / len(samples)
        marker = '[CORRECT]' if cls == DISASTER_TYPE else '[WRONG]  '
        print(f'  {marker} {cls:15s}: {count:4d} ({pct:5.1f}%)')

    print('\n' + classification_report(
        true_y, pred_y, labels=present, target_names=present_names, zero_division=0,
    ))

    gate_passed = acc >= 0.90
    print(f'Gate (>=90% accuracy): {"PASS" if gate_passed else "FAIL"}  ({acc*100:.2f}%)')

    out_data = {
        'dataset':           'Joplin 2011 Tornado (ISCRAM 2013)',
        'disaster_type':     DISASTER_TYPE,
        'n_samples':         len(samples),
        'accuracy':          round(float(acc), 4),
        'f1_macro':          round(float(f1_m), 4),
        'f1_weighted':       round(float(f1_w), 4),
        'precision':         round(float(prec), 4),
        'recall':            round(float(rec), 4),
        'per_class':         per_class,
        'confusion_matrix':  cm,
        'class_names':       present_names,
        'pred_distribution': pred_dist,
        'gate_90pct':        bool(gate_passed),
    }

    if args.output:
        out_path = Path(args.output)
    else:
        models_dir = Path(cfg.get('PATHS', {}).get('MODELS_DIR', 'models'))
        out_path = models_dir / 'joplin_tornado_eval_results.json'

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out_data, f, indent=2)
    print(f'\nResults saved: {out_path}')


if __name__ == '__main__':
    main()
