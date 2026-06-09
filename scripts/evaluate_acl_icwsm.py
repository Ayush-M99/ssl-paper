"""
Evaluate the existing fusion model on ACL_ICWSM 2018 test sets.

Runs in text-only mode (no images in ACL_ICWSM) to measure cross-event
generalization: does the model trained on CrisisMMD (2017 events) generalize
to Nepal Earthquake 2015 and Queensland Floods 2013?

Usage:
    python scripts/evaluate_acl_icwsm.py
    python scripts/evaluate_acl_icwsm.py --config config/config.yaml
"""

import sys
import json
import argparse
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score, classification_report

sys.stdout.reconfigure(encoding='utf-8')

_SCRIPTS_DIR = Path(__file__).parent
sys.path.insert(0, str(_SCRIPTS_DIR))
from predict_fusion import FusionPredictor  # noqa: E402

ACL_DIR = Path('ACL_ICWSM_2018_datasets/ACL_ICWSM_2018_datasets')

DATASETS = [
    {
        'name':          'Nepal Earthquake 2015',
        'file':          ACL_DIR / 'nepal' / '2015_Nepal_Earthquake_test.tsv',
        'disaster_type': 'earthquake',
    },
    {
        'name':          'Queensland Floods 2013',
        'file':          ACL_DIR / 'queensland' / '2013_Queensland_Floods_test.tsv',
        'disaster_type': 'flood',
    },
]


def load_tsv(path, disaster_type):
    """Load ACL_ICWSM TSV, keep only relevant tweets, assign disaster_type label."""
    samples = []
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for i, line in enumerate(f):
            if i == 0:
                continue  # skip header
            parts = line.strip().split('\t')
            if len(parts) < 3:
                continue
            _, text, label = parts[0], parts[1], parts[2]
            if label.lower() == 'relevant':
                samples.append({'text': text, 'image_path': None,
                                 'disaster_type': disaster_type})
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config/config.yaml')
    args = parser.parse_args()

    print('=' * 70)
    print('CROSS-EVENT GENERALIZATION — ACL_ICWSM 2018 TEST SETS')
    print('Model trained on CrisisMMD (2017 events), tested on 2013–2015 events')
    print('=' * 70)

    predictor = FusionPredictor(config_path=args.config)
    all_results = {}

    for ds in DATASETS:
        print(f"\n[{ds['name']}]")
        samples = load_tsv(ds['file'], ds['disaster_type'])
        print(f"  Relevant test tweets: {len(samples)}")

        if ds['disaster_type'] not in predictor.label2id:
            print(f"  SKIP — class '{ds['disaster_type']}' not in model")
            continue

        preds = predictor.predict(samples, batch_size=32, text_only=True)

        true_y = [predictor.label2id[ds['disaster_type']]] * len(samples)
        pred_y = [predictor.label2id[r['predicted_class']] for r in preds]

        acc = accuracy_score(true_y, pred_y)
        f1  = f1_score(true_y, pred_y, average='macro', zero_division=0)

        # Count predicted classes
        pred_classes = {}
        for r in preds:
            c = r['predicted_class']
            pred_classes[c] = pred_classes.get(c, 0) + 1

        print(f"  Accuracy : {acc*100:.2f}%")
        print(f"  F1 macro : {f1:.4f}")
        print(f"  Predicted class distribution:")
        for cls, count in sorted(pred_classes.items(), key=lambda x: -x[1]):
            pct = 100 * count / len(samples)
            correct = '✓' if cls == ds['disaster_type'] else '✗'
            print(f"    {correct} {cls:15s}: {count:4d} ({pct:5.1f}%)")

        all_results[ds['name']] = {
            'disaster_type': ds['disaster_type'],
            'n_samples': len(samples),
            'accuracy': round(acc, 4),
            'f1_macro': round(f1, 4),
            'predicted_distribution': pred_classes,
        }

    print('\n' + '=' * 70)
    print('SUMMARY')
    print('=' * 70)
    print(f"{'Dataset':<30}  {'Accuracy':>9}  {'F1 (M)':>7}  {'True Class Recall'}")
    print('-' * 70)
    for name, r in all_results.items():
        true_cls_count = r['predicted_distribution'].get(r['disaster_type'], 0)
        recall = 100 * true_cls_count / r['n_samples']
        print(f"{name:<30}  {r['accuracy']*100:>8.2f}%  {r['f1_macro']:>7.4f}  "
              f"{recall:.1f}% predicted correctly")

    print('\nNOTE: Low accuracy here means the model has poor cross-event')
    print('generalization — it relies on CrisisMMD-specific keywords.')
    print('This justifies retraining on the balanced merged dataset.')

    out_path = Path('models/acl_icwsm_evaluation_results.json')
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2)
    print(f'\nResults saved: {out_path}')


if __name__ == '__main__':
    main()
