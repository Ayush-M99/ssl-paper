"""
Integrate ACL_ICWSM 2018 datasets with CrisisMMD to reduce hurricane bias.

This script:
1. Loads ACL_ICWSM Nepal Earthquake and Queensland Floods data
2. Maps binary labels (relevant) to 4-class CrisisMMD labels
3. Merges with existing CrisisMMD data
4. Creates stratified train/val/test splits
5. Generates a balanced dataset for retraining

Usage:
    python scripts/integrate_acl_icwsm.py
    python scripts/integrate_acl_icwsm.py --output-dir data/processed_balanced
    python scripts/integrate_acl_icwsm.py --test-split crisismmd  # Keep original test
"""

import sys
import json
import argparse
import random
from pathlib import Path
from collections import Counter

import numpy as np
from sklearn.model_selection import train_test_split


def load_acl_icwsm_data():
    """Load ACL_ICWSM datasets and map to CrisisMMD labels."""
    acl_dir = Path('ACL_ICWSM_2018_datasets/ACL_ICWSM_2018_datasets')

    samples = []

    # Load Nepal Earthquake → map to "earthquake" class
    nepal_file = acl_dir / 'nepal' / '2015_Nepal_Earthquake_train.tsv'
    if nepal_file.exists():
        print(f"Loading {nepal_file} ...")
        with open(nepal_file, 'r', encoding='utf-8', errors='ignore') as f:
            for i, line in enumerate(f):
                if i == 0:
                    continue  # Skip header
                parts = line.strip().split('\t')
                if len(parts) >= 3:
                    tweet_id, text, label = parts[0], parts[1], parts[2]
                    if label.lower() == 'relevant':  # Only include relevant tweets
                        samples.append({
                            'text': text,
                            'disaster_type': 'earthquake',
                            'image_path': None,
                            'tweet_id': tweet_id,
                            'source': 'ACL_ICWSM_Nepal_Earthquake',
                        })

    # Load Queensland Flood → map to "flood" class
    qld_file = acl_dir / 'queensland' / '2013_Queensland_Floods_train.tsv'
    if qld_file.exists():
        print(f"Loading {qld_file} ...")
        with open(qld_file, 'r', encoding='utf-8', errors='ignore') as f:
            for i, line in enumerate(f):
                if i == 0:
                    continue  # Skip header
                parts = line.strip().split('\t')
                if len(parts) >= 3:
                    tweet_id, text, label = parts[0], parts[1], parts[2]
                    if label.lower() == 'relevant':  # Only include relevant tweets
                        samples.append({
                            'text': text,
                            'disaster_type': 'flood',
                            'image_path': None,
                            'tweet_id': tweet_id,
                            'source': 'ACL_ICWSM_Queensland_Floods',
                        })

    return samples


def load_crisismmd_data(processed_dir):
    """Load existing CrisisMMD data."""
    samples = []

    # Try to find the splits directory
    for candidate in ('splits_preprocessed', 'splits'):
        splits_dir = processed_dir / candidate
        if splits_dir.exists():
            for split_file in ['train.json', 'val.json', 'test.json']:
                fp = splits_dir / split_file
                if fp.exists():
                    print(f"Loading {fp} ...")
                    with open(fp, 'r', encoding='utf-8') as f:
                        split_data = json.load(f)
                    for item in split_data:
                        item['source'] = 'CrisisMMD'
                        samples.append(item)
            break

    return samples


def main():
    parser = argparse.ArgumentParser(
        description='Integrate ACL_ICWSM 2018 data with CrisisMMD for balanced training'
    )
    parser.add_argument('--output-dir', type=str, default='data/processed_balanced',
                        help='Output directory for balanced splits')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--val-ratio', type=float, default=0.1,
                        help='Validation split ratio')
    parser.add_argument('--test-split', type=str, default='merged',
                        choices=['merged', 'crisismmd'],
                        help='Whether to merge test sets or keep CrisisMMD test separate')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    print("=" * 70)
    print("INTEGRATION: ACL_ICWSM + CrisisMMD")
    print("=" * 70)

    # Load both datasets
    print("\n[STEP 1] Loading datasets ...")
    acl_samples = load_acl_icwsm_data()
    processed_dir = Path('data/processed')
    crisismmd_samples = load_crisismmd_data(processed_dir)

    print(f"  ACL_ICWSM samples: {len(acl_samples)}")
    print(f"  CrisisMMD samples: {len(crisismmd_samples)}")

    # Count class distribution BEFORE
    print("\n[STEP 2] Class distribution BEFORE integration ...")
    before_counts = Counter(s['disaster_type'] for s in crisismmd_samples)
    total = len(crisismmd_samples)
    for cls in sorted(before_counts.keys()):
        count = before_counts[cls]
        pct = 100 * count / total
        print(f"  {cls:15s}: {count:5d} ({pct:6.2f}%)")
    print(f"  {'TOTAL':15s}: {total:5d}")

    # Combine datasets
    print("\n[STEP 3] Merging datasets ...")
    all_samples = crisismmd_samples + acl_samples
    print(f"  Combined total: {len(all_samples)} samples")

    # Count class distribution AFTER
    print("\n[STEP 4] Class distribution AFTER integration ...")
    after_counts = Counter(s['disaster_type'] for s in all_samples)
    total = len(all_samples)
    for cls in sorted(after_counts.keys()):
        count = after_counts[cls]
        pct = 100 * count / total
        print(f"  {cls:15s}: {count:5d} ({pct:6.2f}%)")
    print(f"  {'TOTAL':15s}: {total:5d}")

    # Create splits
    print("\n[STEP 5] Creating stratified train/val/test splits ...")

    if args.test_split == 'crisismmd':
        # Keep CrisisMMD test separate; use ACL + CrisisMMD train for training
        crisismmd_train = [s for s in crisismmd_samples if s.get('source') == 'CrisisMMD']
        crisismmd_test = [s for s in crisismmd_samples if s.get('source') != 'CrisisMMD']

        # For now, assume we can't easily separate CrisisMMD train/test
        # So we'll use all non-test data for training
        train_samples = [s for s in all_samples if s.get('source') in ('ACL_ICWSM_Nepal_Earthquake', 'ACL_ICWSM_Queensland_Floods')] + \
                       [s for s in crisismmd_samples]

        # Use original CrisisMMD test if we can find it
        test_samples = crisismmd_samples[-int(len(crisismmd_samples)*0.2):]  # Approximate 20% as test
        train_samples = [s for s in all_samples if s not in test_samples]
    else:
        # Merge and create new stratified splits
        train_samples, test_samples = train_test_split(
            all_samples,
            test_size=0.2,
            stratify=[s['disaster_type'] for s in all_samples],
            random_state=args.seed
        )

    # Further split train into train/val
    val_ratio = args.val_ratio / (1 - 0.2)  # Adjust for test split
    train_samples, val_samples = train_test_split(
        train_samples,
        test_size=val_ratio,
        stratify=[s['disaster_type'] for s in train_samples],
        random_state=args.seed
    )

    print(f"  Train: {len(train_samples):5d} samples")
    print(f"  Val:   {len(val_samples):5d} samples")
    print(f"  Test:  {len(test_samples):5d} samples")

    # Save splits
    print("\n[STEP 6] Saving balanced splits ...")
    output_dir = Path(args.output_dir) / 'splits_balanced'
    output_dir.mkdir(parents=True, exist_ok=True)

    for split_name, split_data in [('train', train_samples), ('val', val_samples), ('test', test_samples)]:
        output_file = output_dir / f'{split_name}.json'
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(split_data, f, indent=2, ensure_ascii=False)

        # Print class distribution for this split
        counts = Counter(s['disaster_type'] for s in split_data)
        total_split = len(split_data)
        print(f"\n  {split_name.upper()} split:")
        for cls in sorted(counts.keys()):
            count = counts[cls]
            pct = 100 * count / total_split
            print(f"    {cls:15s}: {count:5d} ({pct:6.2f}%)")

    print(f"\nBalanced splits saved to: {output_dir}")

    print("\n" + "=" * 70)
    print("INTEGRATION COMPLETE")
    print("=" * 70)
    print(f"Next steps:")
    print(f"  1. Retrain text classifier on balanced data:")
    print(f"     python scripts/train_text_classifier.py --data-dir {args.output_dir}")
    print(f"  2. Retrain fusion model on balanced data:")
    print(f"     python scripts/train_fusion_model.py --data-dir {args.output_dir}")
    print(f"  3. Run hard-split evaluation:")
    print(f"     python scripts/evaluate_hard_split.py --config config/config.yaml")


if __name__ == '__main__':
    main()
