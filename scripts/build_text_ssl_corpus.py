"""
Build the unlabeled text corpus for TAPT (Task-Adaptive Pretraining).

Concatenates tweet text from all available crisis sources:
  - CrisisMMD v2 splits (train + val + test — text only, labels ignored)
  - ACL_ICWSM 2018 train + test TSVs (all relevant tweets)
  - ISCRAM 2013 Joplin ALL tweets (informative + non-informative, all files)

The resulting file is used for continued MLM pretraining of DistilBERT
via scripts/pretrain_tapt.py.

Usage:
    python scripts/build_text_ssl_corpus.py
    python scripts/build_text_ssl_corpus.py --output data/text_ssl/crisis_corpus.txt
"""

import csv
import json
import argparse
from pathlib import Path


def collect_from_json_splits(splits_dir: Path, seen: set[str], out: list[str]) -> int:
    """Extract text from JSON split files (CrisisMMD / processed_v2)."""
    added = 0
    for fname in ('train.json', 'val.json', 'test.json'):
        fp = splits_dir / fname
        if not fp.exists():
            continue
        with open(fp, encoding='utf-8') as f:
            for item in json.load(f):
                text = item.get('text', '').strip()
                if text and text not in seen:
                    seen.add(text)
                    out.append(text)
                    added += 1
    return added


def collect_from_tsv(filepath: Path, text_col: int, seen: set[str], out: list[str]) -> int:
    """Extract text from TSV (ACL_ICWSM format: id, text, label)."""
    added = 0
    if not filepath.exists():
        return 0
    with open(filepath, encoding='utf-8', errors='ignore') as f:
        for i, line in enumerate(f):
            if i == 0:
                continue
            parts = line.strip().split('\t')
            if len(parts) > text_col:
                text = parts[text_col].strip()
                if text and text not in seen:
                    seen.add(text)
                    out.append(text)
                    added += 1
    return added


def collect_from_iscram_csv(filepath: Path, text_cols: list[str],
                             seen: set[str], out: list[str]) -> int:
    """Extract text from ISCRAM CrowdFlower CSV (any category, all tweets)."""
    added = 0
    if not filepath.exists():
        return 0
    with open(filepath, encoding='utf-8', errors='ignore') as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = ''
            for col in text_cols:
                text = row.get(col, '').strip()
                if text:
                    break
            if text and len(text) >= 10 and text not in seen:
                seen.add(text)
                out.append(text)
                added += 1
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description='Build TAPT crisis text corpus')
    parser.add_argument('--output', default='data/text_ssl/crisis_corpus.txt',
                        help='Output .txt file path')
    parser.add_argument('--v1-splits', default='data/processed_balanced/splits_preprocessed',
                        help='Path to v1 CrisisMMD preprocessed splits (JSON)')
    parser.add_argument('--v2-splits', default='data/processed_v2/splits_preprocessed',
                        help='Path to v2 processed splits (JSON) — use if available')
    parser.add_argument('--acl-dir',
                        default='ACL_ICWSM_2018_datasets/ACL_ICWSM_2018_datasets',
                        help='ACL_ICWSM dataset root')
    parser.add_argument('--iscram-dir',
                        default='ACL_ICWSM_2018_datasets/ISCRAM2013/ISCRAM2013_dataset/Joplin_2011_labeled_data',
                        help='ISCRAM 2013 Joplin labeled data directory')
    args = parser.parse_args()

    seen: set[str] = set()
    corpus: list[str] = []

    print('Building TAPT crisis corpus ...')

    # CrisisMMD via v1 or v2 splits
    for splits_path in (args.v2_splits, args.v1_splits):
        p = Path(splits_path)
        if p.exists():
            n = collect_from_json_splits(p, seen, corpus)
            print(f'  {splits_path}: {n} unique texts added')
            break

    # ACL_ICWSM — train + dev + test TSVs
    acl = Path(args.acl_dir)
    for subdir, event in [('nepal', 'Nepal'), ('queensland', 'Queensland')]:
        for split in ('train', 'dev', 'test'):
            pattern = f'2015_Nepal_Earthquake_{split}.tsv' if 'Nepal' in event \
                      else f'2013_Queensland_Floods_{split}.tsv'
            fp = acl / subdir / pattern
            n = collect_from_tsv(fp, text_col=1, seen=seen, out=corpus)
            if n:
                print(f'  {fp.name}: {n} added')

    # ISCRAM 2013 — all CSV files, all tweets
    iscram = Path(args.iscram_dir)
    iscram_files = [
        ('01_personal-informative-other/a131709.csv',                       ['tweet', 'text']),
        ('02_informative_caution-infosrc-donation-damage-other/a121571.csv', ['text', 'tweet']),
        ('03_caution-n-advice_classify-extract/a122047.csv',                 ['text', 'tweet']),
        ('03_damage-n-casualties_classify-extract/a126730.csv',              ['text', 'tweet']),
        ('03_donation-help_classify-extract/a126728.csv',                    ['text', 'tweet']),
        ('03_infosrc_classify-extract/a122582.csv',                          ['text', 'tweet']),
    ]
    for rel_path, cols in iscram_files:
        fp = iscram / rel_path
        n = collect_from_iscram_csv(fp, cols, seen, corpus)
        if n:
            print(f'  {fp.name}: {n} added')

    print(f'\nTotal unique tweets in corpus: {len(corpus)}')

    # Write output
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(corpus) + '\n')

    print(f'Corpus written to: {out_path}')
    print('Next: python scripts/pretrain_tapt.py')


if __name__ == '__main__':
    main()
