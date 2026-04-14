"""
Load CrisisMMD Dataset
Converts CrisisMMD v2.0 to unified JSON format

TSV files are per-event (e.g. california_wildfires_final_data.tsv),
not pre-split. This script merges all events, detects or creates
train/val/test splits, and saves unified JSON.
"""

import json
import csv
from pathlib import Path
import yaml
import logging
import random
from typing import List, Dict, Optional
from collections import Counter

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Reproducible splits
RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
# TEST_RATIO  = 0.15  (remainder)


class CrisisMMDLoader:
    """Loads and processes CrisisMMD v2.0 dataset (per-event TSV format)"""

    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.raw_data_dir       = Path(self.config['PATHS']['RAW_DATA'])
        self.processed_data_dir = Path(self.config['PATHS']['PROCESSED_DATA'])

        base   = self.raw_data_dir / 'CrisisMMD'
        nested = base / 'CrisisMMD_v2.0' / 'CrisisMMD_v2.0'
        self.crisismmd_dir = nested if nested.exists() else base

        ann = self.crisismmd_dir / 'annotations'
        self.annotations_dir = ann if ann.exists() else self.crisismmd_dir
        self.image_dir       = self.crisismmd_dir / 'data_image'

        self.event_to_disaster = {
            'california_wildfires': 'wildfire',
            'hurricane_harvey':     'hurricane',
            'hurricane_irma':       'hurricane',
            'hurricane_maria':      'hurricane',
            'iraq_iran_earthquake': 'earthquake',
            'mexico_earthquake':    'earthquake',
            'srilanka_floods':      'flood',
        }

        logger.info("CrisisMMD Loader initialized")
        logger.info(f"CrisisMMD dir:   {self.crisismmd_dir}")
        logger.info(f"Annotations dir: {self.annotations_dir}")
        logger.info(f"Image dir:       {self.image_dir}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _is_valid_tsv(self, path: Path) -> bool:
        """Skip macOS metadata files (._*) and non-tsv files"""
        return path.suffix == '.tsv' and not path.name.startswith('._')

    def _get_event_tsv_files(self) -> List[Path]:
        """Return all valid per-event TSV files, sorted"""
        return sorted(
            p for p in self.annotations_dir.glob('*.tsv')
            if self._is_valid_tsv(p)
        )

    def map_event_to_disaster(self, event_name: str) -> str:
        event_lower = event_name.lower().replace(' ', '_').replace('-', '_')
        for key, disaster in self.event_to_disaster.items():
            if key in event_lower:
                return disaster
        if 'wildfire' in event_lower or 'fire' in event_lower:
            return 'wildfire'
        if any(k in event_lower for k in ('hurricane', 'irma', 'harvey', 'maria')):
            return 'hurricane'
        if any(k in event_lower for k in ('earthquake', 'quake')):
            return 'earthquake'
        if 'flood' in event_lower:
            return 'flood'
        return 'not_disaster'

    def _infer_event_name(self, filepath: Path) -> str:
        """Derive event name from filename, e.g. california_wildfires_final_data -> california_wildfires"""
        stem = filepath.stem
        for suffix in ('_final_data', '_data', '_final'):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        return stem

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load_tsv_file(self, filepath: Path) -> List[Dict]:
        """Load a TSV file; tries utf-8 then latin-1 as fallback"""
        for encoding in ('utf-8', 'latin-1', 'cp1252'):
            try:
                with open(filepath, 'r', encoding=encoding) as f:
                    reader = csv.DictReader(f, delimiter='\t')
                    data = list(reader)
                logger.info(f"Loaded {len(data):>5} rows from {filepath.name}  (encoding={encoding})")
                return data
            except UnicodeDecodeError:
                continue
            except Exception as e:
                logger.error(f"Error loading {filepath}: {e}")
                return []
        logger.error(f"Could not decode {filepath.name} with any supported encoding")
        return []

    def convert_row(self, row: Dict, event_name: str) -> Optional[Dict]:
        """Convert one TSV row to unified format. Returns None if row is invalid."""
        text = row.get('tweet_text', '').strip()
        if not text:
            return None

        image_rel = row.get('image', '').strip()
        disaster  = self.map_event_to_disaster(
            row.get('event_name', event_name)
        )

        return {
            'id':             row.get('tweet_id', '').strip(),
            'text':           text,
            'disaster_type':  disaster,
            'event_name':     row.get('event_name', event_name).strip(),
            'has_image':      bool(image_rel),
            'image_path':     str(self.image_dir / image_rel) if image_rel else '',
            'original_split': row.get('split', row.get('set', '')).strip(),
            'label_text':     row.get('label_text', row.get('label', '')).strip(),
            'label_image':    row.get('label_image', '').strip(),
            'source':         'CrisisMMD',
        }

    def load_all_events(self) -> List[Dict]:
        """Load every per-event TSV and return a flat list of unified records"""
        tsv_files = self._get_event_tsv_files()

        if not tsv_files:
            logger.error(f"No valid TSV files found in {self.annotations_dir}")
            return []

        logger.info(f"Found {len(tsv_files)} event TSV file(s)")

        all_records: List[Dict] = []

        for filepath in tsv_files:
            event_name = self._infer_event_name(filepath)
            rows       = self.load_tsv_file(filepath)

            converted = 0
            for row in rows:
                record = self.convert_row(row, event_name)
                if record:
                    all_records.append(record)
                    converted += 1

            logger.info(f"  {event_name}: {converted}/{len(rows)} valid rows")

        logger.info(f"Total records loaded: {len(all_records)}")
        return all_records

    # ------------------------------------------------------------------
    # Splitting
    # ------------------------------------------------------------------

    def split_dataset(self, records: List[Dict]) -> Dict[str, List[Dict]]:
        """
        Assign train/val/test split.
        - If records already have an 'original_split' column, use it.
        - Otherwise, do a stratified random split by disaster_type.
        """
        has_split_col = any(r.get('original_split') for r in records)

        if has_split_col:
            logger.info("Using original split column from TSV files")
            splits: Dict[str, List[Dict]] = {'train': [], 'val': [], 'test': []}
            split_map = {
                'train': 'train', 'training': 'train',
                'dev':   'val',   'val': 'val', 'valid': 'val', 'development': 'val',
                'test':  'test',  'testing': 'test',
            }
            unassigned = []
            for r in records:
                key = split_map.get(r['original_split'].lower(), '')
                if key:
                    splits[key].append(r)
                else:
                    unassigned.append(r)

            if unassigned:
                logger.warning(f"{len(unassigned)} records had unknown split value — adding to train")
                splits['train'].extend(unassigned)

            return splits

        # Stratified random split
        logger.info(
            f"No split column found — stratified random split "
            f"({TRAIN_RATIO:.0%} / {VAL_RATIO:.0%} / {1-TRAIN_RATIO-VAL_RATIO:.0%})"
        )
        random.seed(RANDOM_SEED)

        by_disaster: Dict[str, List[Dict]] = {}
        for r in records:
            by_disaster.setdefault(r['disaster_type'], []).append(r)

        splits = {'train': [], 'val': [], 'test': []}

        for disaster, items in by_disaster.items():
            random.shuffle(items)
            n       = len(items)
            n_train = int(n * TRAIN_RATIO)
            n_val   = int(n * VAL_RATIO)

            splits['train'].extend(items[:n_train])
            splits['val'].extend(items[n_train: n_train + n_val])
            splits['test'].extend(items[n_train + n_val:])

        for split_name, split_records in splits.items():
            for r in split_records:
                r['split'] = split_name

        return splits

    # ------------------------------------------------------------------
    # Saving & reporting
    # ------------------------------------------------------------------

    def save_unified_dataset(self, data: Dict[str, List[Dict]]):
        splits_dir = self.processed_data_dir / 'splits'
        splits_dir.mkdir(parents=True, exist_ok=True)

        for split_name, split_data in data.items():
            filepath = splits_dir / f'{split_name}.json'
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(split_data, f, indent=2, ensure_ascii=False)
            logger.info(f"[SUCCESS] Saved {split_name} ({len(split_data)} samples): {filepath}")

        all_samples = [s for split_data in data.values() for s in split_data]
        combined_path = self.processed_data_dir / 'unified_dataset_crisismmd.json'
        with open(combined_path, 'w', encoding='utf-8') as f:
            json.dump(all_samples, f, indent=2, ensure_ascii=False)
        logger.info(f"[SUCCESS] Saved combined ({len(all_samples)} samples): {combined_path}")

    def print_statistics(self, data: Dict[str, List[Dict]]):
        print("\n" + "=" * 70)
        print("DATASET STATISTICS")
        print("=" * 70)

        for split_name, split_data in data.items():
            if not split_data:
                print(f"\n{split_name.upper()} SET: (empty)")
                continue
            print(f"\n{split_name.upper()} SET ({len(split_data)} samples):")
            disaster_counts = Counter(item['disaster_type'] for item in split_data)
            for disaster, count in sorted(disaster_counts.items()):
                pct = count / len(split_data) * 100
                print(f"  {disaster:22s}: {count:5d} ({pct:5.2f}%)")

        total = sum(len(v) for v in data.values())
        print(f"\n  {'TOTAL':22s}: {total:5d}")
        print("=" * 70)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    print("=" * 70)
    print("LOADING CRISISMMD DATASET")
    print("=" * 70)

    loader = CrisisMMDLoader()

    if not loader.crisismmd_dir.exists():
        print(f"\n[ERROR] CrisisMMD directory not found: {loader.crisismmd_dir}")
        print("Please extract CrisisMMD v2.0 to: data/raw/CrisisMMD/")
        return

    tsv_files = loader._get_event_tsv_files()
    print(f"\nAnnotations dir: {loader.annotations_dir}")
    print(f"Found {len(tsv_files)} valid TSV file(s):")
    for f in tsv_files:
        print(f"  - {f.name}")

    if not tsv_files:
        print("\n[ERROR] No valid TSV files found (files starting with ._ are skipped).")
        return

    print("\n" + "=" * 70)
    print("LOADING DATA...")
    print("=" * 70)

    all_records = loader.load_all_events()

    if not all_records:
        print("\n[ERROR] No data loaded!")
        return

    print("\n" + "=" * 70)
    print("SPLITTING DATA...")
    print("=" * 70)

    data = loader.split_dataset(all_records)
    loader.print_statistics(data)

    print("\n" + "=" * 70)
    print("SAVING UNIFIED DATASET...")
    print("=" * 70)
    loader.save_unified_dataset(data)

    print("\n" + "=" * 70)
    print("COMPLETE!")
    print("=" * 70)
    print("\nNext steps:")
    print("  python scripts/preprocess_data.py")
    print("  python scripts/train_text_classifier.py")
    print("  python scripts/evaluate_model.py")
    print("=" * 70)


if __name__ == "__main__":
    main()