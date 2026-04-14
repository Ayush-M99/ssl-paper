"""
verify_images.py
Audits image availability in CrisisMMD data_image/ folder and patches
splits_preprocessed JSON files so has_image and image_path are correct.

Run BEFORE train_image_classifier.py
"""

import sys
import json
import yaml
from pathlib import Path
from collections import defaultdict, Counter
import logging

sys.stdout.reconfigure(encoding='utf-8')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = 'config/config.yaml') -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def find_image_dir(config: dict) -> Path:
    raw = Path(config['PATHS']['RAW_DATA'])
    candidates = [
        raw / 'CrisisMMD' / 'CrisisMMD_v2.0' / 'CrisisMMD_v2.0' / 'data_image',
        raw / 'CrisisMMD' / 'CrisisMMD_v2.0' / 'data_image',
        raw / 'CrisisMMD' / 'data_image',
        raw / 'data_image',
    ]
    for p in candidates:
        if p.exists():
            logger.info(f"Found image dir: {p}")
            return p
    logger.warning("data_image directory not found in any expected location.")
    return candidates[0]  # return best guess for reporting


def build_image_index(image_dir: Path) -> dict:
    """
    Returns a dict: filename_stem -> full_path
    Also indexes by full relative sub-path for flexible matching.
    """
    if not image_dir.exists():
        logger.error(f"Image directory does not exist: {image_dir}")
        return {}

    index = {}
    extensions = {'.jpg', '.jpeg', '.png', '.gif', '.webp'}
    total = 0
    for p in image_dir.rglob('*'):
        if p.is_file() and p.suffix.lower() in extensions:
            index[p.name] = p           # by filename
            index[p.stem] = p           # by stem (no extension)
            index[str(p)] = p           # by full path
            total += 1

    logger.info(f"Indexed {total} images from {image_dir}")
    return index


def resolve_image_path(sample: dict, image_dir: Path, index: dict) -> str:
    """
    Try multiple strategies to find the image file for a sample.
    Returns resolved absolute path string, or '' if not found.
    """
    # Strategy 1: existing image_path field
    raw_path = sample.get('image_path', '').strip()
    if raw_path:
        p = Path(raw_path)
        if p.exists():
            return str(p)
        # Try just the filename part
        filename = p.name
        if filename in index:
            return str(index[filename])
        stem = p.stem
        if stem in index:
            return str(index[stem])

    # Strategy 2: construct from tweet_id
    tweet_id = sample.get('id', '').strip()
    if tweet_id:
        for ext in ('.jpg', '.jpeg', '.png'):
            candidate = image_dir / f"{tweet_id}{ext}"
            if candidate.exists():
                return str(candidate)
        if tweet_id in index:
            return str(index[tweet_id])

    # Strategy 3: search by event subfolder (multiple filename patterns)
    event = sample.get('event_name', '').strip()
    if event and tweet_id:
        event_dir = image_dir / event
        if event_dir.exists():
            # Try all common CrisisMMD filename patterns
            name_patterns = [
                f"{tweet_id}",                    # plain tweet_id
                f"{event}_{tweet_id}",            # event_tweetid (most common in CrisisMMD)
                f"{tweet_id}_{event}",            # tweetid_event
            ]
            for pattern in name_patterns:
                for ext in ('.jpg', '.jpeg', '.png', '.gif'):
                    candidate = event_dir / f"{pattern}{ext}"
                    if candidate.exists():
                        return str(candidate)

    # Strategy 4: brute-force index lookup with tweet_id fragment
    if tweet_id:
        for key in index:
            if tweet_id in key:
                return str(index[key])

    return ''


def audit_split(split_path: Path, image_dir: Path, index: dict) -> tuple[list, dict]:
    with open(split_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    stats = {
        'total': len(data),
        'found': 0,
        'missing': 0,
        'by_disaster': defaultdict(lambda: {'found': 0, 'missing': 0}),
    }

    patched = []
    for sample in data:
        resolved = resolve_image_path(sample, image_dir, index)
        sample = dict(sample)  # copy
        if resolved:
            sample['image_path'] = resolved
            sample['has_image'] = True
            stats['found'] += 1
            stats['by_disaster'][sample.get('disaster_type', 'unknown')]['found'] += 1
        else:
            sample['image_path'] = ''
            sample['has_image'] = False
            stats['missing'] += 1
            stats['by_disaster'][sample.get('disaster_type', 'unknown')]['missing'] += 1
        patched.append(sample)

    return patched, stats


def print_audit_report(split_name: str, stats: dict):
    total = stats['total']
    found = stats['found']
    missing = stats['missing']
    pct = found / total * 100 if total > 0 else 0

    print(f"\n  {split_name.upper()} ({total} samples)")
    print(f"    Images found   : {found:>5} ({pct:5.1f}%)")
    print(f"    Images missing : {missing:>5}")
    print(f"    By disaster:")
    for dtype, counts in sorted(stats['by_disaster'].items()):
        f = counts['found']
        m = counts['missing']
        sub_total = f + m
        sub_pct = f / sub_total * 100 if sub_total > 0 else 0
        print(f"      {dtype:22s}: {f:4d}/{sub_total:4d} ({sub_pct:5.1f}%)")


def main():
    print("=" * 70)
    print("IMAGE VERIFICATION - CrisisMMD")
    print("=" * 70)

    config = load_config()
    processed_data_dir = Path(config['PATHS']['PROCESSED_DATA'])
    image_dir = find_image_dir(config)

    print(f"\nImage directory : {image_dir}")
    print(f"Exists          : {image_dir.exists()}")

    if not image_dir.exists():
        print("\n[WARNING] Image directory not found.")
        print("  Expected location: data/raw/CrisisMMD/CrisisMMD_v2.0/CrisisMMD_v2.0/data_image/")
        print("  Image-based training will not be possible until images are available.")
        print("\n  If you have the images elsewhere, update find_image_dir() in this script.")
        return

    print("\nBuilding image index...")
    index = build_image_index(image_dir)
    print(f"Total images indexed: {len(index) // 3}")  # 3 entries per image (name/stem/path)

    # Try both splits dirs, patch both
    for splits_dir_name in ('splits_preprocessed', 'splits'):
        splits_dir = processed_data_dir / splits_dir_name
        if not splits_dir.exists():
            continue

        print(f"\n{'=' * 70}")
        print(f"AUDITING: {splits_dir_name}/")
        print('=' * 70)

        for split_name in ('train', 'val', 'test'):
            split_path = splits_dir / f'{split_name}.json'
            if not split_path.exists():
                continue

            patched, stats = audit_split(split_path, image_dir, index)
            print_audit_report(split_name, stats)

            # Overwrite with patched version
            with open(split_path, 'w', encoding='utf-8') as f:
                json.dump(patched, f, indent=2, ensure_ascii=False)

        print(f"\n[SUCCESS] Patched files in {splits_dir}/")

    print("\n" + "=" * 70)
    print("NEXT STEP")
    print("=" * 70)
    print("  If images were found: python scripts/train_image_classifier.py")
    print("  If 0 images found   : Download CrisisMMD images and re-run this script")
    print("  Image download info : https://crisisnlp.qcri.org/crisismmd")


if __name__ == '__main__':
    main()