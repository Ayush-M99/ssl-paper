"""
Data Preprocessing Pipeline for Disaster Classification
Handles text preprocessing, image preprocessing, and dataset preparation
"""

import re
import json
import yaml
from pathlib import Path
from typing import List, Dict, Optional
import logging
from tqdm import tqdm
import numpy as np

import emoji

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Fields to carry through from raw sample — includes all CrisisMMD fields
PASSTHROUGH_FIELDS = [
    'id', 'disaster_type', 'event_name', 'source', 'split',
    'original_split', 'label_text', 'label_image', 'has_image',
    'image_path', 'created_at', 'geo',
]


class TextPreprocessor:
    """Handles all text preprocessing operations"""

    def __init__(self, config: Dict):
        self.config = config['PREPROCESSING']['TEXT']
        logger.info("Text Preprocessor initialized")

    def clean_text(self, text: str) -> str:
        """
        Clean and preprocess social media text.

        Order matters:
          1. Decode bytes / normalize unicode
          2. Handle URLs (before mention/hashtag handling)
          3. Handle mentions
          4. Handle hashtags (keep text, strip #)
          5. Handle emojis
          6. Normalize whitespace
          7. Light punctuation cleanup (keep crisis-relevant chars)
        """
        if not text:
            return ""

        text = str(text)

        # Normalize unicode (handles curly quotes, em-dashes, etc.)
        import unicodedata
        text = unicodedata.normalize('NFKC', text)

        if self.config['lowercase']:
            text = text.lower()

        # Replace URLs with token so model sees "there was a url here"
        if self.config['remove_urls']:
            text = re.sub(r'http\S+|www\S+|pic\.twitter\.com\S+', '[URL]', text)

        # Replace @mentions with token (anonymise but keep slot)
        if self.config['remove_mentions']:
            text = re.sub(r'@\w+', '[USER]', text)

        # Hashtags: always keep the word, just strip the # symbol
        # e.g. #HurricaneHarvey -> HurricaneHarvey (strong disaster signal)
        text = re.sub(r'#(\w+)', r'\1', text)

        # Handle emojis
        if self.config['remove_emojis']:
            text = emoji.replace_emoji(text, replace=' ')
        else:
            text = emoji.demojize(text, delimiters=(' ', ' '))

        # Expand common Twitter abbreviations
        text = re.sub(r'\bRT\b', '', text)          # retweet marker
        text = re.sub(r'\bvia\s+\[USER\]', '', text) # "via @user"

        # Keep alphanumeric + punctuation useful in crisis context
        # Kept: . , ! ? - / % : ' "
        # Removed: brackets, pipes, backslashes, etc.
        text = re.sub(r"[^\w\s.,!?\-/%:'\"]+", ' ', text)

        # Collapse whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    def is_valid_text(self, text: str) -> bool:
        """
        Validate text quality.

        Thresholds are deliberately lenient for crisis tweets which
        often contain numbers, codes, coordinates, and abbreviations.
        """
        if not text:
            return False

        # Too short to be meaningful
        if len(text.split()) < self.config.get('min_words', 3):
            return False

        # Minimum character length
        if len(text) < self.config['min_length']:
            return False

        # Must have at least some alphabetic content
        # Using 30% (not 50%) — crisis tweets legitimately contain lots of numbers
        alpha_chars = sum(c.isalpha() for c in text)
        if len(text) > 0 and alpha_chars / len(text) < 0.30:
            return False

        return True

    def extract_keywords(self, text: str) -> List[str]:
        """Extract meaningful keywords (basic, no NLP dependency)"""
        STOP_WORDS = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at',
            'to', 'for', 'is', 'are', 'was', 'were', 'be', 'been',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
            'could', 'should', 'may', 'might', 'this', 'that', 'with',
            'from', 'by', 'as', 'if', 'it', 'its', 'of', 'not', 'url',
            'user',
        }
        words = text.lower().split()
        return [w for w in words if w not in STOP_WORDS and len(w) > 3]


class ImagePreprocessor:
    """Handles all image preprocessing operations"""

    def __init__(self, config: Dict):
        self.config = config['PREPROCESSING']['IMAGE']
        self.target_size = tuple(self.config['target_size'])
        logger.info(f"Image Preprocessor initialized (target size: {self.target_size})")

    def preprocess_image_path(self, image_path: str) -> Optional[str]:
        """Validate image path and return it if usable, else None"""
        if not image_path:
            return None

        path = Path(image_path)

        if not path.exists():
            # Don't spam the log — image absence is common in CrisisMMD
            return None

        valid_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.webp'}
        if path.suffix.lower() not in valid_extensions:
            logger.warning(f"Unsupported image format: {image_path}")
            return None

        return str(path)

    def get_image_info(self, image_path: str) -> Dict:
        p = Path(image_path)
        return {
            'path':       image_path,
            'exists':     p.exists(),
            'size_bytes': p.stat().st_size if p.exists() else 0,
            'format':     p.suffix.lower(),
        }


class DatasetPreprocessor:
    """Main preprocessing pipeline"""

    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.text_preprocessor  = TextPreprocessor(self.config)
        self.image_preprocessor = ImagePreprocessor(self.config)

        self.raw_data_dir       = Path(self.config['PATHS']['RAW_DATA'])
        self.processed_data_dir = Path(self.config['PATHS']['PROCESSED_DATA'])
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Dataset Preprocessor initialized")

    # ------------------------------------------------------------------
    # Single-sample preprocessing
    # ------------------------------------------------------------------

    def preprocess_sample(self, sample: Dict) -> Optional[Dict]:
        """Preprocess one sample. Returns None if the sample should be dropped."""
        processed = {}

        # --- Text ---
        raw_text = sample.get('text', '')
        cleaned_text = self.text_preprocessor.clean_text(raw_text)

        if not self.text_preprocessor.is_valid_text(cleaned_text):
            logger.debug(f"Dropping sample (invalid text): {sample.get('id', '?')}")
            return None

        processed['text']          = cleaned_text
        processed['text_original'] = raw_text
        processed['keywords']      = self.text_preprocessor.extract_keywords(cleaned_text)

        # --- Image ---
        image_path = self.image_preprocessor.preprocess_image_path(
            sample.get('image_path', '')
        )
        if image_path:
            processed['image_path'] = image_path
            processed['image_info'] = self.image_preprocessor.get_image_info(image_path)

        # --- Pass through all CrisisMMD / loader fields ---
        for key in PASSTHROUGH_FIELDS:
            if key in sample and key not in processed:
                processed[key] = sample[key]

        # --- Derived flags ---
        processed['preprocessed'] = True
        processed['has_text']     = True
        processed['has_image']    = image_path is not None

        return processed

    # ------------------------------------------------------------------
    # Preprocess a single split file in-place
    # ------------------------------------------------------------------

    def preprocess_split_file(self, input_file: Path, output_file: Path) -> Dict:
        """Preprocess one split JSON file and write output."""
        logger.info(f"Processing: {input_file.name}")

        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        processed_data = []
        skipped = 0

        for sample in tqdm(data, desc=f"  {input_file.stem}", leave=False):
            result = self.preprocess_sample(sample)
            if result:
                processed_data.append(result)
            else:
                skipped += 1

        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(processed_data, f, indent=2, ensure_ascii=False)

        logger.info(
            f"  {input_file.stem}: {len(processed_data)} kept, {skipped} dropped"
            f" -> {output_file}"
        )
        return self.calculate_statistics(processed_data)

    # ------------------------------------------------------------------
    # Preprocess all splits produced by load_crisismmd.py
    # ------------------------------------------------------------------

    def preprocess_all_splits(self) -> Dict[str, Dict]:
        """
        Preprocess the train/val/test splits already created by the loader.
        Input:  processed/splits/{train,val,test}.json
        Output: processed/splits_preprocessed/{train,val,test}.json
        """
        input_splits_dir  = self.processed_data_dir / 'splits'
        output_splits_dir = self.processed_data_dir / 'splits_preprocessed'

        all_stats = {}

        for split_name in ('train', 'val', 'test'):
            input_file  = input_splits_dir  / f'{split_name}.json'
            output_file = output_splits_dir / f'{split_name}.json'

            if not input_file.exists():
                logger.warning(f"Split file not found, skipping: {input_file}")
                continue

            stats = self.preprocess_split_file(input_file, output_file)
            all_stats[split_name] = stats

        return all_stats

    # ------------------------------------------------------------------
    # Optionally preprocess the combined file too
    # ------------------------------------------------------------------

    def preprocess_combined(self) -> Dict:
        """Preprocess the combined unified_dataset_crisismmd.json if present."""
        # Try both filenames the loader might have produced
        for candidate in (
            'unified_dataset_crisismmd.json',
            'unified_dataset.json',
        ):
            input_file = self.processed_data_dir / candidate
            if input_file.exists():
                output_file = self.processed_data_dir / 'preprocessed_dataset.json'
                return self.preprocess_split_file(input_file, output_file)

        logger.warning("No combined dataset file found — skipping combined preprocessing")
        return {}

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def calculate_statistics(self, data: List[Dict]) -> Dict:
        if not data:
            return {}

        text_lengths = [len(d['text'].split()) for d in data if 'text' in d]

        stats = {
            'total_samples':   len(data),
            'with_text':       sum(1 for d in data if d.get('has_text')),
            'with_image':      sum(1 for d in data if d.get('has_image')),
            'multimodal':      sum(1 for d in data if d.get('has_text') and d.get('has_image')),
            'by_disaster_type': {},
            'by_event':         {},
            'by_label_text':    {},
            'sources':          {},
        }

        for sample in data:
            for key, field in (
                ('by_disaster_type', 'disaster_type'),
                ('by_event',         'event_name'),
                ('by_label_text',    'label_text'),
                ('sources',          'source'),
            ):
                val = sample.get(field, 'unknown') or 'unknown'
                stats[key][val] = stats[key].get(val, 0) + 1

        if text_lengths:
            stats['text_word_count'] = {
                'mean':   float(np.mean(text_lengths)),
                'median': float(np.median(text_lengths)),
                'min':    int(min(text_lengths)),
                'max':    int(max(text_lengths)),
            }

        return stats

    def print_split_statistics(self, all_stats: Dict[str, Dict]):
        print("\n" + "=" * 70)
        print("PREPROCESSING STATISTICS")
        print("=" * 70)

        for split_name, stats in all_stats.items():
            if not stats:
                continue
            print(f"\n{split_name.upper()} ({stats.get('total_samples', 0)} samples)")
            print(f"  With image : {stats.get('with_image', 0)}")
            print(f"  Multimodal : {stats.get('multimodal', 0)}")

            print("  Disaster types:")
            for dtype, count in sorted(stats.get('by_disaster_type', {}).items()):
                pct = count / stats['total_samples'] * 100
                print(f"    {dtype:22s}: {count:5d} ({pct:5.1f}%)")

            if 'text_word_count' in stats:
                wc = stats['text_word_count']
                print(f"  Word count  : mean={wc['mean']:.1f}, "
                      f"median={wc['median']:.1f}, "
                      f"min={wc['min']}, max={wc['max']}")

        total = sum(s.get('total_samples', 0) for s in all_stats.values())
        print(f"\n  TOTAL PREPROCESSED: {total}")
        print("=" * 70)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    print("=" * 70)
    print("DISASTER CLASSIFICATION - DATA PREPROCESSING")
    print("=" * 70)

    preprocessor = DatasetPreprocessor()

    splits_dir = preprocessor.processed_data_dir / 'splits'

    if not splits_dir.exists():
        print(f"\n[ERROR] Splits directory not found: {splits_dir}")
        print("Please run load_crisismmd.py first.")
        return

    split_files = list(splits_dir.glob('*.json'))
    if not split_files:
        print(f"\n[ERROR] No split JSON files found in {splits_dir}")
        print("Please run load_crisismmd.py first.")
        return

    print(f"\nFound split files: {[f.name for f in sorted(split_files)]}")

    # Preprocess all splits
    print("\n" + "=" * 70)
    print("PREPROCESSING SPLITS...")
    print("=" * 70)

    all_stats = preprocessor.preprocess_all_splits()

    # Optionally preprocess combined file
    print("\nPreprocessing combined dataset file (if present)...")
    preprocessor.preprocess_combined()

    # Print statistics
    preprocessor.print_split_statistics(all_stats)

    # Save statistics
    stats_file = preprocessor.processed_data_dir / 'preprocessing_statistics.json'
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(all_stats, f, indent=2, ensure_ascii=False)
    print(f"\nStatistics saved to: {stats_file}")

    print("\n" + "=" * 70)
    print("PREPROCESSING COMPLETE!")
    print("=" * 70)
    print("\nPreprocessed splits are in:")
    print(f"  {preprocessor.processed_data_dir / 'splits_preprocessed'}/")
    print("\nNext steps:")
    print("  python scripts/train_text_classifier.py")
    print("  python scripts/evaluate_model.py")
    print("=" * 70)


if __name__ == "__main__":
    main()