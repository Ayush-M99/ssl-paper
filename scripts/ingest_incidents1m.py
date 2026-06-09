"""
Incidents1M 4-class image ingestion for Paper 1 (Phase A3).

Reads eccv_train.json + eccv_val.json, filters to images whose incident
category maps to one of {earthquake, flood, wildfire, hurricane} via
config/incidents1m_label_map.yaml, then downloads the images in parallel
with resume support (already-downloaded images are skipped).

Output layout:
    data/incidents1m/4class/
        images/{class}/{sha8}.jpg        <- downloaded images
        index.json                       <- [{path, url, label, source_key}]
        download_stats.json              <- counts, fail rate, etc.

Usage:
    python scripts/ingest_incidents1m.py
    python scripts/ingest_incidents1m.py --workers 16 --max-per-class 10000
    python scripts/ingest_incidents1m.py --dry-run     # index only, no download
"""

import argparse
import hashlib
import json
import logging
import os
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import yaml

logging.basicConfig(
    format='%(asctime)s %(levelname)s %(message)s',
    datefmt='%H:%M:%S',
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Label map loading
# ---------------------------------------------------------------------------

def load_label_map(map_path: Path) -> dict[str, str]:
    """Return {incident_tag -> class_name}, respecting priority order."""
    with open(map_path) as f:
        raw = yaml.safe_load(f)

    tag2class: dict[str, str] = {}
    priority_order = ['earthquake', 'flood', 'wildfire', 'hurricane']
    for cls in priority_order:
        tags = raw.get(cls, [])
        for tag in tags:
            if tag not in tag2class:   # first match wins
                tag2class[tag] = cls
    return tag2class


# ---------------------------------------------------------------------------
# Index building
# ---------------------------------------------------------------------------

def build_index(json_files: list[Path], tag2class: dict[str, str],
                max_per_class: int | None) -> list[dict]:
    """
    Scan JSON files and build a list of candidate entries.
    Each entry: {url, label, source_key, path (relative, not yet on disk)}
    """
    counts: dict[str, int] = {cls: 0 for cls in set(tag2class.values())}
    index: list[dict] = []
    seen_urls: set[str] = set()

    for jf in json_files:
        logger.info(f'Scanning {jf.name} ...')
        with open(jf, encoding='utf-8') as f:
            data: dict = json.load(f)

        for source_key, entry in data.items():
            url = entry.get('url', '').strip()
            if not url or url in seen_urls:
                continue

            incidents = set(entry.get('incidents', {}).keys())
            # Priority-ordered match
            label = None
            for tag, cls in tag2class.items():
                if tag in incidents:
                    label = cls
                    break
            if label is None:
                continue

            if max_per_class and counts[label] >= max_per_class:
                continue

            # Stable filename: first 8 chars of URL's sha256
            url_hash = hashlib.sha256(url.encode()).hexdigest()[:8]
            rel_path = f'images/{label}/{url_hash}.jpg'

            seen_urls.add(url)
            counts[label] += 1
            index.append({
                'url':        url,
                'label':      label,
                'source_key': source_key,
                'path':       rel_path,
            })

    logger.info('Index counts:')
    for cls, n in sorted(counts.items()):
        logger.info(f'  {cls:12s}: {n:,}')
    logger.info(f'  Total       : {len(index):,}')
    return index


# ---------------------------------------------------------------------------
# Downloading
# ---------------------------------------------------------------------------

def _download_one(entry: dict, out_dir: Path,
                  timeout: int) -> tuple[str, bool, str]:
    """Download a single image. Returns (label, success, reason)."""
    import requests
    dest = out_dir / entry['path']
    if dest.exists():
        return entry['label'], True, 'cached'

    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        resp = requests.get(entry['url'], timeout=timeout, stream=True)
        resp.raise_for_status()
        content_type = resp.headers.get('content-type', '')
        if 'image' not in content_type and 'octet' not in content_type:
            return entry['label'], False, f'bad content-type: {content_type}'
        with open(dest, 'wb') as f:
            for chunk in resp.iter_content(chunk_size=65536):
                f.write(chunk)
        if dest.stat().st_size < 1024:
            dest.unlink()
            return entry['label'], False, 'file too small'
        return entry['label'], True, 'downloaded'
    except Exception as e:
        return entry['label'], False, str(e)[:80]


def download_images(index: list[dict], out_dir: Path,
                    workers: int, timeout: int) -> dict:
    """Parallel download with progress logging. Returns stats dict."""
    total   = len(index)
    success = 0
    failed  = 0
    cached  = 0
    t0      = time.time()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_download_one, entry, out_dir, timeout): entry
            for entry in index
        }
        for i, fut in enumerate(as_completed(futures), 1):
            label, ok, reason = fut.result()
            if ok:
                if reason == 'cached':
                    cached += 1
                else:
                    success += 1
            else:
                failed += 1

            if i % 500 == 0 or i == total:
                elapsed = time.time() - t0
                rate = i / elapsed
                eta  = (total - i) / rate if rate > 0 else 0
                logger.info(
                    f'  [{i:,}/{total:,}] '
                    f'ok={success+cached:,} fail={failed:,} '
                    f'rate={rate:.1f}/s eta={eta/60:.1f}min'
                )

    return {
        'total':      total,
        'downloaded': success,
        'cached':     cached,
        'failed':     failed,
        'success_pct': round(100 * (success + cached) / max(total, 1), 2),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description='Download Incidents1M 4-class subset for Paper 1'
    )
    parser.add_argument('--raw-dir',   default='data/incidents1m/raw',
                        help='Directory containing eccv_*.json + multi_label_*.json')
    parser.add_argument('--out-dir',   default='data/incidents1m/4class',
                        help='Output directory for images + index')
    parser.add_argument('--label-map', default='config/incidents1m_label_map.yaml')
    parser.add_argument('--workers',   type=int, default=8,
                        help='Parallel download threads')
    parser.add_argument('--timeout',   type=int, default=15,
                        help='Per-request timeout in seconds')
    parser.add_argument('--max-per-class', type=int, default=None,
                        help='Cap images per class (useful for quick tests)')
    parser.add_argument('--dry-run',   action='store_true',
                        help='Build index only — skip download')
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load label map ────────────────────────────────────────────────────
    tag2class = load_label_map(Path(args.label_map))
    logger.info(f'Label map: {len(tag2class)} incident tags -> 4 classes')

    # ── Build / reload index ──────────────────────────────────────────────
    index_path = out_dir / 'index.json'
    if index_path.exists():
        logger.info(f'Loading existing index from {index_path} ...')
        with open(index_path) as f:
            index = json.load(f)
        logger.info(f'  {len(index):,} entries in index')
    else:
        json_files = [
            raw_dir / 'eccv_train.json',
            raw_dir / 'eccv_val.json',
        ]
        json_files = [p for p in json_files if p.exists()]
        if not json_files:
            logger.error(f'No JSON files found in {raw_dir}')
            raise SystemExit(1)

        index = build_index(json_files, tag2class, args.max_per_class)
        with open(index_path, 'w') as f:
            json.dump(index, f)
        logger.info(f'Index saved to {index_path}')

    if args.dry_run:
        logger.info('Dry run — skipping download.')
        return

    # ── Download ──────────────────────────────────────────────────────────
    logger.info(f'Downloading {len(index):,} images with {args.workers} workers ...')
    stats = download_images(index, out_dir, args.workers, args.timeout)

    stats_path = out_dir / 'download_stats.json'
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)

    logger.info('Download complete:')
    for k, v in stats.items():
        logger.info(f'  {k}: {v}')
    logger.info(f'Stats saved to {stats_path}')
    logger.info(f'Images in: {out_dir}/images/')
    logger.info('Next: python scripts/finetune_image_incidents1m.py')


if __name__ == '__main__':
    main()
