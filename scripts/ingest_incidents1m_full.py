"""
Full Incidents1M corpus ingestion (Paper 2, Phase A).

Unlike Paper 1's `ingest_incidents1m.py` which filters to a 4-class subset,
this script downloads ALL entries with non-empty URLs from both eccv_*.json
and multi_label_*.json — labels are not used (BYOL is unsupervised).

Output layout (sharded to avoid 1M files in one directory):
    {out-dir}/images/{shard}/{sha8}.jpg     # shard = first 2 chars of sha8
    {out-dir}/index.json                    # [{path, url, source_key}]
    {out-dir}/download_stats.json

Resume support: re-running picks up where it left off (skips files on disk).
The `--skip-existing-from-4class` flag also dedupes against Paper 1's
4-class download by URL hash.

Usage:
    python scripts/ingest_incidents1m_full.py --out-dir D:/incidents1m_all --workers 32
    python scripts/ingest_incidents1m_full.py --max-images 500000      # cap for testing
    python scripts/ingest_incidents1m_full.py --dry-run                # index only
"""

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

logging.basicConfig(
    format='%(asctime)s %(levelname)s %(message)s',
    datefmt='%H:%M:%S',
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Index building
# ---------------------------------------------------------------------------

def build_index(json_files: list[Path], max_images: int | None,
                seen_urls: set[str]) -> list[dict]:
    """
    Scan all JSON files, dedupe by URL, return [{url, source_key, path}].
    `seen_urls` may be pre-populated (e.g., from Paper 1's 4-class index)
    to avoid redownloading.
    """
    index: list[dict] = []
    skipped_seen = 0

    for jf in json_files:
        if not jf.exists():
            logger.warning(f'Missing JSON: {jf}')
            continue
        logger.info(f'Scanning {jf.name} ...')
        with open(jf, encoding='utf-8') as f:
            data: dict = json.load(f)

        for source_key, entry in data.items():
            url = entry.get('url', '').strip()
            if not url:
                continue
            if url in seen_urls:
                skipped_seen += 1
                continue
            seen_urls.add(url)

            url_hash = hashlib.sha256(url.encode()).hexdigest()[:8]
            shard = url_hash[:2]
            rel_path = f'images/{shard}/{url_hash}.jpg'

            index.append({
                'url':        url,
                'source_key': source_key,
                'path':       rel_path,
            })

            if max_images and len(index) >= max_images:
                logger.info(f'  Reached --max-images cap ({max_images:,})')
                return index

    if skipped_seen:
        logger.info(f'  Skipped {skipped_seen:,} URLs already seen')
    return index


def load_existing_url_set(p1_4class_index: Path) -> set[str]:
    """Load the URL set from Paper 1's 4-class index, if it exists."""
    if not p1_4class_index.exists():
        return set()
    with open(p1_4class_index) as f:
        data = json.load(f)
    return {entry['url'] for entry in data if entry.get('url')}


# ---------------------------------------------------------------------------
# Downloading
# ---------------------------------------------------------------------------

def _download_one(entry: dict, out_dir: Path,
                  timeout: int) -> tuple[bool, str]:
    """Download a single image. Returns (success, reason)."""
    import requests
    dest = out_dir / entry['path']
    if dest.exists():
        return True, 'cached'

    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        resp = requests.get(entry['url'], timeout=timeout, stream=True)
        resp.raise_for_status()
        ctype = resp.headers.get('content-type', '')
        if 'image' not in ctype and 'octet' not in ctype:
            return False, f'bad content-type: {ctype}'
        with open(dest, 'wb') as f:
            for chunk in resp.iter_content(chunk_size=65536):
                f.write(chunk)
        if dest.stat().st_size < 1024:
            dest.unlink()
            return False, 'file too small'
        return True, 'downloaded'
    except Exception as e:
        return False, str(e)[:80]


def download_images(index: list[dict], out_dir: Path,
                    workers: int, timeout: int) -> dict:
    """Parallel download with periodic progress logging."""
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
            ok, reason = fut.result()
            if ok:
                if reason == 'cached':
                    cached += 1
                else:
                    success += 1
            else:
                failed += 1

            if i % 1000 == 0 or i == total:
                elapsed = time.time() - t0
                rate = i / max(elapsed, 1e-9)
                eta = (total - i) / max(rate, 1e-9)
                logger.info(
                    f'  [{i:,}/{total:,}] '
                    f'ok={success+cached:,} fail={failed:,} '
                    f'rate={rate:.1f}/s eta={eta/60:.1f}min'
                )

    return {
        'total':       total,
        'downloaded':  success,
        'cached':      cached,
        'failed':      failed,
        'success_pct': round(100 * (success + cached) / max(total, 1), 2),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description='Download full Incidents1M corpus for Paper 2 BYOL pretraining'
    )
    parser.add_argument('--raw-dir', default='data/incidents1m/raw',
                        help='Directory containing the four Incidents1M JSONs')
    parser.add_argument('--out-dir', default='data/incidents1m/all',
                        help='Output dir (suggest D:/incidents1m_all on Windows)')
    parser.add_argument('--p1-4class-index',
                        default='data/incidents1m/4class/index.json',
                        help='Paper 1 4-class index — URLs already downloaded there are skipped')
    parser.add_argument('--skip-existing-from-4class', action='store_true',
                        help='Dedupe against Paper 1 4-class index (default: include them)')
    parser.add_argument('--workers',     type=int, default=16)
    parser.add_argument('--timeout',     type=int, default=15)
    parser.add_argument('--max-images',  type=int, default=None,
                        help='Cap total images to download (useful for testing)')
    parser.add_argument('--dry-run',     action='store_true',
                        help='Build index only — skip download')
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Pre-seed seen URLs ────────────────────────────────────────────────
    seen_urls: set[str] = set()
    if args.skip_existing_from_4class:
        seen_urls = load_existing_url_set(Path(args.p1_4class_index))
        logger.info(f'Pre-seeding seen-URLs with Paper 1 4-class set: {len(seen_urls):,} URLs')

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
            raw_dir / 'multi_label_train.json',
            raw_dir / 'multi_label_val.json',
        ]
        index = build_index(json_files, args.max_images, seen_urls)
        logger.info(f'Index built: {len(index):,} entries')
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
    logger.info(f'Images in: {out_dir}/images/{{00..ff}}/')
    logger.info('Next: python scripts/pretrain_byol.py')


if __name__ == '__main__':
    main()
