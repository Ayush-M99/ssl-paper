"""
Five-variant fusion ablation driver (Paper 2, Phase C).

Sequentially trains and saves five fusion variants on the same v2 splits,
each with a different combination of pretrained encoders:

    V0: DistilBERT base + ImageNet EfficientNet      (control)
    V1: TAPT + Incidents1M-supervised                 (Paper 1 anchor)
    V2: DistilBERT base + BYOL                        (image-SSL only)
    V3: TAPT + BYOL                                   (both unimodal SSL)
    V4: Crisis-CLIP both towers                       (full joint SSL)

Each variant produces a directory under {ABLATION.OUTPUT_ROOT}/{name}/
containing the trained weights, fusion config, and standard eval JSON.

After this script, run:
    scripts/evaluate_hard_split.py     (per variant)
    scripts/evaluate_acl_icwsm.py      (per variant)
    scripts/evaluate_joplin_tornado.py (per variant)
    scripts/eval_wildfire_stress.py    (per variant)
    scripts/aggregate_ablation_results.py

Usage:
    python scripts/run_5variant_ablation.py --config config/config_v2_ssl.yaml
    python scripts/run_5variant_ablation.py --only V3 V4   # subset
    python scripts/run_5variant_ablation.py --skip-existing
"""

import argparse
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

logging.basicConfig(
    format='%(asctime)s %(levelname)s %(message)s',
    datefmt='%H:%M:%S',
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def _run_one_variant(variant: dict, config_path: Path, output_root: Path,
                     base_save_subpath: str, dry_run: bool) -> dict:
    """Train a single fusion variant and return its result summary."""
    name = variant['name']
    logger.info('=' * 70)
    logger.info(f"[Variant {name}] {variant['description']}")
    logger.info('=' * 70)

    out_dir = output_root / name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Construct overrides config — copy original and patch ckpt + save paths
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    cfg['FUSION_MODEL']['TEXT_ENCODER_CKPT']  = variant.get('text_ckpt')
    cfg['FUSION_MODEL']['IMAGE_ENCODER_CKPT'] = variant.get('image_ckpt')
    cfg['FUSION_MODEL']['CRISIS_CLIP_CKPT']   = variant.get('clip_ckpt')

    # Per-variant save paths so trained weights don't overwrite each other
    cfg['FUSION_MODEL']['SAVE_SUBPATH'] = f'ablation_v2_ssl/{name}/fusion'
    cfg['FUSION_MODEL']['EVAL_RESULTS_PATH'] = str(
        output_root / name / 'standard_eval.json'
    )

    variant_cfg_path = out_dir / 'config.yaml'
    with open(variant_cfg_path, 'w') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    # Build the train command
    cmd = [
        sys.executable, 'scripts/train_fusion_model.py',
        '--config', str(variant_cfg_path),
    ]
    logger.info(f'  cmd: {" ".join(cmd)}')

    if dry_run:
        logger.info('  (dry run — skipping execution)')
        return {'name': name, 'status': 'dry_run', 'config_path': str(variant_cfg_path)}

    t0 = time.time()
    proc = subprocess.run(cmd, check=False)
    duration = time.time() - t0

    return {
        'name':         name,
        'status':       'ok' if proc.returncode == 0 else 'failed',
        'returncode':   proc.returncode,
        'duration_min': round(duration / 60, 2),
        'config_path':  str(variant_cfg_path),
        'eval_path':    cfg['FUSION_MODEL']['EVAL_RESULTS_PATH'],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Run 5-variant fusion ablation')
    parser.add_argument('--config', default='config/config_v2_ssl.yaml')
    parser.add_argument('--only', nargs='*', default=None,
                        help='Only run these variants (e.g. --only V3 V4)')
    parser.add_argument('--skip-existing', action='store_true',
                        help='Skip variants whose eval JSON already exists')
    parser.add_argument('--dry-run', action='store_true',
                        help='Print commands without executing')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    abl_cfg = cfg.get('ABLATION', {})
    output_root = Path(abl_cfg.get('OUTPUT_ROOT', 'models/ablation_v2_ssl'))
    output_root.mkdir(parents=True, exist_ok=True)

    variants = abl_cfg.get('VARIANTS', [])
    if args.only:
        keep = set(args.only)
        variants = [v for v in variants if v['name'] in keep]

    logger.info(f'Running {len(variants)} variant(s):')
    for v in variants:
        logger.info(f'  {v["name"]}: {v["description"]}')

    summary = []
    for v in variants:
        eval_path = output_root / v['name'] / 'standard_eval.json'
        if args.skip_existing and eval_path.exists():
            logger.info(f"[Variant {v['name']}] skipped (eval exists at {eval_path})")
            summary.append({'name': v['name'], 'status': 'skipped'})
            continue
        result = _run_one_variant(v, Path(args.config), output_root,
                                   cfg['FUSION_MODEL']['SAVE_SUBPATH'],
                                   args.dry_run)
        summary.append(result)

    # Save summary
    import json
    out = output_root / 'ablation_run_summary.json'
    with open(out, 'w') as f:
        json.dump(summary, f, indent=2)
    logger.info(f'Run summary saved: {out}')

    logger.info('Next steps for each variant:')
    logger.info('  python scripts/evaluate_hard_split.py     --config <variant config>')
    logger.info('  python scripts/evaluate_acl_icwsm.py      --config <variant config>')
    logger.info('  python scripts/evaluate_joplin_tornado.py --config <variant config>')
    logger.info('  python scripts/eval_wildfire_stress.py    --config <variant config>')
    logger.info('Then: python scripts/aggregate_ablation_results.py')


if __name__ == '__main__':
    main()
