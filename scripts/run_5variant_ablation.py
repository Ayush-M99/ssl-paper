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


def _variant_run_dir(output_root: Path, name: str, seed: int,
                     multi_seed: bool) -> Path:
    """Where a single (variant, seed) run lives.

    Single-seed runs keep the legacy flat layout ({root}/{name}/) so the
    existing eval loop in RUNBOOK still resolves. Multi-seed runs nest under
    a per-seed subdir ({root}/{name}/seed{seed}/).
    """
    if multi_seed:
        return output_root / name / f'seed{seed}'
    return output_root / name


def _run_one(variant: dict, config_path: Path, output_root: Path,
             seed: int, multi_seed: bool, dry_run: bool) -> dict:
    """Train a single (variant, seed) run and return its result summary."""
    name = variant['name']
    out_dir = _variant_run_dir(output_root, name, seed, multi_seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info('=' * 70)
    logger.info(f"[Variant {name} | seed {seed}] {variant['description']}")
    logger.info('=' * 70)

    # Construct overrides config — copy original and patch ckpt + save paths
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    cfg['FUSION_MODEL']['TEXT_ENCODER_CKPT']  = variant.get('text_ckpt')
    cfg['FUSION_MODEL']['IMAGE_ENCODER_CKPT'] = variant.get('image_ckpt')
    cfg['FUSION_MODEL']['CRISIS_CLIP_CKPT']   = variant.get('clip_ckpt')

    # Per-run save paths so trained weights / evals don't overwrite each other.
    rel = f'{name}/seed{seed}' if multi_seed else name
    cfg['FUSION_MODEL']['SAVE_SUBPATH'] = f'ablation_v2_ssl/{rel}/fusion'
    cfg['FUSION_MODEL']['EVAL_RESULTS_PATH'] = str(out_dir / 'standard_eval.json')
    # Record the seed inside the config too (so eval scripts reading this
    # config remain reproducible).
    cfg.setdefault('SPLITS', {})['RANDOM_SEED'] = seed

    variant_cfg_path = out_dir / 'config.yaml'
    with open(variant_cfg_path, 'w') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    cmd = [
        sys.executable, 'scripts/train_fusion_model.py',
        '--config', str(variant_cfg_path),
        '--seed', str(seed),
    ]
    logger.info(f'  cmd: {" ".join(cmd)}')

    if dry_run:
        logger.info('  (dry run — skipping execution)')
        return {'name': name, 'seed': seed, 'status': 'dry_run',
                'config_path': str(variant_cfg_path)}

    t0 = time.time()
    proc = subprocess.run(cmd, check=False)
    duration = time.time() - t0

    return {
        'name':         name,
        'seed':         seed,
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
    parser.add_argument('--seeds', nargs='*', type=int, default=None,
                        help='Seeds to run each variant with (default: ABLATION.SEEDS '
                             'from config, else [42]). Multi-seed nests runs under '
                             '{root}/{variant}/seed{seed}/.')
    parser.add_argument('--skip-existing', action='store_true',
                        help='Skip runs whose standard_eval.json already exists')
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

    seeds = args.seeds if args.seeds else abl_cfg.get('SEEDS', [42])
    multi_seed = len(seeds) > 1

    logger.info(f'Running {len(variants)} variant(s) x {len(seeds)} seed(s) '
                f'= {len(variants) * len(seeds)} run(s):')
    for v in variants:
        logger.info(f'  {v["name"]}: {v["description"]}')
    logger.info(f'  seeds: {seeds}  (multi_seed layout: {multi_seed})')

    summary = []
    for v in variants:
        for seed in seeds:
            run_dir = _variant_run_dir(output_root, v['name'], seed, multi_seed)
            eval_path = run_dir / 'standard_eval.json'
            if args.skip_existing and eval_path.exists():
                logger.info(f"[{v['name']} | seed {seed}] skipped (eval exists)")
                summary.append({'name': v['name'], 'seed': seed, 'status': 'skipped'})
                continue
            result = _run_one(v, Path(args.config), output_root,
                              seed, multi_seed, args.dry_run)
            summary.append(result)

    # Save summary
    import json
    out = output_root / 'ablation_run_summary.json'
    with open(out, 'w') as f:
        json.dump(summary, f, indent=2)
    logger.info(f'Run summary saved: {out}')

    logger.info('Next steps: run the per-run eval loop (see RUNBOOK.md), then:')
    logger.info('  python scripts/aggregate_ablation_results.py --config ' + args.config)


if __name__ == '__main__':
    main()
