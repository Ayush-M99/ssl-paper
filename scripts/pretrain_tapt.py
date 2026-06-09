"""
Task-Adaptive Pretraining (TAPT) for DistilBERT on the crisis tweet corpus.

Continues MLM pretraining from distilbert-base-uncased on the combined crisis
corpus (CrisisMMD + ACL_ICWSM + ISCRAM 2013), yielding a domain-specialized
text encoder that reduces reliance on general-domain web priors.

The resulting checkpoint is a HuggingFace-format directory that can be loaded
with DistilBertModel.from_pretrained() and plugged into train_fusion_model.py
via --text-encoder-ckpt.

Usage:
    python scripts/pretrain_tapt.py
    python scripts/pretrain_tapt.py --corpus data/text_ssl/crisis_corpus.txt
    python scripts/pretrain_tapt.py --epochs 3 --output models/domain/distilbert_crisis_tapt
"""

import argparse
import logging
import math
import os
from pathlib import Path

logging.basicConfig(
    format='%(asctime)s %(levelname)s %(message)s',
    datefmt='%H:%M:%S',
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description='TAPT: continued MLM on crisis tweets')
    parser.add_argument('--corpus', default='data/text_ssl/crisis_corpus.txt',
                        help='Path to plain-text corpus (one tweet per line)')
    parser.add_argument('--output', default='models/domain/distilbert_crisis_tapt',
                        help='Output directory (HuggingFace format)')
    parser.add_argument('--base-model', default='distilbert-base-uncased',
                        help='HuggingFace model to continue pretraining from')
    parser.add_argument('--epochs', type=int, default=5,
                        help='Number of MLM training epochs')
    parser.add_argument('--lr', type=float, default=5e-5,
                        help='Learning rate')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Per-device training batch size')
    parser.add_argument('--max-length', type=int, default=128,
                        help='Maximum token length')
    parser.add_argument('--mlm-prob', type=float, default=0.15,
                        help='MLM masking probability')
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--warmup-ratio', type=float, default=0.1)
    parser.add_argument('--val-split', type=float, default=0.05,
                        help='Fraction of corpus to hold out for validation perplexity')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    # ── Imports (deferred so help text works without torch) ───────────────
    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForMaskedLM,
        DataCollatorForLanguageModeling,
        TrainingArguments,
        Trainer,
    )
    from datasets import Dataset

    torch.manual_seed(args.seed)

    corpus_path = Path(args.corpus)
    if not corpus_path.exists():
        logger.error(f'Corpus file not found: {corpus_path}')
        logger.error('Run: python scripts/build_text_ssl_corpus.py first')
        raise SystemExit(1)

    # ── Load corpus ───────────────────────────────────────────────────────
    logger.info(f'Loading corpus from {corpus_path} ...')
    with open(corpus_path, encoding='utf-8') as f:
        lines = [l.strip() for l in f if l.strip()]
    logger.info(f'  {len(lines):,} tweets loaded')

    # Train/val split
    val_n = max(1, int(len(lines) * args.val_split))
    import random; random.seed(args.seed)
    random.shuffle(lines)
    val_lines, train_lines = lines[:val_n], lines[val_n:]
    logger.info(f'  Train: {len(train_lines):,}  Val: {val_n:,}')

    # ── Tokenizer & model ─────────────────────────────────────────────────
    logger.info(f'Loading tokenizer/model: {args.base_model}')
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForMaskedLM.from_pretrained(args.base_model)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info(f'  Model parameters: {n_params:.1f}M')

    # ── Tokenize ──────────────────────────────────────────────────────────
    def tokenize(batch):
        return tokenizer(
            batch['text'],
            truncation=True,
            max_length=args.max_length,
            padding='max_length',
        )

    train_ds = Dataset.from_dict({'text': train_lines}).map(
        tokenize, batched=True, remove_columns=['text'],
        desc='Tokenizing train',
    )
    val_ds = Dataset.from_dict({'text': val_lines}).map(
        tokenize, batched=True, remove_columns=['text'],
        desc='Tokenizing val',
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=args.mlm_prob,
    )

    # ── Training args ─────────────────────────────────────────────────────
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_steps = math.ceil(len(train_ds) / args.batch_size) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    use_fp16 = torch.cuda.is_available()
    device_name = 'GPU (fp16)' if use_fp16 else 'CPU (fp32)'
    logger.info(f'Training on {device_name}  |  {total_steps} total steps  |  {warmup_steps} warmup')

    training_args = TrainingArguments(
        output_dir=str(out_dir / 'checkpoints'),
        overwrite_output_dir=True,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=warmup_steps,
        lr_scheduler_type='cosine',
        evaluation_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='eval_loss',
        greater_is_better=False,
        fp16=use_fp16,
        logging_steps=50,
        report_to='none',
        seed=args.seed,
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    # ── Baseline perplexity ───────────────────────────────────────────────
    logger.info('Computing baseline (pre-TAPT) eval loss ...')
    baseline = trainer.evaluate()
    baseline_ppl = math.exp(baseline['eval_loss'])
    logger.info(f'  Baseline perplexity: {baseline_ppl:.2f}')

    # ── Train ─────────────────────────────────────────────────────────────
    logger.info('Starting TAPT ...')
    trainer.train()

    # ── Final perplexity ──────────────────────────────────────────────────
    final = trainer.evaluate()
    final_ppl = math.exp(final['eval_loss'])
    logger.info(f'  Baseline PPL : {baseline_ppl:.2f}')
    logger.info(f'  Final PPL    : {final_ppl:.2f}')
    logger.info(f'  Improvement  : {100 * (1 - final_ppl / baseline_ppl):.1f}%')

    # ── Save final model as HuggingFace directory ─────────────────────────
    logger.info(f'Saving TAPT model to {out_dir} ...')
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    logger.info('Done.')
    logger.info(f'Load with: DistilBertModel.from_pretrained("{out_dir}")')
    logger.info('Next: python scripts/train_text_classifier.py --config config/config_v2.yaml')


if __name__ == '__main__':
    main()
