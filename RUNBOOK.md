# RUNBOOK — Full Training & Journal-Grade Results

Turnkey, copy-paste pipeline for **Paper 1** (conference) and **Paper 2** (TKDE journal).
All code is fixed, OOM-safe for your 8 GB RTX 4070, and Windows-tested. You run the GPU
jobs; then send me the JSON/PNG outputs listed in **§6** and I fill the final paper numbers.

> **Decisions baked in:** BYOL trains on the **160K Incidents1M 4-class images already on disk**
> (no download). Fusion ablation runs **3 seeds (42/123/456)** for mean±std + significance.
> Batch sizes are set for 8 GB (BYOL 96, CLIP 128, fusion 16).

Use **PowerShell**, working dir `c:\Users\Lenovo\Documents\Projects\DM_Lab\Code`.
Run long jobs with the VS Code terminal (or `Start-Process`) so they survive editor restarts.
Every stage has a **smoke test** — run it first; if it trains for a few minutes without error, launch the full job.

---

## 0 — One-time setup (5 min, runnable now)

```powershell
py -3.13 -m pip install -r requirements_extra.txt   # umap-learn, thop (optional)

# These need NO training and confirm your data is wired correctly:
py -3.13 scripts/dataset_statistics.py   --config config/config_v2_ssl.yaml
py -3.13 scripts/benchmark_efficiency.py --config config/config_v2_ssl.yaml
```
Expected: `results/dataset_stats.json` (33,234 labeled samples; 160,122 images) and
`results/efficiency.json` (≈71.4M params, ≈5.7 ms/sample @ bs16). **Already verified working.**

---

## 1 — PAPER 1 pipeline (~6–12 h GPU)

Produces the four pending numbers in `trial2.tex` and the shared checkpoints Paper 2 reuses.

```powershell
# 1a. Text corpus + TAPT  (~1-2 h)   -> models/domain/distilbert_crisis_tapt/
py -3.13 scripts/build_text_ssl_corpus.py --config config/config_v2.yaml
py -3.13 scripts/pretrain_tapt.py         --config config/config_v2.yaml
#   NOTE the baseline + final perplexity it prints -> trial2.tex tab:tapt_ablation

# 1b. Build 5-class splits + cross-event test sets (fast, CPU)
py -3.13 scripts/integrate_text_corpora.py --config config/config_v2.yaml

# 1c. Incidents1M EfficientNet finetune  (~2-4 h)
#     SMOKE: append  --epochs 1  first.
py -3.13 scripts/finetune_image_incidents1m.py --config config/config_v2.yaml

# 1d. Fusion V1 (Paper 1 headline)  (~1-2 h)  -> models/trained/fusion_classifier_v2/
py -3.13 scripts/train_fusion_model.py --config config/config_v2.yaml

# 1e. Paper 1 evaluations
py -3.13 scripts/evaluate_hard_split.py     --config config/config_v2.yaml
py -3.13 scripts/evaluate_acl_icwsm.py      --config config/config_v2.yaml
py -3.13 scripts/evaluate_joplin_tornado.py --config config/config_v2.yaml
```
**Paper 1 numbers to send me:** fusion standard acc/F1 (`models/fusion_evaluation_results_v2.json`),
hard-split acc, Joplin acc, TAPT perplexity delta (from the 1a log).

---

## 2 — PAPER 2: BYOL + Crisis-CLIP (~12–20 h GPU)

```powershell
# 2a. BYOL on the 160K 4-class subset.
#     SMOKE FIRST (≈30-60 min):
py -3.13 scripts/pretrain_byol.py --images-dir data/incidents1m/4class/images `
    --batch-size 96 --epochs 5 --max-images 20000
#     FULL RUN (8-14 h):
py -3.13 scripts/pretrain_byol.py --images-dir data/incidents1m/4class/images `
    --batch-size 96 --epochs 100
#     -> models/ssl/byol_efficientnet_b0.pt   (+ logs/byol_loss.csv)
#     If you OOM: drop --batch-size to 64.

# 2b. BYOL gate (linear probe; must beat ImageNet by ≥3 pts)
py -3.13 scripts/eval_byol_probe.py --byol-ckpt models/ssl/byol_efficientnet_b0.pt
#     -> models/ssl/byol_probe_results.json

# 2c. Crisis-CLIP (needs BYOL + TAPT)  (~2-4 h)
py -3.13 scripts/pretrain_crisis_clip.py --config config/config_v2_ssl.yaml
#     -> models/ssl/crisis_clip.pt   (+ logs/crisis_clip_loss.csv)

# 2d. Retrieval gate (t2i R@5 ≥ 40%)
py -3.13 scripts/eval_retrieval.py --ckpt models/ssl/crisis_clip.pt `
    --output models/ssl/retrieval_results.json
```

---

## 3 — PAPER 2: 5-variant × 3-seed ablation (~15–30 h GPU)

```powershell
# SMOKE FIRST: one variant, one seed (~1-2 h) — confirms the whole chain.
py -3.13 scripts/run_5variant_ablation.py --config config/config_v2_ssl.yaml --only V0 --seeds 42

# FULL: 5 variants x 3 seeds = 15 runs. Resume-safe with --skip-existing.
py -3.13 scripts/run_5variant_ablation.py --config config/config_v2_ssl.yaml --seeds 42 123 456
#   -> models/ablation_v2_ssl/{V0..V4}/seed{42,123,456}/{fusion, standard_eval.json, config.yaml}
```

Per-(variant, seed) evaluation — run this loop (PowerShell):
```powershell
foreach ($V in 'V0','V1','V2','V3','V4') {
  foreach ($S in 'seed42','seed123','seed456') {
    $D = "models/ablation_v2_ssl/$V/$S"
    py -3.13 scripts/evaluate_hard_split.py     --config "$D/config.yaml" --output "$D/hard_split.json"
    py -3.13 scripts/evaluate_acl_icwsm.py      --config "$D/config.yaml"
    Move-Item -Force models/acl_icwsm_evaluation_results.json "$D/acl_icwsm.json"
    py -3.13 scripts/evaluate_joplin_tornado.py --config "$D/config.yaml" --output "$D/joplin_tornado.json"
    py -3.13 scripts/eval_wildfire_stress.py    --config "$D/config.yaml" --output "$D/wildfire_stress.json"
  }
}
```

Aggregate into mean±std tables + paired t-tests:
```powershell
py -3.13 scripts/aggregate_ablation_results.py --config config/config_v2_ssl.yaml
#   -> models/ablation_v2_ssl/ablation_table.md / .csv / ablation_full.json / significance_tests.json
```

---

## 4 — Figures & sensitivity (~2–4 h GPU + minutes)

```powershell
# Confusion matrices (reads eval JSONs from §3)
py -3.13 scripts/plot_confusion_matrices.py --config config/config_v2_ssl.yaml

# Embedding t-SNE/UMAP for V0 vs V3 vs V4 (one seed dir each)
py -3.13 scripts/extract_embeddings.py --label V0 --config models/ablation_v2_ssl/V0/seed42/config.yaml
py -3.13 scripts/extract_embeddings.py --label V3 --config models/ablation_v2_ssl/V3/seed42/config.yaml
py -3.13 scripts/extract_embeddings.py --label V4 --config models/ablation_v2_ssl/V4/seed42/config.yaml
py -3.13 scripts/plot_embeddings.py --labels V0 V3 V4

# Training-convergence curves
py -3.13 scripts/plot_training_curves.py `
    --fusion-eval models/ablation_v2_ssl/V3/seed42/standard_eval.json --fusion-label V3

# Hyperparameter sensitivity (short runs; ~2-4 h total)
py -3.13 scripts/run_sensitivity.py        # add --dry-run to preview the commands
```
All figures land in `results/figures/`.

---

## 5 — Dependency order (what needs what)

```
TAPT ─┐
      ├─► Crisis-CLIP ─► (V4)
BYOL ─┘                      ┌─► 5-variant ablation ─► per-seed evals ─► aggregate ─► figures
Incidents1M-EffNet ──► (V1) ─┘
(TAPT + BYOL feed V3; BYOL alone feeds V2; base models feed V0)
```
Minimum to populate Paper 2's main table: TAPT, Incidents1M-EffNet, BYOL, then §3.
Crisis-CLIP/retrieval (V4) and §4 figures can follow.

---

## 6 — Send me these when done

| File | Fills |
|---|---|
| `models/ablation_v2_ssl/ablation_table.md` + `significance_tests.json` | Paper 2 Tables 4 & significance |
| `models/ssl/byol_probe_results.json` | BYOL probe table (Table 2) + abstract Δ |
| `models/ssl/retrieval_results.json` | Crisis-CLIP retrieval (Table 3) + abstract R@5 |
| `results/sensitivity.json` | Sensitivity tables (queue, τ₀) |
| `results/figures/*.png` | Confusion / t-SNE / curves figures |
| `models/fusion_evaluation_results_v2.json` + P1 eval JSONs | Paper 1 (`trial2.tex`) 4 pending rows |
| TAPT log perplexity (baseline → final) | Paper 1 `tab:tapt_ablation` |

I then paste every number into `trial2.tex` and `paper_v2_ssl.tex`, write the significance/
interpretation prose, uncomment the figure `\includegraphics`, and confirm a clean compile.

---

## 7 — Gates (sanity thresholds; note if any fail)

- BYOL probe: BYOL top-1 ≥ ImageNet + 3 pts (`byol_probe_results.json` → `gate_passed`).
- Crisis-CLIP: t2i R@5 ≥ 40% (`retrieval_results.json` → `gate_passed`).
- Headline: V3 or V4 hard-split acc ≥ V1. No-regression: V3/V4 standard acc ≥ V1 standard.
- Wildfire stress: V2/V3 wildfire F1 ≥ 0.7156.

If a gate fails, send the JSON anyway — the paper reframes honestly around what the data shows.
