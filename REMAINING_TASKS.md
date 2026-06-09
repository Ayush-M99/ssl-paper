# Remaining Tasks — MultiDisasterNet

All code is written. Everything below is **compute you run** or **writing you fill in**.
The two papers share some checkpoints — Paper 1 outputs feed directly into Paper 2.

---

# PAPER 1 — IJISCRAM / ISCRAM
> Target: short conference paper (~8 pages, IEEEtran conference format)
> File: `trial2.tex` (already scaffolded)

---

## STEP 1 — Wait for current download to finish

`ingest_incidents1m.py` is already running. Let it complete.
- Currently at ~234K / 290K URLs, ~141 min remaining
- Expected output: ~128–132K images in `data/incidents1m/4class/images/`

---

## STEP 2 — Build text corpus + run TAPT

Run these two back-to-back after the download finishes:

```bash
python scripts/build_text_ssl_corpus.py --config config/config_v2.yaml
```
- Output: `data/text_ssl/crisis_corpus.txt` (~40K crisis tweets)

```bash
python scripts/pretrain_tapt.py --config config/config_v2.yaml
```
- Output: `models/domain/distilbert_crisis_tapt/`
- Time: ~1–2 h on GPU
- **This checkpoint is also used by Paper 2 — run it once, reuse everywhere**

---

## STEP 3 — Fine-tune EfficientNet on Incidents1M 4-class

```bash
python scripts/finetune_image_incidents1m.py --config config/config_v2.yaml
```
- Requires: ~128K images from Step 1 to be on disk
- Output: `models/domain/efficientnet_b0_incidents1m_4class.pt`
- Time: ~2–4 h on GPU
- **This checkpoint is also used by Paper 2 V1 — run it once, reuse**

---

## STEP 4 — Train the fusion model (Paper 1 headline result)

```bash
python scripts/train_fusion_model.py --config config/config_v2.yaml
```
- Uses: TAPT text encoder + Incidents1M image encoder from Steps 2–3
- Output: `models/trained/fusion_classifier_v2/`
- Output: `models/fusion_evaluation_results.json` (standard test accuracy)
- Time: ~1–2 h on GPU

---

## STEP 5 — Run Paper 1 evaluations

```bash
# Hard-split: measures event-label bias and image branch contribution
python scripts/evaluate_hard_split.py --config config/config_v2.yaml

# Cross-event: Nepal Earthquake 2015 + Queensland Floods 2013
python scripts/evaluate_acl_icwsm.py --config config/config_v2.yaml

# Cross-event: Joplin 2011 tornado (held-out 20% of ISCRAM 2013)
python scripts/evaluate_joplin_tornado.py --config config/config_v2.yaml
```

Each script saves a JSON to `models/`. Collect those numbers for the paper.

---

## STEP 6 — Finish Paper 1 (`trial2.tex`)

The paper is **structurally complete**. All 4-class baseline results are filled in with real numbers.
Only two placeholders remain — fill them after running Steps 4–5 with the 5-class V1 model:

| Placeholder | Location | What to fill |
|---|---|---|
| V1 model accuracy/F1 | Table `tab:results`, V1 row | Run `train_fusion_model.py --config config/config_v2.yaml` |
| Joplin tornado accuracy | Table `tab:crossevent`, Joplin row | Run `evaluate_joplin_tornado.py` |
| TAPT perplexity delta | Table `tab:tapt_ablation` | Run `pretrain_tapt.py`; log reports baseline + final perplexity |
| V1 hard-split accuracy | Table `tab:tapt_ablation` | Run `evaluate_hard_split.py --config config/config_v2.yaml` |

**Paper 1 is complete when:** The 4 pending rows above are filled and the PDF compiles cleanly.

---
---

# PAPER 2 — IEEE TKDE
> Target: full journal paper (20–25 pages, IEEEtran journal format)
> File: `paper_v2_ssl.tex` (scaffolded, all `[TODO]` markers to fill)
> **Prerequisite: Paper 1 Steps 2 and 3 must be complete first**
> (TAPT checkpoint and Incidents1M-supervised checkpoint are reused)

---

## STEP A — Download full Incidents1M corpus (for BYOL)

Start this as soon as the Paper 1 download finishes — point it at `D:\` to avoid
filling your main drive.

```bash
python scripts/ingest_incidents1m_full.py \
  --out-dir D:/incidents1m_all \
  --workers 32 \
  --max-images 1000000
```
- Output: `D:/incidents1m_all/images/{shard}/{sha8}.jpg`
- Expected: ~700K–1M images (55–60% URL success rate is normal)
- Time: several hours; can run overnight
- **Gate: ≥ 700K images on disk before starting BYOL**

---

## STEP B — Pretrain BYOL on full Incidents1M

```bash
python scripts/pretrain_byol.py \
  --config config/config_v2_ssl.yaml \
  --images-dir D:/incidents1m_all/images \
  --epochs 100
```
- Output: `models/ssl/byol_efficientnet_b0.pt` (backbone only — drop-in ready)
- Output: `models/ssl/byol_full_state.pt` (full resumable checkpoint)
- Time: 12–24 h on a single GPU
- Tip: run `--epochs 20` first as a quick smoke test to confirm it trains

```bash
# Gate check: BYOL probe must beat ImageNet baseline by ≥ 3 points
python scripts/eval_byol_probe.py --config config/config_v2_ssl.yaml
```
- Output: `models/ssl/byol_probe_results.json`
- Fill into paper: Table 2 (Linear Probe Accuracy)

---

## STEP C — Pretrain Crisis-CLIP

Requires: BYOL checkpoint (Step B) + TAPT checkpoint (Paper 1 Step 2)

```bash
python scripts/pretrain_crisis_clip.py --config config/config_v2_ssl.yaml
```
- Output: `models/ssl/crisis_clip.pt`
- Time: 2–4 h on GPU

```bash
# Gate check: t2i R@5 must be ≥ 40%
python scripts/eval_retrieval.py --config config/config_v2_ssl.yaml
```
- Output: `models/ssl/retrieval_results.json`
- Fill into paper: Table 3 (Crisis-CLIP Retrieval)

---

## STEP D — Train all 5 fusion variants (ablation)

Requires: all checkpoints from Paper 1 Steps 2–3 + Paper 2 Steps B–C

```bash
python scripts/run_5variant_ablation.py --config config/config_v2_ssl.yaml
```
- Trains V0, V1, V2, V3, V4 sequentially
- Output: `models/ablation_v2_ssl/{V0..V4}/` — weights + standard eval JSON per variant
- Time: ~1–3 h per variant × 5 = 5–15 h total
- Resume anytime with `--skip-existing`

---

## STEP E — Evaluate all 5 variants

Run this single loop (copy-paste into bash):

```bash
for V in V0 V1 V2 V3 V4; do
  CFG="models/ablation_v2_ssl/$V/config.yaml"

  python scripts/evaluate_hard_split.py \
    --config $CFG --output models/ablation_v2_ssl/$V/hard_split.json

  python scripts/evaluate_acl_icwsm.py --config $CFG
  mv models/acl_icwsm_evaluation_results.json \
     models/ablation_v2_ssl/$V/acl_icwsm.json

  python scripts/evaluate_joplin_tornado.py \
    --config $CFG --output models/ablation_v2_ssl/$V/joplin_tornado.json

  python scripts/eval_wildfire_stress.py \
    --config $CFG --output models/ablation_v2_ssl/$V/wildfire_stress.json
done
```

---

## STEP F — Aggregate into paper tables

```bash
python scripts/aggregate_ablation_results.py --config config/config_v2_ssl.yaml
```
- Output: `models/ablation_v2_ssl/ablation_table.md` — paste directly into paper
- Output: `models/ablation_v2_ssl/ablation_table.csv` — for Excel / LaTeX
- Output: `models/ablation_v2_ssl/ablation_full.json`

---

## STEP G — Write Paper 2 (`paper_v2_ssl.tex`)

Fill every `[TODO]` placeholder. Most are in the Results and Discussion sections:

| Section | What to fill |
|---|---|
| Abstract | V3/V4 hard-split %; BYOL probe delta; t2i R@5 |
| Results → BYOL Probe | Table 2 — 3 encoder rows × 2 eval sets |
| Results → Retrieval | Table 3 — t2i and i2t R@1/5/10 |
| Results → Ablation | Table 4 — 5 variants × 5 protocols (from ablation_table.md) |
| Results → subtexts | 2–3 sentences per protocol interpreting numbers |
| Discussion §7.1 | V2−V0 / V3−V2 / V4−V3 gap analysis (which stage helps most?) |
| Discussion §7.2 | Joint vs. unimodal SSL comparison |
| Discussion §7.3 | Wildfire visual stress interpretation |
| Discussion §7.4 | Failure analysis from confusion matrices |
| Limitations §8 | Verify compute note; add ViT comment if tested |
| Conclusion §9 | Fill X pp BYOL improvement; X% t2i R@5; headline sentence |
| Hardware/Runtime §5.3 | GPU model, training times for each phase |

**Additional writing needed (no numbers required, do this now):**
- [ ] Find one 2022–2024 multimodal crisis paper for external baseline comparison
      (search IEEE Xplore: "multimodal disaster classification 2023")
      → add their number to Table 5 (`tab:sota_comparison`)
- [ ] Verify all `[VERIFY]` entries in `references.bib` have correct venues/pages

**Paper 2 is complete when:** All `[TODO]` markers are gone, `references.bib`
compiles without warnings, and page count is 20–25 pages.

---
---

# DEPENDENCY DIAGRAM

```
[Paper 1 Step 1] ingest_incidents1m (4-class)  <-- RUNNING NOW
        |
        v
[Paper 1 Step 2] TAPT DistilBERT  ─────────────────────────────────┐
        |                                                            |
        v                                                            |
[Paper 1 Step 3] finetune EfficientNet (Incidents1M 4-class)        |
        |                                                            |
        v                                                            |
[Paper 1 Step 4] train_fusion_model (V1 anchor / headline)          |
        |                                                            |
        v                                                            |
[Paper 1 Step 5] evaluate hard-split + ACL + Joplin                 |
        |                                                            |
        v                                                            |
[Paper 1 Step 6] WRITE trial2.tex                                   |
                                                                     |
[Paper 2 Step A] ingest_incidents1m_full (can start after P1 Step 1 finishes)
        |
        v
[Paper 2 Step B] pretrain BYOL  <────────────────────────────────────┘
        |                         (also needs TAPT from P1 Step 2)
        v
[Paper 2 Step C] pretrain Crisis-CLIP
        |
        v
[Paper 2 Step D] run_5variant_ablation (V0–V4)
        |
        v
[Paper 2 Step E] evaluate all variants (5 protocols)
        |
        v
[Paper 2 Step F] aggregate_ablation_results
        |
        v
[Paper 2 Step G] WRITE paper_v2_ssl.tex
```

---

# CURRENT STATUS

| Task | Status |
|---|---|
| `ingest_incidents1m.py` (4-class, Paper 1) | **DONE** when download finishes |
| All scripts and configs | **VERIFIED CLEAN** — code audit passed all 19 files |
| `trial2.tex` (Paper 1) | **~95% COMPLETE** — 4 pending rows need V1 GPU run (TAPT→Incidents1M→fusion) |
| `paper_v2_ssl.tex` (Paper 2) | **STRUCTURE COMPLETE** — all non-number writing done; §5.3 hardware filled; CAMM external baseline wired in (F1=0.8408); results tables need GPU numbers |
| `references.bib` | **CLEAN** — all `[VERIFY]` entries resolved; CAMM bib entry added; no placeholder entries remain |

## What YOU need to run (in order):

### Paper 1 jobs (after 4-class download finishes):
1. `python scripts/build_text_ssl_corpus.py --config config/config_v2.yaml`
2. `python scripts/pretrain_tapt.py --config config/config_v2.yaml` (~1-2h GPU)
3. `python scripts/integrate_text_corpora.py --config config/config_v2.yaml`
4. `python scripts/finetune_image_incidents1m.py --config config/config_v2.yaml` (~2-4h GPU)
5. `python scripts/train_fusion_model.py --config config/config_v2.yaml` (~1-2h GPU)
6. `python scripts/evaluate_hard_split.py --config config/config_v2.yaml`
7. `python scripts/evaluate_acl_icwsm.py --config config/config_v2.yaml`
8. `python scripts/evaluate_joplin_tornado.py --config config/config_v2.yaml`

Then fill 4 rows in `trial2.tex` (Table `tab:results` V1 row, Table `tab:crossevent` Joplin row, Table `tab:tapt_ablation` TAPT perplexity + V1 hard-split rows).

### Paper 2 jobs (after Paper 1 steps 1-4 complete):
See Steps A–F in the paper sections above.
All results → `paper_v2_ssl.tex` [TODO] markers in Results/Discussion/Conclusion sections.
