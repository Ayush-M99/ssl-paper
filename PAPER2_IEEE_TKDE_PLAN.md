# Paper 2 — IEEE TKDE Submission Plan

**Working title:** "Crisis-CLIP: Self-Supervised Multimodal Alignment for Disaster Classification from Social Media"

**Target venue:** IEEE Transactions on Knowledge and Data Engineering (TKDE), Impact Factor ~8.9, Tier-1.

**Fallback ladder:** TKDE → IEEE TNNLS → ACM TIST → IEEE Access.

**Submission window target:** End of Month 7 (from project start), overlapping with IJISCRAM review.

**Expected decision:** Month 13–19 (TKDE is slow but rigorous).

---

## 1. Context & Story

This paper makes the **methodological** case that self-supervised pretraining of both modalities — combined with contrastive alignment on crisis image–text pairs — substantially increases the image branch's contribution to fusion classification under realistic deployment conditions (keyword-stripped and cross-event evaluation).

Builds on **and explicitly cites** Paper 1 (IJISCRAM) for:
- the ISCRAM-integrated text corpus,
- the TAPT-DistilBERT checkpoint,
- the 4-class supervised Incidents1M subset and its category mapping,
- the Incidents1M-adapted EfficientNet-B0 checkpoint (used as V2 baseline).

Adds three methodological pillars Paper 1 does not have:

1. **BYOL pretraining on the full ~1M unlabeled Incidents1M corpus** (vs. Paper 1's 4-class supervised subset) → disaster-specialized visual representations learned without labels.
2. **Crisis-CLIP**: contrastive alignment of TAPT-DistilBERT and BYOL-EfficientNet on CrisisMMD image–text pairs, yielding a joint embedding space.
3. **Five-variant ablation matrix** isolating the contribution of each pretraining stage (including Paper 1's supervised Incidents1M variant as a principled baseline), evaluated on standard + hard-split + cross-event + wildfire-stress + retrieval protocols.

The story TKDE editors will respond to: "A principled, reproducible knowledge-engineering pipeline for multimodal classification on heterogeneous crisis data, with unusually thorough ablation and evaluation." Fits TKDE's stated scope on data integration, multimodal learning, and applied knowledge engineering.

---

## 2. Contributions

1. **BYOL-on-full-Incidents1M disaster visual encoder.** Trained on the full ~1M unlabeled corpus (not the 4-class filtered subset used in Paper 1). Released checkpoint (`models/ssl/byol_efficientnet_b0.pt`) compatible with standard timm EfficientNet-B0 loading.
2. **Crisis-CLIP.** The first (to our knowledge) CLIP-style contrastively aligned text+image encoder trained entirely on crisis-domain data.
3. **Five-variant ablation matrix** isolating each pretraining stage's contribution — including Paper 1's supervised Incidents1M baseline as a principled anchor. Empirically identifies which pretraining stage drives the image-branch lift under hard-split evaluation.
4. **Retrieval evaluation** (text→image and image→text R@1/R@5) as a new benchmark axis for crisis multimodal systems.
5. **Expanded wildfire visual stress test** building on Paper 1's, with additional OOD evaluations on Incidents1M wildfire splits not used in Paper 1.
6. **Encoder-memorization leakage taxonomy extended** — v1 documented one leakage mode; Paper 2 adds SSL-specific leakage considerations (e.g., pretraining data overlap with downstream test).

---

## 3. Phased Plan

### Phase A — Incidents1M Full Ingestion (Weeks 1–3)

- **Reuses** `scripts/ingest_incidents1m.py` from Paper 1 (Paper 1 built the 4-class filtered version; this phase expands to the full corpus).
- **Input:** Same Incidents1M JSONs and image URL lists. Paper 1 only downloaded the 4-class-mapped subset (~80K–150K images). Paper 2 resumes and downloads the remaining ~850K–920K images.
- **Download:** resume-able, parallelized, dead-URL-tolerant. Target ≥ 80% download success overall.
- **Storage:** ~200GB at 512×512 for the full corpus. Use `D:\` drive. Paper 1's 4-class directory is kept as-is; new images land in `data/incidents1m/all/`.
- **Output:** `data/incidents1m/all/images/`, `data/incidents1m/all/index.json` (path + 43-category multi-label). Paper 1's `data/incidents1m/4class/` remains untouched.
- **Subsets used:**
  - **Full unlabeled set** (~800K+ images): BYOL pretraining (labels not used).
  - **4-class supervised subset** (from Paper 1): V2 variant baseline — no new work.
  - **Wildfire-only subset** (expanded from Paper 1): §VIII extended stress test.

### Phase B1 — BYOL Pretraining (Weeks 4–7)

- **New file:** `src/ssl/byol.py`. Implements online + target networks, EMA update, symmetrized cosine loss.
- **New script:** `scripts/pretrain_byol.py`.
- **Backbone:** `timm.create_model('efficientnet_b0', pretrained=True, num_classes=0, global_pool='avg')` — identical to fusion model, so weights are drop-in.
- **Augmentations (per BYOL paper):** RandomResizedCrop(224, scale=(0.08,1.0)), ColorJitter(0.4,0.4,0.4,0.1), RandomGrayscale(p=0.2), GaussianBlur, HorizontalFlip, Solarize.
- **Architecture:** Online = backbone + projector (MLP 1280→4096→256) + predictor (MLP 256→4096→256). Target = EMA copy (τ: 0.996 → 1.0 cosine).
- **Loss:** `L = 2 − 2·cos(predictor(online(v1)), sg(target(v2)))`, symmetrized.
- **Config:** batch 256, AdamW lr=2e-4 cosine decay, weight decay 1e-6, 100 epochs, mixed precision.
- **Checkpoint:** `models/ssl/byol_efficientnet_b0.pt`. Save only `online.backbone.state_dict()` for drop-in reuse.
- **Probe eval:** linear classifier on frozen features, 4-class Incidents1M subset + CrisisMMD image test. Gate: ≥ +3 points over ImageNet EfficientNet baseline.

### Phase B2 — TAPT checkpoint reuse (Week 7)

- Reuse `models/ssl/distilbert_crisis_tapt/` from Paper 1. No new training here — this is why the two papers share infrastructure cleanly.
- If Paper 1 is delayed, the TAPT pretraining script lives in this paper's repo too.

### Phase B3 — Crisis-CLIP Alignment (Weeks 8–10)

- **New file:** `src/ssl/clip_head.py`. Projection heads (both modalities → 256-d L2-normalized embedding). InfoNCE loss with symmetric image↔text contrastive terms.
- **New script:** `scripts/pretrain_crisis_clip.py`.
- **Towers:**
  - Image: BYOL EfficientNet-B0 from B1. Freeze for epochs 0–2; unfreeze last block for epochs 3+.
  - Text: TAPT DistilBERT from B2, [CLS] pooled.
- **Projections:** both modalities → 256-d via MLP (hidden 512).
- **Loss:** symmetric InfoNCE, temperature τ=0.07 (learnable). If batch too small (CrisisMMD pairs ≈ 18K), add MoCo-style memory queue (size 4096).
- **Config:** batch 128, AdamW lr=5e-5 cosine, 30 epochs.
- **Checkpoint:** `models/ssl/crisis_clip.pt` — both tower state_dicts + projection heads + learned τ.
- **Eval probe:** text→image and image→text R@1/R@5/R@10 on held-out CrisisMMD slice. Gate: R@5 text→image ≥ 40% (random ≈ 1% at batch 128).

### Phase C — Fusion Retraining & 5-Variant Ablation (Weeks 10–14)

- **Add CLI flags to `scripts/train_fusion_model.py`:** `--text-encoder-ckpt`, `--image-encoder-ckpt`. Load after `from_pretrained` / `timm.create_model`. All other training code unchanged — preserves v1 two-phase training contract.
- **Train 5 variants** on Paper-1's v2 text splits (or regenerate them):

| Variant | Text init | Image init | Description |
|---|---|---|---|
| V0 | DistilBERT base | ImageNet EffNet | v1 baseline, re-run on v2 splits (control) |
| V1 | **TAPT** | **Incidents1M-supervised** | Paper 1's headline fusion result (supervised-only baseline) |
| V2 | DistilBERT base | **BYOL** (full unlabeled) | image-SSL only (no text adaptation) |
| V3 | **TAPT** | **BYOL** (full unlabeled) | both unimodal SSL, no joint alignment |
| V4 | **Crisis-CLIP text** | **Crisis-CLIP image** | full joint SSL |

- **Evaluate each variant on four protocols:**
  1. Standard balanced test (Table VIII equivalent).
  2. Keyword-stripped hard eval (Table X equivalent).
  3. Cross-event on Nepal/Queensland test sets (Table XII equivalent).
  4. **New:** wildfire visual stress test on Incidents1M wildfire slice (image-only input, text = empty string).

- **Retrieval eval (V4 only):** R@1/R@5/R@10 on CrisisMMD held-out pairs, plus qualitative examples for paper.

### Phase D — Paper Writing (Weeks 15–20)

- **Template:** `paper_v2_ssl.tex`. Copy `trial2.tex` as scaffold (already IEEEtran conference; convert to IEEEtran journal via `\documentclass[journal]{IEEEtran}`).
- **Target length:** 20–25 pages (TKDE journal format).
- **Sections:**
  1. Introduction — pitch SSL as the answer to v1's identified limitations; cite Paper 1 for TAPT.
  2. Related Work — expanded (~40 refs): SSL foundations (BYOL, SimCLR, MoCo, DINO), CLIP and variants, crisis informatics, multimodal fusion.
  3. Datasets — CrisisMMD, ACL_ICWSM, ISCRAM (cite Paper 1), **Incidents1M** (new).
  4. Method §A: BYOL recipe; §B: TAPT recap (cite Paper 1); §C: Crisis-CLIP architecture + loss; §D: fusion integration.
  5. Experimental setup — formal notation table, complexity analysis (FLOPs, parameter counts, inference latency on CPU and GPU).
  6. Results — 5-variant ablation table (Table VIII-equivalent, expanded), hard-split table, cross-event table, wildfire stress table, retrieval table, qualitative image↔text retrieval examples.
  7. Discussion — which SSL stage matters most? Is joint alignment worth it over unimodal SSL? What are the failure modes?
  8. Limitations — CrisisMMD pair count bounds Crisis-CLIP; Incidents1M gated access; English-only.
  9. Conclusion.
- **Baseline competitor:** reproduce one recent (2022–2024) multimodal crisis classification paper end-to-end. Not optional — TKDE reviewers ask for it. Candidate: any recent CrisisMMD multimodal paper from a top venue; pick during Phase D week 15.

---

## 4. Critical Files

**Modify:**
- `scripts/train_fusion_model.py` — add `--text-encoder-ckpt`, `--image-encoder-ckpt`, `--crisis-clip-ckpt` flags. `FusionModel.__init__` at [train_fusion_model.py:193-223] loads ckpts after `from_pretrained` / `timm.create_model`.
- `config/config_v2_ssl.yaml` — copy `config_v2_text.yaml` (from Paper 1), add `SSL:` section with BYOL + CLIP hyperparameters, add `PATHS.INCIDENTS1M`.

**New:**
- `scripts/ingest_incidents1m.py`
- `scripts/pretrain_byol.py`
- `scripts/pretrain_crisis_clip.py`
- `scripts/eval_retrieval.py`
- `scripts/eval_wildfire_stress.py`
- `src/ssl/byol.py`
- `src/ssl/clip_head.py`
- `paper_v2_ssl.tex`

**Reuse from Paper 1:**
- `scripts/integrate_text_corpora.py`
- `scripts/pretrain_tapt.py`
- `scripts/ingest_incidents1m.py` (used to resume/extend download to full corpus)
- `scripts/finetune_image_incidents1m.py` (produces the V1 supervised-image baseline)
- `models/domain/distilbert_crisis_tapt/`
- `models/domain/efficientnet_b0_incidents1m_4class.pt`
- `data/incidents1m/4class/`
- `config/iscram_label_map.yaml`
- `config/incidents1m_label_map.yaml`

**Reuse from v1 unchanged:**
- `scripts/evaluate_hard_split.py`
- `scripts/evaluate_acl_icwsm.py`
- `FusionDataset` at [train_fusion_model.py:76-173] — three-tier missing-image fallback handles everything.

---

## 5. Verification Gates

1. **Incidents1M download gate:** ≥80% URLs resolved, ≥700K images on disk.
2. **BYOL gate:** linear probe top-1 on Incidents1M 4-class ≥ ImageNet baseline +3 points. If failed, switch backbone to `timm.vit_small_patch16_224`.
3. **Crisis-CLIP gate:** R@5 text→image ≥ 40% on held-out CrisisMMD.
4. **V3/V4 fusion gate (headline):** hard-split fusion accuracy ≥ 91% (v1: 89.55%). **This is the paper's headline number. If it fails, the paper reframes around "when SSL does *not* help" — still publishable but different story.**
5. **No-regression gate:** V3/V4 standard accuracy ≥ 99.39% (v1); cross-event ≥ 99.0% on both held-out sets.
6. **Wildfire gate:** V3/V4 wildfire F1 under hard eval ≥ v1's 0.6856 + 0.03.

---

## 6. Risks & Mitigations

1. **Incidents1M URL decay:** Many URLs dead after 5+ years. Mitigate with aggressive dead-URL tolerance and document the final download count. Reviewers accept <100% coverage if disclosed.
2. **BYOL on EfficientNet underperforms:** Fall back to ViT-small; document in §VIII.
3. **Crisis-CLIP collapse:** If InfoNCE collapses due to small batch, add memory queue (MoCo) or warm-start from OpenCLIP ViT-B/32 and document the ablation.
4. **Review timeline:** TKDE 6–12 months. Do not block on it — preprint on arXiv at submission.
5. **Self-plagiarism flag with Paper 1:** Cite Paper 1 explicitly in §III (Datasets) and §IV.B (TAPT). Never present TAPT as a new contribution here.
6. **Scope creep:** Do not add XLM-RoBERTa, per-instance attention gates, or supervised Incidents1M training. Those are v3.

---

## 7. Ethics — Two-Paper Disclosure

When submitting Paper 2 to TKDE:
- Cite Paper 1 (IJISCRAM) explicitly in §I (Introduction), §III (Datasets), and §IV.B (TAPT method).
- In the cover letter, state: "This paper builds on our prior work [Paper 1 citation], which introduced the ISCRAM-integrated text corpus and the TAPT-DistilBERT baseline. The present paper contributes image-side self-supervised pretraining (BYOL), joint multimodal alignment (Crisis-CLIP), and a comprehensive five-variant ablation with retrieval evaluation. The contributions are non-overlapping."
- If Paper 1 is still under review at submission time, cite as "under review" with a redacted venue, or as an arXiv preprint. Disclose fully.

---

## 8. Cross-Paper Coordination

| Shared artifact | Built in | Used by |
|---|---|---|
| Text corpus + ISCRAM integration | Paper 1 Phase A | Both |
| TAPT-DistilBERT checkpoint | Paper 1 Phase B1 | Both |
| Incidents1M 4-class filtered subset | Paper 1 Phase A3 | Both |
| Incidents1M-supervised EfficientNet checkpoint | Paper 1 Phase B2 | Both (V1 baseline in Paper 2) |
| Wildfire stress eval protocol | Paper 1 Phase C | Both (extended in Paper 2) |
| `integrate_text_corpora.py`, `pretrain_tapt.py`, `ingest_incidents1m.py`, `finetune_image_incidents1m.py` | Paper 1 | Both |
| Full unlabeled Incidents1M corpus | Paper 2 Phase A | Paper 2 only |
| BYOL checkpoint, Crisis-CLIP checkpoint | Paper 2 Phase B | Paper 2 only |
| 5-variant ablation results | Paper 2 Phase C | Paper 2 only |
| Retrieval eval (R@K) | Paper 2 Phase C | Paper 2 only |

Paper 1 must be submitted (even if not yet accepted) before Paper 2 is submitted, to establish citation precedence.
