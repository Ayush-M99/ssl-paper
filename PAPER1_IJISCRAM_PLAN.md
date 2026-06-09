# Paper 1 — IJISCRAM Submission Plan

**Working title:** "Cross-Dataset Integration with Supervised Domain Adaptation for Multimodal Crisis Classification: CrisisMMD, ACL_ICWSM, ISCRAM 2013, and Incidents1M"

**Target venue:** International Journal of Information Systems for Crisis Response and Management (IJISCRAM), IGI Global.

**Submission window target:** End of Month 3 (from project start).

**Expected decision:** Month 7–9.

---

## 1. Context & Story

This paper extends MultiDisasterNet v1 (the `trial2.tex` / `smc_final.pdf` submission) along **two supervised axes**: text-corpus integration (ISCRAM 2013) and image-corpus integration (Incidents1M, 4-class supervised subset only). No self-supervised learning, no Crisis-CLIP, no retrieval — those are reserved for Paper 2.

The story the paper tells:
1. Even after the v1 ACL_ICWSM integration, wildfire and earthquake coverage remain skewed. ISCRAM 2013 adds a third crisis-Twitter corpus; Incidents1M (4-class filtered subset, supervised) adds tens of thousands of labeled wildfire/earthquake/flood/hurricane images to the vision side.
2. General-domain DistilBERT captures web priors (e.g., "houston" → hurricane). Domain-adaptive MLM on the combined crisis corpus closes that gap measurably.
3. The ImageNet-pretrained EfficientNet-B0 in v1 has never seen disaster imagery at training time. Supervised fine-tuning on the Incidents1M 4-class subset provides a disaster-aware image encoder that, when plugged into the v1 fusion architecture, substantially improves wildfire F1.
4. Under keyword-stripped hard evaluation, cross-event evaluation on Nepal/Queensland test sets, and a new Incidents1M-based wildfire visual stress test, the TAPT-text + Incidents1M-supervised-image fusion model improves over v1 without any architectural changes.

**Why IJISCRAM:** domain-focused contribution, crisis-informatics audience, values dataset integration + reproducibility + deployment relevance over ML novelty. The paper fits their "knowledge engineering for crisis response" theme directly.

---

## 2. Contributions

1. **ISCRAM 2013 integration methodology.** A label-mapping scheme that projects ISCRAM event-specific labels onto the 4-class disaster taxonomy, with explicit documentation of edge cases and event-to-class assignment rules.
2. **Incidents1M 4-class filtered subset** for supervised image-encoder domain adaptation. The first use of Incidents1M in the crisis multimodal classification literature. Explicit mapping documented from the 43 Incidents1M categories to {earthquake, flood, wildfire, hurricane}.
3. **Expanded combined corpus.** CrisisMMD v2.0 + ACL_ICWSM 2018 + ISCRAM 2013 → a single stratified-split benchmark. Target: further reduce hurricane dominance below 54.8%, lift wildfire above 6.5%.
4. **TAPT-DistilBERT for crisis text.** Continued MLM pretraining on the combined crisis corpus. Released as a reusable checkpoint.
5. **Incidents1M-adapted EfficientNet-B0.** Supervised fine-tuning on the 4-class Incidents1M subset. Released as a reusable checkpoint.
6. **Updated hard-split + cross-event evaluation** + a new wildfire visual stress test on held-out Incidents1M wildfire images. The v1 keyword-stripping protocol extended with ISCRAM location/event tokens, re-run on the expanded corpus.
7. **Reproducible pipeline.** All scripts, configs, random seeds, and label-mapping rules released.

---

## 3. Phased Plan

### Phase A1 — ISCRAM 2013 Integration (Weeks 1–3)

- **Input:** User-supplied ISCRAM 2013 corpus. First step: inspect the files to determine exact format (TSV/CSV/JSON), label vocabulary, event coverage.
- **New script:** generalize `scripts/integrate_acl_icwsm.py` → `scripts/integrate_text_corpora.py`. Add an `ISCRAMLoader` class alongside the existing `ACLICWSMLoader`.
- **Label mapping:** Document event-to-class rules in a YAML file (`config/iscram_label_map.yaml`) — reviewer-auditable.
- **Output:** `data/processed_v2_text/splits_preprocessed/{train,val,test}.json`, same schema as v1 so `FusionDataset` works unchanged.
- **Deliverable:** Table equivalent to v1 Table III showing the three-source distribution.

### Phase A3 — Incidents1M 4-Class Filtered Subset (Weeks 1–3, parallel with A1)

- **Input:** User-supplied `eccv_train.json`, `eccv_val.json`, `multi_label_train.json`, `multi_label_val.json` and image URL lists.
- **New script:** `scripts/ingest_incidents1m.py` (also used unchanged by Paper 2 at larger scale).
- **Download scope for P1:** only the subset whose categories map to {earthquake, flood, wildfire, hurricane}. Estimated ~80K–150K images — 10–20× smaller than the full ~1M needed for P2's BYOL, keeping download time and disk tractable.
- **Category mapping:** `config/incidents1m_label_map.yaml` maps each of the ~43 Incidents1M categories to one of 4 disaster classes or "discard." Auditable, reviewer-facing.
- **Output:** `data/incidents1m/4class/` with `images/` directory and `index.json` (path + disaster_type).
- **Split:** 80/10/10 stratified. Test split held out — used later in Phase C as the wildfire visual stress test set.

### Phase A2 — Unlabeled Corpus for TAPT (Week 3)

- **Script:** `scripts/build_text_ssl_corpus.py`. Concatenate tweet text (not labels) from CrisisMMD + ACL_ICWSM (all samples including held-out test splits used only for this unlabeled use) + ISCRAM 2013.
- **Output:** `data/text_ssl/crisis_corpus.txt`, target ~100K+ lines.
- Important: tweets used for downstream classification eval must also be text-available for TAPT (this is standard — MLM is unsupervised w.r.t. class labels).

### Phase B1 — TAPT Text Pretraining (Weeks 4–5)

- **New script:** `scripts/pretrain_tapt.py`. Load `distilbert-base-uncased`, continue MLM on `crisis_corpus.txt` with 15% masking.
- **Config:** 3–5 epochs, lr=5e-5, batch 32, max_len=128, AdamW. A few hours on RTX 4070.
- **Checkpoint:** `models/domain/distilbert_crisis_tapt/` (HuggingFace-format dir).
- **Quality probe:** intrinsic MLM perplexity on a held-out slice of `crisis_corpus.txt` compared to base DistilBERT. Expected improvement: 10–25% PPL reduction.

### Phase B2 — Incidents1M Supervised Image Fine-Tuning (Weeks 4–6, parallel with B1)

- **New script:** `scripts/finetune_image_incidents1m.py`.
- **Backbone:** `timm.create_model('efficientnet_b0', pretrained=True, num_classes=4)`. ImageNet init → supervised cross-entropy on the 4-class Incidents1M train split.
- **Config:** 20 epochs, AdamW lr=1e-4 cosine decay, weight decay 1e-4, batch 64, mixed precision, inverse-frequency class weights.
- **Augmentations:** same as v1's training-time image augmentation (Resize(256), RandomCrop(224), RandomHorizontalFlip, ColorJitter, RandomRotation).
- **Checkpoint:** `models/domain/efficientnet_b0_incidents1m_4class.pt`. Save `backbone.state_dict()` with `num_classes=0`-compatible keys so it loads directly into the fusion model's image encoder.
- **Quality probe:** test accuracy on the Incidents1M 4-class held-out test split. Expected baseline: >85% top-1 (Incidents1M categories are visually distinctive).

### Phase C — Fusion Retraining & Evaluation (Weeks 7–8)

- **C1. Retrain text classifier** with TAPT-DistilBERT on the expanded v2 text splits. Use existing `scripts/train_text_classifier.py` with a new `--tapt-ckpt` flag.
- **C2. Retrain image classifier** baseline using the Incidents1M-adapted EfficientNet-B0 initialization, fine-tuned on the combined v2 corpus's image-bearing samples.
- **C3. Retrain fusion model** (same architecture as v1) with TAPT-DistilBERT text encoder **and** Incidents1M-adapted EfficientNet-B0 image encoder. Use `scripts/train_fusion_model.py` with `--text-encoder-ckpt` and `--image-encoder-ckpt` flags (both added to the script).
- **C4. Run four evaluation protocols** on the new models:
  - Standard balanced test (Table VIII equivalent).
  - Keyword-stripped hard eval (Table X equivalent, with ISCRAM event/location tokens added to the strip list).
  - Cross-event on held-out Nepal / Queensland test sets (Table XII equivalent).
  - **New: wildfire visual stress test** on the held-out Incidents1M wildfire split. Feed image-only input to the fusion model with empty text; measure top-1 and F1 on wildfire vs. distractor classes.

### Phase D — Paper Writing (Weeks 9–14)

- **Template switch:** IGI Global provides a Word template for IJISCRAM. Either (a) write in Word directly, or (b) write in LaTeX with an IGI-style class and convert at submission. Recommendation: LaTeX → pandoc → Word for final submission.
- **Sections (target 12–15 pages):**
  1. Introduction (reuse v1 intro, reframe to emphasize ISCRAM/crisis-informatics audience).
  2. Related Work (crisis informatics, TAPT/DAPT literature, dataset integration efforts).
  3. Datasets (CrisisMMD + ACL_ICWSM + ISCRAM + combined corpus table).
  4. Methodology (ISCRAM label-mapping rules, TAPT pretraining recipe, reuse v1 fusion architecture description).
  5. Experiments (standard + hard-split + cross-event results).
  6. Discussion (wildfire coverage improvement, shortcut-learning analysis).
  7. Conclusion.
- **Figures:** Reuse v1 Fig. 1 (architecture), Fig. 2 (two-phase training). Add: combined corpus distribution bar chart, TAPT perplexity learning curve, TAPT vs. base DistilBERT hard-eval comparison.

---

## 4. Critical Files

**Modify:**
- `scripts/integrate_acl_icwsm.py` → rename/expand to `scripts/integrate_text_corpora.py`.
- `scripts/train_text_classifier.py` — add `--tapt-ckpt` flag.
- `scripts/train_image_classifier.py` — add `--pretrained-ckpt` flag.
- `scripts/train_fusion_model.py` at `FusionModel.__init__` [train_fusion_model.py:193-223] — add `--text-encoder-ckpt` and `--image-encoder-ckpt` flags; load state_dicts after `from_pretrained` / `timm.create_model`.
- `scripts/evaluate_hard_split.py` — extend keyword strip list with ISCRAM event/location tokens.

**New:**
- `scripts/build_text_ssl_corpus.py`
- `scripts/pretrain_tapt.py`
- `scripts/ingest_incidents1m.py` (4-class filtered subset)
- `scripts/finetune_image_incidents1m.py`
- `scripts/eval_wildfire_stress.py`
- `config/config_v2.yaml` — copy `config_balanced.yaml`, point `PROCESSED_DATA` at `data/processed_v2`, add `PATHS.INCIDENTS1M_4CLASS`.
- `config/iscram_label_map.yaml` — auditable event-to-class mapping.
- `config/incidents1m_label_map.yaml` — auditable Incidents1M 43-category → 4-class mapping.

**Do NOT touch:**
- `trial2.tex` / `research_paper.tex` — preserve v1.
- BYOL / Crisis-CLIP / Incidents1M code — those belong to Paper 2.

---

## 5. Verification Gates

1. **Corpus gate:** Combined v2 text corpus has hurricane share below 54.8% (v1) and wildfire share at least 7% (ideally higher if ISCRAM includes wildfire events).
2. **TAPT gate:** TAPT-DistilBERT MLM perplexity on held-out crisis text < base DistilBERT perplexity.
3. **Incidents1M image gate:** Fine-tuned EfficientNet-B0 test accuracy on Incidents1M 4-class ≥ 85% top-1.
4. **Text-only classifier gate:** TAPT text classifier accuracy ≥ v1's 99.31% on matched test set.
5. **Fusion gate (headline):** TAPT-text + Incidents1M-image fusion hard-split accuracy > v1's 89.55%. This is the primary claim.
6. **Wildfire gate:** Per-class wildfire F1 under hard eval ≥ v1's 0.6856 + 0.03.
7. **Cross-event gate:** Nepal ≥ 99.0%, Queensland ≥ 99.0% (no regression).

---

## 6. Risks & Mitigations

- **ISCRAM label ambiguity:** Document mapping in YAML, peer-review with your PI before running. A wrong mapping contaminates every downstream number.
- **TAPT overfits tiny corpus:** If held-out perplexity worsens, reduce epochs or increase masking probability.
- **Hard-eval regression:** If TAPT *increases* shortcut reliance, that is itself a finding — report honestly; it would reshape the paper's framing toward "TAPT does not automatically reduce shortcut learning."
- **Template friction:** Start the IGI Global template conversion in Week 8, not Week 12. Pandoc LaTeX→docx is imperfect.

---

## 7. What belongs in Paper 2, not here

Explicitly excluded from this paper to keep scope tight and to preserve novelty for Paper 2:
- BYOL / any self-supervised image pretraining.
- **Full unlabeled Incidents1M** (~1M images). This paper uses only the 4-class labeled subset (~80K–150K images). Paper 2 uses the full unlabeled corpus for BYOL.
- Crisis-CLIP contrastive alignment between text and image encoders.
- Retrieval (R@K) evaluation.
- The 5-variant SSL ablation matrix.

If asked by reviewers "why no SSL for images?" — answer: "this paper focuses on supervised domain adaptation as a strong, interpretable baseline. Self-supervised pretraining on the full Incidents1M corpus is future work [cite Paper 2 once it exists as preprint]."
