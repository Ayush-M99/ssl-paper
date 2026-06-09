# Hurricane Bias Reduction: Integration Plan

## Problem Statement

The current CrisisMMD v2.0 dataset is **heavily imbalanced**:
- **Hurricane**: 2,025 samples (74.57%)
- **Earthquake**: 298 samples (10.97%)
- **Flood**: 154 samples (5.67%)
- **Wildfire**: 239 samples (8.79%)

This extreme class imbalance causes:
1. **Text model bias**: The model memorizes event-specific shortcuts ("hurricane" → Harvey → Texas → Houston)
2. **Poor earthquake/flood performance**: Hard-split evaluation shows F1 drops dramatically when keywords are removed
3. **Limited generalization**: Model doesn't learn robust visual features; images are ignored

**Evidence from current evaluation**:
- Earthquake F1 (hard-split): **0.4568** → **0.5131** with fusion (only +5.6% gain)
- Flood F1 (hard-split): **0.8562** → **0.8725** with fusion (+1.6% gain)
- Hurricane F1 dominates because it's 74% of the data

## Solution: Integrate ACL_ICWSM 2018

The **ACL_ICWSM 2018** dataset provides balanced, high-quality labeled data:

### Nepal Earthquake (2015)
- **7,000 relevant tweets** labeled by crisis informatics researchers
- Direct mapping to "earthquake" class
- File: `ACL_ICWSM_2018_datasets/nepal/2015_Nepal_Earthquake_train.tsv`

### Queensland Floods (2013)
- **6,019 relevant tweets** labeled by crisis informatics researchers
- Direct mapping to "flood" class
- File: `ACL_ICWSM_2018_datasets/queensland/2013_Queensland_Floods_train.tsv`

**Total new data**: 13,019 samples

## Expected Outcome (Balanced Dataset)

| Disaster Type | Current | After Integration | Change | % of Total |
|---------------|---------|-------------------|--------|-----------|
| Earthquake    | 298     | 7,298             | +7,000 | 27.1%     |
| Flood         | 154     | 6,173             | +6,019 | 22.9%     |
| Wildfire      | 239     | 239               | —      | 0.9%      |
| **Hurricane** | **2,025** | **2,025**        | —      | **7.5%**  |
| **TOTAL**     | **2,716** | **15,735**      | **+13,019** | **100.0%** |

**Hurricane bias drops from 74.57% to 7.5%** ✅

## Implementation Steps

### Step 1: Run Integration Script
```bash
python scripts/integrate_acl_icwsm.py
```

This will:
- Load ACL_ICWSM data (7,000 earthquake + 6,019 flood tweets)
- Merge with existing CrisisMMD data
- Create stratified train/val/test splits
- Save to `data/processed_balanced/splits_balanced/`

### Step 2: Retrain Text Classifier
```bash
# Option A: Train on balanced data with custom config
python scripts/train_text_classifier.py \
  --config config/config.yaml \
  --data-path data/processed_balanced/splits_balanced

# Or: Create a new config pointing to balanced data
```

**Expected improvement**:
- Earthquake performance should improve significantly (more training data)
- Flood should also improve
- Model no longer overfits to hurricane class distribution

### Step 3: Retrain Fusion Model
```bash
python scripts/train_fusion_model.py \
  --config config/config_balanced.yaml \
  --data-path data/processed_balanced/splits_balanced
```

With more balanced data:
- Image branch will have equal incentive to learn features for all classes
- Earthquake and flood visual features will be learned equally
- Expected hard-split improvements:
  - Earthquake: F1 0.5131 → ~0.65–0.70
  - Flood: F1 0.8725 → ~0.88–0.90
  - Wildfire: Should remain stable (~0.65)

### Step 4: Evaluate on Multiple Test Sets

#### 4a. In-Distribution Test (CrisisMMD Original)
```bash
python scripts/evaluate_hard_split.py \
  --config config/config_balanced.yaml
```

Compare with original results to measure improvement.

#### 4b. Cross-Event Generalization Test
```bash
# Run evaluation on ACL_ICWSM test sets separately
# This tests whether the model generalizes to unseen disaster events
python scripts/evaluate_hard_split.py \
  --config config/config_balanced.yaml \
  --test-split ACL_ICWSM
```

This demonstrates:
- Balanced training improves generalization
- Model no longer overfits to Hurricane Harvey/Irma/Maria vocabularies
- Real-world applicability to novel disaster events

### Step 5: Update Paper

Add new section: **"Balanced Training for Cross-Event Generalization"**

Structure:
1. **Motivation**: Document the 74.57% hurricane bias issue
2. **Data Integration**: Show ACL_ICWSM dataset addition
3. **Results Comparison**:
   - Original (imbalanced) vs. Balanced results
   - In-distribution (CrisisMMD) vs. cross-event (ACL_ICWSM) generalization
   - Hard-split performance improvement
4. **Implications**: 
   - Address class imbalance → improved multimodal learning
   - Visual features now contribute meaningfully for all disaster types
   - Model ready for real-world deployment

## Key Metrics to Track

### Before Integration (Current)
- **Standard evaluation accuracy**: 99.26% (text bias)
- **Hard-split accuracy**: 84.32% (fusion) vs 82.62% (text-only)
- **Image contribution**: +1.70% overall (hidden by class imbalance)
- **Earthquake F1 (hard-split)**: 0.5131
- **Flood F1 (hard-split)**: 0.8725

### After Integration (Expected)
- **Standard accuracy**: Slightly lower (~98%?) due to harder data
- **Hard-split accuracy**: Significantly higher (~86–87%?)
- **Image contribution**: Higher for earthquake/flood (~3–5%?)
- **Earthquake F1 (hard-split)**: 0.65–0.70
- **Flood F1 (hard-split)**: 0.88–0.90
- **Cross-event generalization**: Quantify on ACL_ICWSM test sets

## Why This Matters

### For Multimodal Learning
- Current: Images ignored because text already memorizes everything
- After: Images contribute meaningfully because text is harder
- Demonstrates true multimodal fusion, not just "text with fallback images"

### For Crisis Response
- Current: Model only works well for hurricane-like events
- After: Model generalizes to earthquakes, floods, wildfires equally
- Real-world deployment can handle diverse disaster types

### For Multimodal Benchmarking
- Shows that class imbalance is a **design flaw** in standard evaluation
- Hard-split evaluation reveals latent image contribution
- Balanced training unlocks true multimodal potential

## Files Created

1. **`INTEGRATION_ANALYSIS.md`** - Detailed analysis of current vs. proposed datasets
2. **`scripts/integrate_acl_icwsm.py`** - Integration and splitting script
3. **`INTEGRATION_PLAN.md`** - This file; step-by-step implementation guide

## Next Actions

- [ ] Review integration plan with advisor/team
- [ ] Run `python scripts/integrate_acl_icwsm.py`
- [ ] Retrain models on balanced data
- [ ] Run comprehensive evaluation
- [ ] Update paper with cross-event generalization results
- [ ] Commit changes and prepare for submission

---

**Estimated Timeline**:
- Integration script: 30 min
- Retraining text classifier: 2–3 hours
- Retraining fusion model: 4–6 hours
- Evaluation: 1 hour
- Paper update: 1–2 hours
- **Total**: ~12–15 hours of compute time, ~4 hours of active work
