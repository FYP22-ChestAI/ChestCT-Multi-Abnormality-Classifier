# Phase A7: conclusions of the RAD-ChestCT study

**Date:** 16 December 2026
**Scope:** public-to-public transfer only, from CT-RATE (training) to RAD-ChestCT (external test). Nothing here predicts performance on NHRD or any other hospital.
**Details:** [A3](a3_domain_gap.md) (domain gap), [A4](a4_label_mapping.md) (labels), [A5](a5_zero_shot.md) (no adaptation), [A6](a6_adaptation.md) (adaptation).

> **Update, 17 Dec 2026 ([A8](a8_remaining_questions.md), full record in [external_evaluation.md](external_evaluation.md)).** This page is kept as written before A8. What changed:
> - On 492 scans never used before, the gain of B for LASS is +0.017; together with RAD test it is **+0.022 [+0.016, +0.029]**, not +0.027.
> - The gain in peribronchial thickening did not repeat. The one in bronchiectasis did.
> - Question 4 is now partly answered: about 40% of the drop is a lower ceiling on RAD, about 60% can be recovered by local training.
> - Limitation 8 is resolved for one recipe: re-fitting the LASS selector on RAD gave no gain.

All scores are macro AUROC over the 14 primary findings on the 360 RAD test scans (342 patients), for 5-seed ensembles, with 95% patient-bootstrap intervals. Differences are paired. RAD test was read once for A5 and once for A6, each time for models and comparisons named in advance.

## Main results

| | CT-RATE test | RAD, no adaptation | RAD, adapted with B | RAD, adapted with C (LoRA) |
|---|---|---|---|---|
| Full (every slice) | 0.836 | 0.770 [0.751, 0.791] | 0.793 [0.775, 0.812] | 0.795 [0.777, 0.814] |
| **LASS (26.4 of 214 slices)** | 0.834 | 0.766 [0.746, 0.787] | 0.793 [0.775, 0.811] | 0.793 [0.776, 0.812] |
| LASS − Full | −0.0025 | −0.0044 [−0.0103, +0.0015] | −0.0002 [−0.0060, +0.0064] | −0.0014 [−0.0069, +0.0049] |

Adaptation uses all of RAD train (2,286 scans).

## Answers to the plan's questions

### 1. Does the CT-RATE model generalise zero-shot?

**Partly.** Macro AUROC falls by about 0.07 for both models, but stays well above chance. The drop is uneven: cardiomegaly, emphysema and hiatal hernia hold up, while arterial calcification, peribronchial thickening and pericardial effusion lose 0.10–0.20. CT-RATE thresholds do not transfer: the 95%-specificity point gives 82–84% on RAD.

### 2. Does LASS keep its compute advantage and its accuracy?

**Yes, within what 360 scans can show.**
- The frozen selector reads 12.3% of the slices on RAD, with no change.
- LASS is not shown to differ from Full, before or after adaptation. The intervals still allow a loss of up to 0.010 without adaptation and 0.006 with B. This is not a proof that they are equal.
- One pointer: on Siemens scans without adaptation, LASS was 0.010 behind Full [−0.019, −0.001]. It is one of four uncorrected subgroup tests, and it was not re-tested after adaptation.

### 3. Which findings transfer well or poorly?

| Group | Findings |
|---|---|
| Hold up without adaptation | cardiomegaly, emphysema, hiatal hernia, atelectasis |
| Drop, then clearly improve with adaptation | bronchiectasis (0.738 → 0.845), peribronchial thickening (0.643 → 0.710), pleural effusion (0.883 → 0.911) |
| Drop and do not recover | arterial calcification (0.708 → 0.697), pericardial effusion (0.744 → 0.733), consolidation (0.789 → 0.795), coronary calcification (0.839 → 0.846) |
| Uncertain | lymphadenopathy, lung nodule, septal thickening: the intervals are too wide |

Values are LASS, no adaptation → B. These per-finding results are descriptive and not corrected for 14 findings.

### 4. Does the domain gap explain the drop?

**Not the part we measured.**
- The largest image difference is the reconstruction kernel, and RAD looks like CT-RATE's soft-kernel scans. On those, the models score 0.837 and 0.835, the same as on sharp ones.
- Lung and body size are similar.
- That leaves label definitions, patient population and scanner mix. None was isolated. The planned comparison of the two datasets in embedding space was not done.

### 5. Does lightweight adaptation help?

**Yes.** Every strategy improves on no adaptation, for both models:

| LASS, 100% of RAD train | Gain in AUROC | Trained parameters |
|---|---|---|
| A: last layer | +0.022 [+0.011, +0.034] | 4,626 |
| B: aggregator + head | +0.027 [+0.016, +0.038] | 1.47 M |
| C: LoRA encoder, then B | +0.027 [+0.017, +0.039] | 2.06 M |

- Adaptation recovers about 40% of the drop. About 0.04 AUROC remains.
- **LoRA adds nothing measurable for LASS** (C − B = +0.0009 [−0.0008, +0.0026]) and raises its compute from 12.3% to 16.1% of Full. For Full the difference is +0.0021 [+0.0003, +0.0038]: tiny, uncorrected and from one adapter seed.
- The strategy recorded before the test read was C, chosen on validation by a margin of 0.0007. The test does not support its extra cost for LASS, so **B is the practical choice**.
- Adaptation also repairs calibration: the raw error falls from 0.115 to 0.042 (LASS, B).

### 6. How much RAD data is needed?

| RAD train | Scans | LASS A | LASS B | LASS C |
|---|---|---|---|---|
| 5% | about 116 | +0.006 | −0.002 | – |
| 10% | about 227 | +0.005 | +0.006 | +0.006 |
| 25% | about 566 | +0.012 | +0.015 | +0.018 |
| 50% | 1,143 | +0.019 | +0.020 | +0.020 |
| 100% | 2,286 | +0.022 | +0.027 | +0.027 |

- **With about 100 scans,** retrain only the last layer; retraining the aggregator gives nothing.
- **About 570 scans** give a bit over half of the gain.
- **The curve has not flattened** at 2,286 scans, so the amount needed for the full benefit is unknown.

## Limitations

1. **Weak labels on both sides.** Labels come from automatic report extraction, not from a clinician. Some of the drop, and of its ceiling, may be label noise.
2. **Label mapping.** Five of the 14 findings match only under conditions. Arterial calcification covers the aorta only.
3. **Test size.** 360 scans from one centre cannot resolve macro differences much under 0.01, except between closely related models (C and B).
4. **Validation.** The same 300 scans chose the stopping epoch, the LoRA learning rate and the thresholds.
5. **LoRA.** One adapter seed per data share, one short learning-rate search, and the labels-only loss. A different LoRA setup could do better.
6. **Data curve.** Three patient draws for A and B up to 25%; a single draw at 50%, at 100% and for all of C.
7. **Narrow image range.** RAD is non-contrast and almost all soft-kernel and thin-slice, so it says little about sharp-kernel or thick-slice scans.
8. **LASS selector.** It was never re-fitted on RAD, so its potential there was not tested.

## What this means for the next branch (NHRD)

- NHRD starts again from the **original CT-RATE model**, never from RAD-adapted weights.
- The order suggested by this study: measure without adaptation, then set thresholds and calibration on a small local set, then retrain the head (B; A if there are only about 100 scans). Try LoRA only if the first two are not enough.
- These are starting points to test on NHRD, not results about it.

## Data use

RAD-ChestCT is licensed CC BY-NC-ND 4.0 and may not be shared. Scans, labels, embeddings, per-scan predictions and RAD-adapted weights stay in the git-ignored `data/` and `outputs/`. This page has aggregate numbers only.
