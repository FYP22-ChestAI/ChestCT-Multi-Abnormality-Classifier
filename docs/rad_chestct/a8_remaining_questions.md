# Phase A8: the questions left open by A1–A7

**Status:** done on 17 Dec 2026. The protocol below was fixed on 16 Dec 2026, before any A8 result. The holdout was scored once, on 17 Dec 2026.

**Answers in short:**
- **Selector re-fit:** no gain. The frozen CT-RATE selector stays.
- **Adaptation:** helps on unused scans too, by +0.017 for LASS (B). That is less than the +0.027 on RAD test.
- **val300:** its gains were too high for LASS (+0.034 there, +0.017 on the holdout).
- **The drop:** about 40% is a lower ceiling on RAD, about 60% can be recovered by local training. It is not a simple shift of the features.

A7 left six open points. This phase answers the ones that the available data can answer.

| # | Open point | What A8 does |
|---|---|---|
| 1 | CT-RATE and RAD were not compared in embedding space | Part 1 |
| 2 | The LASS selector was never re-fitted on RAD | Part 3 |
| 3 | The cause of the domain gap was not isolated | Part 2 |
| 4 | Arterial calcification and pericardial effusion do not transfer | Part 2, per finding |
| 5 | The data curve was still rising at 2,286 scans | **not answerable here:** RAD has no more training scans; using the holdout for training would spend it |
| 6 | val300 was reused for several decisions | Part 4, on scans never used before |

## Data use

| Set | Scans | Use in A8 |
|---|---|---|
| RAD train | 2,286 | fitting; also scoring the zero-shot models, which never saw it |
| val300 | 300 | early stopping and the exit gate only |
| **RAD holdout (new)** | **492 (316 patients)** | scored once, for the comparisons in Parts 3 and 4 |
| RAD test | 360 | **not read again** |
| CT-RATE train / val | as in Phase 5 | Parts 1 and 2 |

**The holdout:**
- It is made of official RAD validation scans that A5–A7 never used for training, tuning or scoring.
- 684 validation scans were unused. 192 of them belong to patients who are in val300, so they are left out. 492 remain.
- 9 of the 492 were among the 68 scans of the A3 image measurements. No label or model output was used there.
- The list is fixed in `data/rad_chestct/manifest/a8_holdout.csv` (`scripts/rad_chestct/a8_holdout.py`).

## Part 1. Distance in embedding space

LoRA v2 slice embeddings, averaged per scan. Groups: CT-RATE val sharp, CT-RATE val soft, RAD train.

1. **Domain classifier:** cross-validated AUROC of a logistic regression that tells two groups apart (patients never split across folds).
2. **Fréchet distance** between two groups in the space of the first 64 principal components, with equal group sizes.
3. **Yardsticks,** computed the same way: CT-RATE sharp vs soft, RAD GE vs Siemens, and two random halves of the same group (the zero point).

A classifier AUROC near 1 says that the two sets are distinguishable, not that the difference hurts. Part 2 tests what hurts.

## Part 2. What causes the drop

**2a. A shift that can be aligned without labels.** The zero-shot Full ensemble is scored on RAD train after two changes to its input that use no label:
- re-standardising the features with RAD's own mean and spread;
- matching the RAD covariance to CT-RATE train as well (CORAL).

If the drop came from a simple shift of the features, one of these would recover a clear part of it.

**2b. Cross-transfer at equal training size.** The same head (Full, QMIL) is trained from scratch, 5 seeds each, on 2,286 RAD scans and on 2,286 random CT-RATE train scans, and scored on val300 and on CT-RATE val:

| | scored on CT-RATE val | scored on RAD val300 |
|---|---|---|
| trained on CT-RATE (2,286) | in-domain | transfer |
| trained on RAD (2,286) | transfer | in-domain |

How it is read, per finding:
- **RAD in-domain much lower than CT-RATE in-domain:** the finding is harder to learn on RAD itself (label noise, or weak signal in the features). That is a ceiling, not a transfer problem.
- **RAD in-domain high, transfer low:** the two datasets disagree about the finding (definition or appearance), which local training can fix.
- Each in-domain set also chooses the best epoch of its runs, so both in-domain scores are slightly optimistic.
- Mosaic attenuation is left out on both sides (RAD has no such label), so both heads learn the same 17 labels.

**2c. Label definitions.** The zero-shot Full ensemble is scored on RAD train against other definitions of the two findings that did not recover:
- **arterial calcification:** v1 (aorta only); aorta or heart, coronary disease included; any location;
- **pericardial effusion:** v1; effusion or pericardial thickening.

Mapping v1 stays the evaluation mapping whatever the result. These scores only show how much the definition matters.

## Part 3. Re-fitting the LASS selector on RAD

**What is frozen so far:** every learned part of LASS comes from CT-RATE: the scout, the finding weights, the pass-1 head, the acquisition network and the exit gate.

**The re-fit** continues each part from its CT-RATE weights on RAD train, with val300 for early stopping:

| Part | Re-fit |
|---|---|
| Teacher (slice importance) | the Phase-3 ABMIL heads, continued on RAD; 5-fold cross-fitted by patient on train |
| Scout | continued on the RAD teacher's attention |
| Finding weights | RAD train prevalence |
| Pass-1 head | continued on RAD stage-1 slices, cross-fitted |
| Acquisition network | continued on the RAD teacher's attention |
| Exit gate | same rule; its width is set so that the **val300 exit rate equals the frozen selector's**, so both read about the same number of slices |

- **Settings:** lr 1e-4 and at most 15 epochs for every part; the untouched CT-RATE weights count as epoch 0, so a part that does not improve on val300 stays as it was.
- **Heads:** strategy B, exactly as in A6 (same start, 5 seeds), trained on the re-fitted selection.

**Comparisons on the holdout** (5-seed ensembles, 14 primary labels, paired patient bootstrap):
1. **Primary:** LASS B with the re-fitted selector − LASS B with the frozen selector.
2. Full B − LASS B, frozen and re-fitted: the most that any selector could still gain against reading every slice.
3. Control, for the appendix: evenly spaced slices with the same number per scan, heads trained the same way.

**Decision rule:** the re-fitted selector replaces the frozen one only if the interval of comparison 1 is above 0. Otherwise the frozen selector stays.

**Expected size:** on RAD test, Full B − LASS B was +0.0002 [−0.006, +0.006]. There is little left to gain, so a null result is likely and would be informative.

## Part 4. Was val300 too optimistic, and does A6 hold?

The A6 models at 100% of train (zero-shot, A, B, C; Full and LASS) are scored on the holdout, unchanged. Nothing is chosen.

- **Selection bias:** the gain over zero-shot on val300, on the holdout and on test, side by side.
- **Replication:** the A6 comparisons (gain of A, B, C; C − B; LASS − Full) on the holdout, and pooled with test (852 scans).

## Rules

1. The holdout is scored once, after the re-fit is finished, for the models named above.
2. RAD test predictions already stored are reused for the pooled numbers. Nothing new is scored on test.
3. Everything per finding is descriptive. No correction for multiple comparisons.
4. The primary method stays LASS + QMIL with 5 seeds. The 4-head ensemble is a separate supplementary experiment and is not used here.

---

# Results

## Part 1. RAD is a separate group in embedding space, further away than a kernel change

| Pair (233 scans per group) | Fréchet distance | Domain classifier AUROC |
|---|---|---|
| RAD vs CT-RATE sharp | 538 | 0.999 |
| RAD vs CT-RATE soft | 497 | 0.998 |
| CT-RATE sharp vs soft | 292 | 1.000 |
| RAD GE vs Siemens | 208 | 0.996 |
| two halves of RAD (zero point) | 62 | 0.49 |
| two halves of CT-RATE sharp (zero point) | 63 | 0.49 |

- RAD lies about 1.7 times as far from CT-RATE as CT-RATE's two kernels lie from each other.
- It is slightly closer to the soft scans, which agrees with the image measurements of A3.
- **The classifier tells every pair apart almost perfectly,** kernels and scanner makers included. CT-RATE's sharp and soft scans are just as separable, and the models score the same on both. Being distinguishable is therefore not evidence of harm, and the AUROC cannot rank the pairs.

## Part 2. What causes the drop

### 2a. Not a simple shift of the features

Zero-shot Full ensemble on RAD train (2,286 scans), 14 findings:

| Input | Macro AUROC | Change |
|---|---|---|
| unchanged | 0.760 | |
| mean and spread aligned to CT-RATE | 0.755 | −0.004 [−0.006, −0.003] |
| covariance aligned (CORAL) | 0.738 | −0.022 [−0.026, −0.018] |

Removing the overall shift makes the models slightly **worse**. These are two simple linear corrections. They do not rule out a finer, finding-specific difference in appearance.

### 2b. About 40% of the drop is a lower ceiling on RAD, about 60% is transfer

Same head, same training size (2,286 scans), trained from scratch, 5-seed ensembles:

| | scored on CT-RATE val | scored on RAD val300 |
|---|---|---|
| **trained on CT-RATE** | 0.815 [0.804, 0.825] | 0.732 [0.710, 0.756] |
| **trained on RAD** | 0.772 [0.759, 0.784] | 0.781 [0.757, 0.802] |

- The drop from CT-RATE to RAD is 0.082. Training on RAD itself recovers 0.049. The other 0.034 stays **even for a head that only ever saw RAD**.
- The split is approximate: val300 has 300 scans, and the intervals of the two RAD scores overlap slightly.

Per finding there are three patterns (AUROC, descriptive):

| Finding | CT→CT | CT→RAD | RAD→CT | RAD→RAD | Pattern |
|---|---|---|---|---|---|
| Arterial calcification | 0.917 | 0.704 | **0.914** | 0.739 | ceiling on RAD |
| Consolidation | 0.871 | 0.684 | 0.836 | 0.728 | mostly ceiling |
| Coronary calcification | 0.903 | 0.785 | 0.895 | 0.803 | ceiling on RAD |
| Pericardial effusion | 0.834 | 0.775 | **0.824** | 0.776 | ceiling on RAD |
| Pleural effusion | 0.983 | 0.936 | 0.974 | 0.927 | ceiling on RAD |
| Cardiomegaly | 0.929 | 0.882 | 0.926 | 0.875 | ceiling on RAD |
| Peribronchial thickening | 0.761 | 0.506 | 0.586 | 0.724 | the datasets disagree |
| Bronchiectasis | 0.688 | 0.615 | 0.567 | 0.771 | the datasets disagree |
| Emphysema | 0.822 | 0.805 | 0.798 | 0.870 | learned better on RAD |
| Atelectasis | 0.757 | 0.709 | 0.704 | 0.769 | partly disagree |
| Lymphadenopathy | 0.721 | 0.726 | 0.677 | 0.773 | partly disagree |
| Hiatal hernia | 0.712 | 0.607 | 0.660 | 0.654 | mixed |
| Septal thickening | 0.838 | 0.786 | 0.835 | 0.814 | small drop |
| Lung nodule | 0.672 | 0.732 | 0.611 | 0.712 | no drop |

"CT→RAD" = trained on CT-RATE, scored on RAD.

**Arterial calcification and pericardial effusion do transfer.**
- A head trained only on RAD labels finds them on CT-RATE as well as a head trained on CT-RATE does (0.914 vs 0.917, and 0.824 vs 0.834). Both datasets teach the same concept.
- Both heads then score equally low on RAD. More training on RAD cannot fix that, which is why adaptation did not help in A6.
- The limit is in the RAD scans or labels. Noisy or incomplete RAD labels, harder cases, and smoother images would all look like this. This experiment cannot tell them apart; a radiologist's re-read of a sample could.

**Peribronchial thickening and bronchiectasis are the opposite:** both directions do poorly. They are the two findings with the largest gains in A6. The holdout (Part 4) confirms that local training helps bronchiectasis. It does **not** confirm it for peribronchial thickening, so the 0.724 above, measured on val300, is probably too high.

### 2c. The definition matters for arterial calcification, not for pericardial effusion

Zero-shot Full ensemble on RAD train, the model's score unchanged, only the RAD label changed:

| Finding | RAD label | Positives | AUROC |
|---|---|---|---|
| Arterial calcification | v1: aorta only | 32% | 0.731 [0.710, 0.752] |
| | aorta or heart, coronary disease included | 60% | 0.811 [0.793, 0.831] |
| | any location, coronary disease included | 72% | 0.817 [0.797, 0.837] |
| Pericardial effusion | v1 | 16% | 0.713 [0.684, 0.743] |
| | effusion or pericardial thickening | 17% | 0.710 [0.681, 0.739] |

- The model's arterial score follows "calcified vessels somewhere in the chest" better than "a report that places calcification in the aorta". Part of the low score is therefore a location that the report did not state.
- The wider label also contains coronary disease, which is a separate CT-RATE finding, so 0.811 is not a corrected score. **Mapping v1 stays.**

## Part 3. Re-fitting the selector on RAD does not help

**The re-fit itself worked:** on val300 the scout's error fell from 0.202 to 0.126 and the acquisition network's from 0.113 to 0.042 (KL to the RAD teacher). It changed the choice a lot: only 25% of the frozen selector's slices were kept.

**Holdout (492 scans), strategy B, 5-seed ensembles:**

| Model | Slices read | Macro AUROC | Difference from the frozen selector |
|---|---|---|---|
| LASS B, frozen selector | 26.3 | 0.7687 [0.7502, 0.7860] | |
| **LASS B, re-fitted selector** | 27.3 | 0.7674 [0.7482, 0.7853] | **−0.0013 [−0.0063, +0.0037]** |
| Full B | 215 | 0.7728 [0.7545, 0.7899] | +0.0041 [−0.0015, +0.0104] |

- **Decision:** the interval is not above 0, so **the frozen selector stays**. val300 pointed the same way (−0.0040 [−0.0093, +0.0011]).
- **There was little to gain.** Reading every slice is at most about 0.010 better than the frozen selector.
- Two quite different sets of slices give about the same score. The choice of slices is not what limits LASS on RAD.
- This is one re-fit recipe with one selector seed. It does not show that no re-fit can help.

## Part 4. Adaptation holds on new scans, and val300 was too optimistic

### Scores

| | val300 | Holdout (492) | RAD test (360) | Holdout + test (852) |
|---|---|---|---|---|
| Full, no adaptation | 0.759 | 0.748 | 0.770 | 0.760 |
| Full A | 0.787 | 0.770 | 0.792 | 0.782 |
| Full B | 0.789 | 0.773 | 0.793 | 0.784 |
| Full C | 0.790 | 0.772 | 0.795 | 0.785 |
| LASS, no adaptation | 0.754 | 0.751 | 0.766 | 0.760 |
| LASS A | 0.788 | 0.764 | 0.788 | 0.778 |
| LASS B | 0.788 | 0.769 | 0.793 | 0.782 |
| LASS C | 0.789 | 0.768 | 0.793 | 0.782 |

### Gain over no adaptation

| | val300 | Holdout | RAD test | Holdout + test |
|---|---|---|---|---|
| LASS A | +0.034 | +0.013 [+0.003, +0.022] | +0.022 [+0.011, +0.034] | +0.018 [+0.011, +0.025] |
| **LASS B** | +0.034 | **+0.017 [+0.008, +0.026]** | +0.027 [+0.016, +0.038] | **+0.022 [+0.016, +0.029]** |
| LASS C | +0.035 | +0.017 [+0.008, +0.026] | +0.027 [+0.017, +0.039] | +0.023 [+0.016, +0.029] |
| Full A | +0.028 | +0.021 [+0.012, +0.031] | +0.021 [+0.011, +0.033] | +0.022 [+0.015, +0.029] |
| Full B | +0.030 | +0.024 [+0.015, +0.033] | +0.022 [+0.013, +0.033] | +0.024 [+0.018, +0.031] |
| Full C | +0.030 | +0.023 [+0.014, +0.032] | +0.024 [+0.015, +0.035] | +0.025 [+0.018, +0.031] |

### Head-to-head

| | Holdout | RAD test | Holdout + test |
|---|---|---|---|
| LASS − Full, no adaptation | +0.0030 [−0.0027, +0.0088] | −0.0044 [−0.0103, +0.0015] | −0.0004 [−0.0046, +0.0038] |
| LASS − Full, A | −0.0058 [−0.0128, +0.0011] | −0.0034 [−0.0095, +0.0029] | −0.0047 [−0.0092, −0.0002] |
| LASS − Full, B | −0.0041 [−0.0104, +0.0015] | −0.0002 [−0.0060, +0.0064] | −0.0022 [−0.0062, +0.0018] |
| LASS − Full, C | −0.0033 [−0.0096, +0.0023] | −0.0014 [−0.0069, +0.0049] | −0.0024 [−0.0065, +0.0017] |
| C − B, LASS | −0.0004 [−0.0021, +0.0012] | +0.0009 [−0.0008, +0.0026] | +0.0001 [−0.0009, +0.0012] |
| C − B, Full | −0.0012 [−0.0032, +0.0008] | +0.0021 [+0.0003, +0.0038] | +0.0003 [−0.0009, +0.0016] |

**What holds up:**
- **Every adaptation strategy helps** on scans that no earlier step used, for both models.
- **LASS B is not shown to differ from Full B.** On 852 scans a loss of more than about 0.006 is unlikely.
- **LoRA adds nothing.** The small gain of C over B for Full on RAD test did not repeat. B stays the practical choice.

**What does not hold up fully:**
- **The gain is smaller for LASS.** The best estimate is now the pooled +0.022, not +0.027.
- **With strategy A, LASS is slightly behind Full** on the pooled scans (−0.005). This is one of several uncorrected comparisons and its interval ends just below 0.

### Was val300 too optimistic?

**For LASS, yes.** Its gain with B was 0.017 [0.002, 0.031] larger on val300 than on the holdout. For Full the same difference is 0.006 [−0.009, +0.021], which is not shown.
- Choosing the stopping epoch on val300 raises the adapted scores there but not the zero-shot ones, so this is the expected direction.
- Chance and a different mix of cases also contribute, and this comparison cannot separate them. It was made after the holdout was read.
- **In practice:** val300 gains should not be quoted as results. Its choices did little harm: the strategies rank about the same on all sets, within the noise.

### Per finding (LASS, B − no adaptation, descriptive, uncorrected)

| Finding | Holdout | RAD test | Holdout + test |
|---|---|---|---|
| Bronchiectasis | +0.096 [+0.040, +0.160] | +0.108 [+0.050, +0.170] | +0.101 [+0.061, +0.147] |
| Lymphadenopathy | +0.065 [+0.014, +0.121] | +0.039 [−0.013, +0.092] | +0.054 [+0.017, +0.091] |
| Atelectasis | +0.041 [+0.015, +0.070] | +0.029 [−0.009, +0.066] | +0.035 [+0.012, +0.058] |
| Lung nodule | +0.029 [−0.003, +0.060] | +0.038 [−0.008, +0.082] | +0.032 [+0.006, +0.059] |
| Coronary calcification | +0.032 [+0.017, +0.048] | +0.007 [−0.006, +0.021] | +0.021 [+0.010, +0.031] |
| Pleural effusion | +0.017 [−0.000, +0.035] | +0.028 [+0.010, +0.050] | +0.021 [+0.009, +0.034] |
| Emphysema | +0.002 [−0.017, +0.019] | +0.031 [+0.014, +0.050] | +0.016 [+0.003, +0.029] |
| Hiatal hernia | +0.008 [−0.033, +0.051] | +0.035 [+0.002, +0.069] | +0.023 [−0.004, +0.049] |
| Peribronchial thickening | −0.037 [−0.114, +0.037] | +0.067 [+0.009, +0.132] | +0.018 [−0.030, +0.069] |
| Septal thickening | +0.003 [−0.020, +0.025] | +0.012 [−0.038, +0.063] | +0.007 [−0.016, +0.032] |
| Cardiomegaly | +0.006 [−0.016, +0.028] | −0.003 [−0.031, +0.025] | +0.002 [−0.016, +0.018] |
| **Arterial calcification** | +0.011 [−0.006, +0.027] | −0.012 [−0.029, +0.005] | +0.001 [−0.010, +0.014] |
| **Pericardial effusion** | −0.007 [−0.056, +0.037] | −0.012 [−0.057, +0.031] | −0.008 [−0.040, +0.023] |
| Consolidation | −0.025 [−0.068, +0.016] | +0.006 [−0.041, +0.050] | −0.010 [−0.042, +0.019] |

- **Bronchiectasis is the one large gain that repeats** on both sets.
- **The gain in peribronchial thickening on RAD test is not confirmed.** The holdout has only 28 positives.
- **Arterial calcification and pericardial effusion do not improve on either set,** as Part 2 predicts.

## Appendix: evenly spaced slices as a control

Heads trained with strategy B on evenly spaced slices, with the same number per scan as the frozen selector:

| Set | Even − LASS B (frozen) | Re-fitted − even |
|---|---|---|
| val300 | −0.0010 [−0.0066, +0.0042] | −0.0031 [−0.0078, +0.0021] |
| Holdout | −0.0022 [−0.0071, +0.0027] | +0.0009 [−0.0045, +0.0060] |

On RAD, LASS is slightly ahead of evenly spaced slices on both sets, but not by a margin these scans can confirm. The result supports reading about 12% of the slices. It does not show that the learned choice itself is what preserves the score on RAD.
