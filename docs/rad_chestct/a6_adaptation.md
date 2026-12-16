# Phase A6: adapting the CT-RATE models to RAD-ChestCT

**Status (16 Dec 2026): done.** All 52 planned runs (A, B and C, 5 seeds each) are trained, and RAD test was read once. The result is in [RAD test results](#rad-test-results-16-dec-2026); the conclusions are in [a7_conclusions.md](a7_conclusions.md).

**Research question:** how much RAD training data, and how much adaptation of the model, are needed to recover performance on RAD-ChestCT? Does LASS stay as good as full slices after adaptation?

This is a public-to-public study. Its weights never feed the NHRD branch, which starts from the original CT-RATE model.

## Starting point (A5, zero-shot, RAD test, 14 primary labels)

| Model | Macro AUROC |
|---|---|
| P5 · Full · QMIL · 12.8k | 0.770 [0.751, 0.791] |
| P5 · LASS · QMIL · 12.8k ★ | 0.766 [0.746, 0.787] |

## Strategies (`configs/rad_chestct/a6_adapt.yaml`)

| | Trained | Trainable parameters | Learning rate |
|---|---|---|---|
| A | classification layer only (linear probe on the frozen QMIL output) | 4,626 | 1e-3 |
| B | QMIL aggregator + classification layer | 1,472,274 | 1e-4 |
| C | LoRA in encoder blocks 12–23, then aggregator + head as B | 589,824 (LoRA) + 1,472,274 | LoRA: chosen on val300; heads 1e-4 |

- **Starting weights:** every run starts from the CT-RATE best checkpoint of the same seed (RAD seed k ← CT-RATE seed k). The config `init` section, added to the trainer, does this and freezes everything outside `trainable`. Existing run hashes are unchanged.
- **Feature standardisation:** the CT-RATE values are kept.
- **Shared optimiser settings:**
  - AdamW, weight decay 0.01, batch 16;
  - 1 warm-up epoch, then cosine decay;
  - at most 40 epochs, stopping after 10 without improvement on validation macro AUROC.
- **Labels and inputs:** the mapping v1 labels (17 evaluated; mosaic attenuation is masked). The architecture, slice samplers and loss come from the CT-RATE source run.
- **Models:** both A5 models are adapted with A and B:
  - **Full** reads every slice.
  - **LASS** reads the frozen LASS selection. The selector is not re-fitted; the selection of a scan depends only on that scan, and on RAD test it matches A5 exactly (26.4 slices per scan, early exit on 35%).
- **C (LoRA)** was fixed after A and B; see [Strategy C](#strategy-c-lora-fixed-16-dec-2026-before-any-c-run).

## Data

**RAD train:** 2,286 scans from 2,114 patients. It is streamed into the cache in a seeded random patient order (seed 0, `data/rad_chestct/manifest/a6_train_order.csv`), in two stages:
1. the first 25% of patients (566 scans);
2. the rest.

Training data fractions are by patient:

| Fraction | Patients | Scans | Draws | Fewest positives among the 14 primary labels |
|---|---|---|---|---|
| ~~1%~~ | 21 | 22 | – | 0 (9 labels have fewer than 5): **not used** |
| 5% | 106 | 116 | 3 | 2 (2 labels have fewer than 5) |
| 10% | 211 | 227 | 3 | 14 |
| 25% | 528 | 566 | 3 | 44 |
| 50% | 1,057 | 1,143 | 1 | 83 |
| 100% | 2,114 | 2,286 | 1 | 171 |

**How the draws are made:**
- d0 is the nested prefix of the patient order, so 5% ⊂ 10% ⊂ 25% ⊂ 50% ⊂ 100%.
- For 5% and 10%, d1 and d2 are random patient subsets (seed = draw number) of the 25% prefix. A random subset of a random subset is still a uniformly random subset.
- For 25%, d1 and d2 are drawn from all of train.

**Seeds:** 5 per run. A and B on Full and LASS give 4 × 11 data runs × 5 seeds = 220 trainings.

**Validation:** the fixed A5 sample of 300 patients (val300), used for early stopping, comparing settings and thresholds.

**Test:** the 360 RAD test scans, unchanged from A5.

## Rules

1. **RAD test is read once,** after the A6 configuration is final, for runs named before that read.
2. **Every comparison uses the same data:** same splits, same label mapping v1, same 14-label primary macro and the same metric code as A5 (`a5_metrics.py`).
3. **Reported for each strategy and fraction:**
   - RAD test macro AUROC and AUPRC, with patient-bootstrap CIs;
   - gain over zero-shot, as a paired comparison on the same scans;
   - LASS − Full, paired;
   - the 5-seed ensemble, plus the spread across draws where there are 3 draws;
   - trainable parameters, training time and inference cost.
4. **What only validation decides:** settings changed after this page (for example the learning rate if training is unstable) are compared on val300 alone and written down here.

## Pipeline (tmux; both jobs are in `outputs/jobs/autostart.list`)

| Job | What it does |
|---|---|
| `rad_a6_ingest` (`a6_ingest.sh`) | stream train stage 1, then stage 2; the raw file is deleted per chunk |
| `rad_a6_train` (`a6_train_chain.sh`) | once each stage is cached: `a6_prepare.py`, then `a6_train.py` |

**What `a6_prepare.py` does:**
1. builds the pool run of the stage;
2. computes LoRA v2 embeddings;
3. applies the frozen LASS selection (`…_rad_a6_pool_<stage>.npz`);
4. builds one run per fraction and draw (`radchestct/a6_f<f>_d<d>`).

**What `a6_train.py` does:** trains every model × strategy × seed, writing to `outputs/rad_chestct/a6/runs/`.

**Order:** stage 1 trains the 5% and 10% runs (all draws) and 25% d0. Stage 2 trains 25% d1 and d2, 50% and 100%.

**Disk:** the train HU cache needs about 48 GB, which strategy C needs. Raw downloads are deleted as they go, and about 50 GB stays free.

## Pilot (pipeline check only, not a result)

I ran seed 0 on the 47 train scans cached in A3, with validation on val300 (17 labels).

| Model | Zero-shot | A, best epoch | B, best epoch |
|---|---|---|---|
| Full | 0.736 | 0.741 | 0.738 |
| LASS | 0.728 | 0.738 | 0.739 |

- Every run stopped early after 15–16 epochs.
- These values are best-epoch scores chosen on validation, so they are optimistic.
- The check confirms that init, freezing, the LASS samplers on RAD and early stopping all work end to end.

## Validation results, A and B (16 Dec 2026)

Macro AUROC on val300 over the 14 primary labels, for 5-seed ensembles. The gain over the zero-shot ensemble is in brackets. Computed by `scripts/rad_chestct/a6_val_summary.py`.

**These numbers are optimistic:** val300 also chose the stopping epoch of every run. They serve to compare settings; the RAD test read gives the result.

| RAD train | Full A | Full B | LASS A | LASS B |
|---|---|---|---|---|
| zero-shot | 0.759 | 0.759 | 0.754 | 0.754 |
| 5% (mean of 3 draws) | 0.765 (+0.006) | 0.767 (+0.007) | 0.763 (+0.009) | 0.759 (+0.006) |
| 10% (mean of 3 draws) | 0.768 (+0.009) | 0.773 (+0.014) | 0.766 (+0.012) | 0.768 (+0.014) |
| 25% (mean of 3 draws) | 0.772 (+0.013) | 0.779 (+0.019) | 0.774 (+0.020) | 0.775 (+0.021) |
| 50% (1 draw) | 0.780 (+0.021) | 0.784 (+0.024) | 0.780 (+0.027) | 0.781 (+0.027) |
| 100% | 0.787 (+0.028) | 0.789 (+0.030) | 0.788 (+0.034) | 0.788 (+0.034) |

- **Gain for B at 100%** (paired patient bootstrap, 95% CI):
  - Full: AUROC [+0.018, +0.042], AUPRC +0.031 [+0.014, +0.049];
  - LASS: AUROC [+0.023, +0.045], AUPRC +0.034 [+0.018, +0.052].
- **Data:** the curve is still rising at 100%. Going from 50% to 100% adds 0.006–0.007 in every column.
- **A vs B:** for Full, B is ahead at every fraction, by 0.002 at 100%. For LASS they are level from 25% up.
- **LASS vs Full:** the difference goes from −0.006 at zero-shot to −0.001 with B at 100%. No CI was computed for it on validation.
- **Best epochs:** B peaks at epoch 2–9 of 40; A at 100% peaks at epoch 8–20.

## Strategy C (LoRA), fixed 16 Dec 2026, before any C run

Configuration: `configs/rad_chestct/a6_lora.yaml`. Driver: `scripts/rad_chestct/a6_lora.py`.

**Step 1, adapt the encoder:**
- **Start:** the CT-RATE LoRA v2 adapter, plus the feature standardisation, aggregator and head of the CT-RATE Full model (seed 0).
- **Trained:** the same LoRA layout as v2 (rank 8, attention layers of blocks 12–23), together with the aggregator and head (lr 1e-4).
- **Loss:** the volume labels only. The v2 kernel-consistency terms are off, because RAD has one reconstruction per scan.
- **Input:** 48 slices per scan, one random slice per equal segment; 16 scans per optimiser step.
- **Epochs:** 10 at 50% and 100%; 20 at 10% and 25%, which have fewer steps per epoch. The best val300 epoch is kept.
- **Learning rate:** 1e-4 (the v2 value) or 3e-5. Both are run on 25% d0; the better val300 macro AUROC is used for every fraction.

**Step 2, train the heads:**
- The adapted encoder is frozen and RAD is encoded again.
- The aggregator and head are trained exactly as in strategy B (same start, settings and 5 seeds), so **C and B differ only in the encoder**.

**Fractions:** 10%, 25%, 50% and 100%, draw d0 only.

**LASS:** the slice selection stays frozen, made with the CT-RATE LoRA v2 encoder.
- Stage 1 needs v2 embeddings of its 16 slices. The selected slices also need the adapted encoder.
- Blocks 0–11 are the same in both encoders, so the extra cost is half an encoder pass for 16 slices, or 8 slice-equivalents per scan. The compute table includes it.

**Limitation:** one adapter seed per fraction. The 5 seeds cover only the heads, so the spread understates the variation of C.

## Validation results, C, and the recommended strategy (16 Dec 2026, before the test read)

Macro AUROC on val300, 14 primary labels, 5-seed ensembles. Draw d0 for every strategy, so all three saw the same scans (the A and B table above averages the draws, so its 10% and 25% rows differ).

| RAD train | Full A | Full B | Full C | LASS A | LASS B | LASS C |
|---|---|---|---|---|---|---|
| 10% | 0.766 | 0.770 | 0.770 | 0.765 | 0.765 | 0.766 |
| 25% | 0.773 | 0.780 | 0.780 | 0.776 | 0.774 | 0.775 |
| 50% | 0.780 | 0.784 | 0.785 | 0.781 | 0.781 | 0.781 |
| 100% | 0.7873 | 0.7894 | 0.7898 | 0.7876 | 0.7880 | 0.7887 |

- **Learning rate:** 3e-5. The two values tied on 25% d0 (0.7648 each, 17 labels); the rule picked 3e-5 by 0.000002.
- **C vs B:** +0.0001 to +0.0007 at every fraction and for both models. LoRA changed the slice features only slightly (mean cosine 0.9997 to the v2 features on 30 scans, about 2% relative change).
- **LoRA overfits early:** the best epoch is 2 at 100%, 3 at 50%, 5 at 25% and 4 at 10%.

**Recommended strategy, by the rule below: C** (LASS val300 0.7887, against 0.7880 for B and 0.7876 for A). Recorded 14:10 on 16 Dec 2026 in `outputs/rad_chestct/a6/recommended.json`.

The margin is far smaller than the uncertainty of any of these numbers, so validation does not separate the three. C also costs more: an encoder adaptation, and 34.4 instead of 26.4 slice-equivalents per scan at inference with LASS. Whether C is worth that is decided by the planned C − B comparison on test.

## Final test read (named 16 Dec 2026, before the read)

RAD test is scored once, after C is trained, for zero-shot, A, B and C, on every fraction and draw above, Full and LASS.

- **Primary comparisons** (5-seed ensembles, 100% of train, 14 primary labels, paired patient bootstrap):
  1. LASS after adaptation − LASS zero-shot, for each of A, B and C;
  2. C − B, for LASS and for Full;
  3. LASS − Full, for each of A, B and C.
- **The recommended strategy** is the one with the best LASS val300 macro AUROC at 100%. It is written down here before the test read.
- **Everything else** (the other fractions, per-label changes) is descriptive. No correction for multiple comparisons is applied.

## RAD test results (16 Dec 2026)

360 scans, 342 patients, 14 primary labels, 5-seed ensembles, 2,000 patient-bootstrap resamples. Computed by `scripts/rad_chestct/a6_test.py`; the configuration, the comparisons and the recommended strategy were all written above before this read.

### Macro AUROC by strategy and share of RAD train

Mean over the draws at 5, 10 and 25% for A and B; C has draw d0 only.

| RAD train | Full A | Full B | Full C | LASS A | LASS B | LASS C |
|---|---|---|---|---|---|---|
| none | 0.770 | 0.770 | 0.770 | 0.766 | 0.766 | 0.766 |
| 5% | 0.777 | 0.770 | – | 0.772 | 0.764 | – |
| 10% | 0.777 | 0.775 | 0.775 | 0.771 | 0.772 | 0.772 |
| 25% | 0.781 | 0.784 | 0.786 | 0.778 | 0.781 | 0.784 |
| 50% | 0.787 | 0.790 | 0.791 | 0.785 | 0.787 | 0.786 |
| **100%** | 0.792 | 0.793 | **0.795** | 0.788 | 0.793 | **0.793** |

### Planned comparisons, 100% of train (paired, 95% CI)

| Comparison | AUROC | AUPRC |
|---|---|---|
| LASS A − zero-shot | +0.022 [+0.011, +0.034] | +0.033 [+0.017, +0.048] |
| LASS B − zero-shot | +0.027 [+0.016, +0.038] | +0.043 [+0.025, +0.058] |
| **LASS C − zero-shot** | **+0.027 [+0.017, +0.039]** | +0.043 [+0.026, +0.058] |
| LASS: C − B | +0.0009 [−0.0008, +0.0026] | +0.001 [−0.003, +0.004] |
| Full: C − B | +0.0021 [+0.0003, +0.0038] | +0.003 [−0.002, +0.006] |
| LASS − Full, zero-shot (A5) | −0.0044 [−0.0103, +0.0015] | −0.002 [−0.013, +0.008] |
| LASS − Full, A | −0.0034 [−0.0095, +0.0029] | −0.006 [−0.017, +0.004] |
| LASS − Full, B | −0.0002 [−0.0060, +0.0064] | +0.003 [−0.009, +0.013] |
| LASS − Full, C | −0.0014 [−0.0069, +0.0049] | +0.001 [−0.010, +0.011] |

Full gains +0.021 (A), +0.022 (B) and +0.024 (C) over its own zero-shot; every interval is above 0. The intervals are not corrected for multiple comparisons.

### What this shows

1. **Adaptation helps, with every strategy.** LASS goes from 0.766 to 0.793 with C. That recovers about 40% of the drop from CT-RATE test (0.834); about 0.04 remains.
2. **LASS is not shown to differ from Full after adaptation,** for any strategy. The B interval still allows a loss of up to 0.006.
3. **LoRA is not worth its cost for LASS.** C − B is +0.0009 and its interval includes 0. For Full it is +0.0021, with an interval that just excludes 0, but that is one of eight uncorrected head-to-head comparisons and comes from one adapter seed.
   - The recommendation recorded before the test read was C, by a rule that validation barely separated (0.0007). It stays on record.
   - After the planned C − B comparison, **B is the simpler choice for LASS**: the same accuracy within the interval, no encoder training, 12.3% instead of 16.1% of Full's compute.
4. **The last layer alone (A) gets most of the gain.** B − A at 100% is +0.004 [−0.001, +0.009] for LASS and +0.001 [−0.004, +0.006] for Full.
5. **Data:** for LASS with B, 25% of train (566 scans) gives +0.015, a bit over half of the gain at 100%. From 5% (116 scans) B gives nothing and A +0.006. The curve still rises from 50% to 100% (+0.006 for LASS B), so the plateau was not reached.

### Per finding (LASS, 100% of train, change over zero-shot)

Descriptive, paired 95% CI, not corrected for 14 findings (`scripts/rad_chestct/a6_label_gains.py`).

| Finding | CT-RATE test | RAD zero-shot | RAD, B | Change with B |
|---|---|---|---|---|
| bronchiectasis | 0.781 | 0.738 | 0.845 | +0.108 [+0.050, +0.169] |
| peribronchial thickening | 0.813 | 0.643 | 0.710 | +0.067 [+0.011, +0.126] |
| lymphadenopathy | 0.745 | 0.642 | 0.681 | +0.039 [−0.012, +0.089] |
| lung nodule | 0.683 | 0.650 | 0.688 | +0.038 [−0.007, +0.087] |
| hiatal hernia | 0.754 | 0.792 | 0.827 | +0.035 [+0.001, +0.071] |
| emphysema | 0.818 | 0.834 | 0.865 | +0.031 [+0.014, +0.048] |
| atelectasis | 0.758 | 0.736 | 0.765 | +0.029 [−0.008, +0.065] |
| pleural effusion | 0.958 | 0.883 | 0.911 | +0.028 [+0.009, +0.048] |
| interlobular septal thickening | 0.868 | 0.799 | 0.811 | +0.012 [−0.039, +0.068] |
| coronary artery wall calcification | 0.905 | 0.839 | 0.846 | +0.007 [−0.006, +0.021] |
| consolidation | 0.877 | 0.789 | 0.795 | +0.006 [−0.040, +0.051] |
| cardiomegaly | 0.932 | 0.927 | 0.923 | −0.003 [−0.031, +0.025] |
| arterial wall calcification | 0.907 | 0.708 | 0.697 | −0.012 [−0.029, +0.005] |
| pericardial effusion | 0.869 | 0.744 | 0.733 | −0.012 [−0.060, +0.032] |

- **Clear gains** (interval above 0 for both models, with B and C): bronchiectasis, peribronchial thickening, emphysema and pleural effusion. For LASS, hiatal hernia as well.
- **No recovery:** arterial calcification and pericardial effusion, two of the three largest zero-shot drops, do not improve. Consolidation hardly moves.
- Training on RAD's own arterial label did not close that gap, so a label-definition mismatch that the model could simply learn is unlikely to be the whole explanation. Label noise and weak image signal remain possible; neither was tested.

### Calibration and thresholds (RAD test, macro over 14 labels)

| Model | ECE raw | ECE after Platt on val300 | Sensitivity at the 95% specificity target | Specificity reached |
|---|---|---|---|---|
| LASS zero-shot | 0.115 | 0.048 | 0.308 | 0.948 |
| LASS A | 0.041 | 0.044 | 0.350 | 0.944 |
| LASS B | 0.042 | 0.043 | 0.330 | 0.952 |
| LASS C | 0.044 | 0.042 | 0.334 | 0.950 |

Adaptation also fixes calibration: the raw error after adaptation is already as low as after Platt scaling. Sensitivity at high specificity stays low.

### Cost

| | Trained parameters | Training time, 100% of train* | Inference, share of Full |
|---|---|---|---|
| A | 4,626 | under 1 min per seed | 12.3% (LASS) |
| B | 1,472,274 | under 1 min per seed | 12.3% (LASS) |
| C | 2,062,098 | 1.7 h for the adapter, re-encoding RAD, then as B | 16.1% (LASS) |

\* RTX 4070 Ti SUPER. A and B train on stored slice embeddings; encoding RAD train once (about 19 min at 429 slices/s) is not included.
