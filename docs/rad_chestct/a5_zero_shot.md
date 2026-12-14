# Phase A5: zero-shot external evaluation on RAD-ChestCT

**Status (14 Dec 2026):** done. RAD test was scored once, with the protocol below; it was fixed on 13 Dec, before any test prediction existed. Results are in [the Results section](#results-14-dec-2026) at the end.

## Models (named in advance; nothing is trained or re-fitted on RAD)

| | Model | Run | Slices read |
|---|---|---|---|
| Baseline | P5 · Full · QMIL · 12.8k | `outputs/experiments/p5x_full_qmil_tf_q4/8bf0e87e` | every slice |
| **Proposed** | **P5 · LASS · QMIL · 12.8k ★** | `outputs/selection/runs/p5x_qmil_tf_q4/d44a0560` | frozen LASS selection |

- **Seeds:** each model is the equal-weight mean of 5 seeds, using their best checkpoints and the CT-RATE feature standardisation.
- **Encoder:** the same LoRA v2 encoder (`outputs/adapters/lora_dale2s_kernel_v2/a1a48ce9/seed0`) for both models. The RAD embedding store got the same encoder and cache fingerprint as CT-RATE's (`3d421704`), which confirms that the encoder and preprocessing are identical.
- **LASS stays frozen.** It is the Phase-3/5 `ts_lass_fl_16+16_learned_exit`:
  - the conv scout on 64 px thumbnails;
  - stage 1 with the CT-RATE train prevalence;
  - the saved pass-1 head and acquisition net;
  - the Phase-3 exit gate.

  RAD labels are never read during selection.
- **Secondary models:** the ABMIL twins and the 4-head ensemble are not part of the primary comparison. If they are run, they are reported separately.

## Data

| Split | Use | Scans |
|---|---|---|
| RAD test (imgtest a–d) | the evaluation, once | all 360 (342 patients) |
| RAD valid sample | thresholds and calibration only | 300 patients, one scan each, stratified by manufacturer, seed 0 |

**About the validation sample:**
- Downloads run at about 1 MB/s, so the full 984-scan validation set would take about 22 hours. The test set takes about 8 hours.
- I fixed this sample before any test result. Its list is `data/rad_chestct/manifest/ingest_a5_val300.csv`.
- Validation scans cached earlier for A3 are not used for thresholds unless they are in this list.

**Inclusion and labels:**
- Every scan that passes the unchanged QC is included.
- Labels use mapping v1: 14 primary labels, 3 secondary, mosaic attenuation excluded.

## Pipeline (`outputs/jobs/rad_chestct/a5_ingest.sh`, then `a5_pipeline.sh`, in tmux `rad_a5`)

1. `scripts/rad_chestct/ingest.py`: fetch → preprocess (unchanged) → `data/rad_chestct/cache` → delete the raw file.
2. `scripts/rad_chestct/a5_build_run.py`: builds the run manifest `radchestct/a5`, containing:
   - split and patient;
   - kernel class (GE BONE/LUNG and Siemens B70f/B80f are sharp; everything else is soft);
   - scanner;
   - the subgroups (thick slices, long scans);
   - the v1 labels.
3. `scripts/model/encode_volumes.py --config configs/rad_chestct/encode.yaml`: LoRA v2 slice embeddings, written to `data/rad_chestct/embeddings`.
4. `scripts/rad_chestct/a5_lass_select.py`: the frozen LASS selection, written to `data/rad_chestct/selections/…_rad_a5.npz`.
5. `scripts/rad_chestct/a5_predict.py`: per-seed and ensemble probabilities, written to `outputs/rad_chestct/a5_zero_shot/predictions/`.

**Pilot check:** I ran the pipeline end to end on the 68 cached train/valid scans from A3.
- All 68 scans encoded at 423 slices/s.
- LASS read 26–28 slices per scan (12–14% of the slices). Its exit gate fired on 24–38% of scans.
- Pilot AUROC was not used for any decision.

## Metrics (A5.4), fixed now

- **Primary:**
  - macro AUROC over the 14 primary labels, Full vs LASS, with a patient-level bootstrap 95% CI;
  - a paired bootstrap of the difference (LASS − Full) on the same scans.
- **Also reported:**
  - macro AUPRC, shown next to the prevalence baseline;
  - per-label AUROC and AUPRC, for primary and secondary labels;
  - sensitivity and specificity at thresholds chosen on the RAD validation sample. These are max-F1 thresholds, plus the CT-RATE operating points carried over unchanged, to show the shift.
  - ECE before and after Platt calibration fitted on the validation sample.
- **CT-RATE reference:**
  - the same two models on CT-RATE test, restricted to the same 14 labels;
  - CT-RATE test split by kernel (sharp vs soft), as fixed in A3.
- **Compute:**
  - slices read per scan and the fraction of all slices;
  - encoder GFLOPs (119.3 per slice, ViT-L/16 at 224 px) plus scout cost;
  - wall time on the RTX 4070 Ti SUPER with a documented batch size.
- **Subgroups:**
  - manufacturer (GE / Siemens);
  - slice thickness ≥ 1 mm;
  - scans longer than 450 mm;
  - only where n ≥ 30 and both classes are present.

## Results (14 Dec 2026)

**Setup:**
- RAD test: 360 scans from 342 patients, all of which passed QC.
- RAD validation sample: 300 scans, used only for thresholds and calibration.
- Both models are 5-seed ensembles, with no RAD training.
- Metrics are computed by `scripts/rad_chestct/a5_metrics.py`, using 2,000 patient-bootstrap resamples. Per-scan outputs stay in the git-ignored `outputs/rad_chestct/a5_zero_shot/`.

### Primary: macro AUROC, 14 primary labels

| Model | CT-RATE test (all) | CT-RATE sharp | CT-RATE soft | **RAD-ChestCT test** | RAD − CT-RATE soft |
|---|---|---|---|---|---|
| P5 · Full · QMIL · 12.8k | 0.836 [0.827, 0.845] | 0.841 | 0.837 | **0.770 [0.751, 0.791]** | −0.066 |
| P5 · LASS · QMIL · 12.8k ★ | 0.834 [0.825, 0.842] | 0.839 | 0.835 | **0.766 [0.746, 0.787]** | −0.069 |

- **LASS − Full on RAD test** (paired, same patient resamples):
  - AUROC: **−0.0044 [−0.0103, +0.0015]**;
  - AUPRC: −0.0022 [−0.0130, +0.0077].
- **LASS − Full on CT-RATE test (14 labels):** −0.0025.
- **What this shows:**
  - LASS keeps its accuracy on the external data within the CI. The paired CI includes 0, so the two models are not shown to differ.
  - The upper end of that CI (+0.0015) rules out LASS being better by more than about 0.002. Its lower end (−0.010) allows a loss of up to about 0.01.
  - LASS reads **26.4 of 214.2 slices** (12.3%) and exits early on 35% of scans.
- **Seed spread:** single-seed macro AUROC on RAD is 0.762 ± 0.005 (Full) and 0.758 ± 0.004 (LASS). The ensemble adds about 0.008 for both.
- **Other aggregates:**
  - macro AUPRC: 0.526 (Full) and 0.524 (LASS), against a prevalence baseline of 0.248;
  - all 17 evaluated labels: 0.758 (Full) and 0.754 (LASS).

### Domain shift: what the drop is and is not

- **Not the reconstruction kernel.** On CT-RATE, soft-kernel scans score the same as sharp ones (0.837 vs 0.841). RAD is soft-kernel (A3), yet it scores 0.066 lower. The kernel gap the encoder was adapted for is not the cause.
- **Remaining candidates**, none tested here:
  - label definition: labels come from RAD's report-derived abnormality × location labels, against CT-RATE's report labels;
  - patient population (A3: RAD body HU is lower);
  - scanner and protocol mix.
- **The drop is uneven across labels** (Full model, AUROC):

| Label | CT-RATE | RAD | Δ |
|---|---|---|---|
| arterial wall calcification* | 0.916 | 0.716 | −0.199 |
| peribronchial thickening* | 0.811 | 0.636 | −0.176 |
| pericardial effusion | 0.870 | 0.767 | −0.103 |
| lymphadenopathy | 0.743 | 0.646 | −0.097 |
| consolidation | 0.875 | 0.780 | −0.095 |
| pleural effusion | 0.958 | 0.887 | −0.072 |
| interlobular septal thickening | 0.871 | 0.804 | −0.067 |
| coronary artery wall calcification* | 0.912 | 0.851 | −0.061 |
| bronchiectasis | 0.781 | 0.728 | −0.053 |
| lung nodule* | 0.686 | 0.660 | −0.026 |
| atelectasis | 0.768 | 0.749 | −0.019 |
| cardiomegaly | 0.936 | 0.937 | +0.001 |
| emphysema | 0.821 | 0.833 | +0.012 |
| hiatal hernia* | 0.756 | 0.794 | +0.038 |

\* conditional mapping (A4).

- **Does the mapping type explain the drop?** No clear sign:
  - exact matches: median Δ −0.067;
  - conditional matches: median Δ −0.061.
- **Arterial wall calcification**, the largest drop, is mapped to the aorta only (A4 noted a likely undercount). A label-definition mismatch is the leading hypothesis for that label, but it is not established.

### Thresholds and calibration (macro over 14 primary labels, RAD test)

| Model | Thresholds from | Point | Sensitivity | Specificity |
|---|---|---|---|---|
| Full | RAD validation sample (pre-specified) | max-F1 | 0.653 | 0.720 |
| Full | RAD validation sample | 95% specificity | 0.302 | 0.945 |
| Full | CT-RATE, carried over | max-F1 | 0.771 | 0.602 |
| Full | CT-RATE, carried over | 95% specificity ("report") | 0.548 | 0.817 |
| LASS | RAD validation sample (pre-specified) | max-F1 | 0.623 | 0.729 |
| LASS | RAD validation sample | 95% specificity | 0.308 | 0.948 |
| LASS | CT-RATE, carried over | max-F1 | 0.755 | 0.617 |
| LASS | CT-RATE, carried over | 95% specificity ("report") | 0.496 | 0.838 |

- **CT-RATE operating points do not transfer.** The "report" point was set for 95% specificity, but gives about 82–84% on RAD. The model over-calls findings on RAD.
- **Thresholds chosen on the RAD validation sample hold on test:**
  - the 95% specificity target gives 94.5–94.8% on test;
  - sensitivity at that point is low (about 0.30).
- **Calibration** (macro ECE):

| Calibration | Full | LASS |
|---|---|---|
| Raw | 0.118 | 0.115 |
| CT-RATE Platt fit | 0.108 | 0.105 |
| RAD validation-sample Platt fit | **0.045** | **0.048** |

  For reference, CT-RATE test ECE after its own fit is 0.019 (LASS, all 18 labels). A small external validation set fixes most of the calibration shift; it cannot fix ranking.

### Subgroups (pre-specified; reported where n ≥ 30)

| Subgroup | n | Full | LASS | LASS − Full [95% CI] |
|---|---|---|---|---|
| GE | 208 | 0.753 | 0.752 | −0.001 [−0.010, +0.007] |
| Siemens | 152 | 0.788 | 0.779 | −0.010 [−0.019, −0.001] |
| Soft kernel | 356 | 0.770 | 0.765 | −0.005 [−0.011, +0.001] |
| Slices < 1 mm | 347 | 0.769 | 0.764 | −0.005 [−0.011, +0.001] |

- **Not reported** (too few scans): sharp kernel (n = 4), slices ≥ 1 mm (n = 13), scans longer than 450 mm (n = 1). RAD has almost no sharp-kernel or thick-slice scans.
- **Siemens:** the Siemens CI just excludes 0. It is one of four subgroup tests, run without a multiplicity correction, so it is not a finding. It is a pointer for A6.

### Compute per scan (RAD test means)

| | Encoder slices | Encoder GFLOPs | Scout | Total GFLOPs | Encoder time* |
|---|---|---|---|---|---|
| Full | 214.2 | 25,554 | – | 25,554 | 0.50 s |
| LASS | 26.4 | 3,150 | 5.8 GFLOPs, 0.7 ms | 3,155 (**12.3%**) | 0.06 s |

\* RTX 4070 Ti SUPER, batch 128, at the measured 429 slices/s of the full encode pipeline (HU loading included). LoRA v2 encoder, 119.3 GFLOPs per slice.

### Summary for A6 / A7

1. **Zero-shot drop:** macro AUROC falls 0.066–0.069 on RAD, by a similar amount for both models. The cause is not the kernel; the label definition and population are untested.
2. **LASS on external data:** LASS is not shown to differ from Full (paired −0.004 [−0.010, +0.002]) at 12% of the encoder compute. The LASS selector was used unchanged; nothing was re-fitted on RAD.
3. **Thresholds and calibration** need local data. A small validation set fixes calibration and specificity targets, but not sensitivity.
4. **For A6:** the labels with the largest drops (arterial and peribronchial, pericardial, lymphadenopathy, consolidation) are where adaptation should be measured.
