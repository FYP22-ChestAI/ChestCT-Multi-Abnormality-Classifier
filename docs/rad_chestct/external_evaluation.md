# External evaluation on RAD-ChestCT: the complete record (A1–A8)

**What this is:** one document with the results, label mapping, limitations and reproducibility details of the public-to-public study, CT-RATE (training) to RAD-ChestCT (external test). The phase pages have the full detail.

**The result in short** (LASS, 5 seeds, macro AUROC over 14 findings):
- **Without adaptation:** 0.834 on CT-RATE, 0.766 on RAD test, 0.751 on the holdout.
- **After retraining the head on RAD (B):** +0.022 [+0.016, +0.029] on the 852 unseen scans together.
- **Compared with reading every slice:** not shown to differ after adaptation (−0.002 [−0.006, +0.002]), at 12.3% of the compute.
- **Selector:** re-fitting it on RAD gave no gain, so it stays as trained on CT-RATE.

**What it is not:** a prediction for NHRD or any other hospital. The NHRD branch starts again from the original CT-RATE model.

**Licence:** RAD-ChestCT is CC BY-NC-ND 4.0 and may not be shared. This page has aggregate numbers only. Scans, labels, embeddings, per-scan predictions and RAD-adapted weights stay in the git-ignored `data/` and `outputs/`.

## 1. Models

| Role | Model | Networks | Slices read |
|---|---|---|---|
| **Primary (proposed)** | P5 · LASS · QMIL · 12.8k ★ | 1 aggregator × 5 seeds | 26.4 of 214 (12.3%) |
| Baseline | P5 · Full · QMIL · 12.8k | 1 aggregator × 5 seeds | all |
| Supplementary, separate (section 7) | LASS 4-head ensemble | 4 aggregators × 5 seeds | as LASS |

Every RAD number on this page is for the two 5-seed models. The 4-head ensemble was never run on RAD.

## 2. Data

| RAD-ChestCT set | Scans | Patients | Used for |
|---|---|---|---|
| Train | 2,286 | 2,114 | adaptation (A6), selector re-fit and cause analysis (A8) |
| val300 | 300 | 300 | early stopping, settings, thresholds, calibration |
| Test | 360 | 342 | scored once for A5 and once for A6 |
| Holdout (A8) | 492 | 316 | scored once for A8; never used before |

- No patient is in more than one set. 192 further validation scans belong to val300 patients and are not used.
- The scans are non-contrast, 95% soft kernel, thin-slice, from one US centre. They pass the unchanged CT-RATE preprocessing and QC; the only addition is a loader that reverses the axes ([A2](a2_profile.md)).

## 3. Label mapping v1

Fixed on 13 Dec 2026, before any model was run on RAD ([A4](a4_label_mapping.md), `configs/rad_chestct/label_map_v1.yaml`). A scan is positive if any listed abnormality is present at any listed location. "Lung" means 13 lung and airway locations.

| CT-RATE finding | RAD abnormality @ location | Match | Tier | Train | Test | Holdout |
|---|---|---|---|---|---|---|
| Cardiomegaly | cardiomegaly | exact | primary | 267 | 30 | 51 |
| Pericardial effusion | pericardial_effusion | exact | primary | 370 | 50 | 73 |
| Pleural effusion | pleural_effusion | exact | primary | 459 | 73 | 90 |
| Lymphadenopathy | lymphadenopathy | exact | primary | 394 | 68 | 71 |
| Emphysema | emphysema @ lung | exact | primary | 622 | 108 | 127 |
| Atelectasis | atelectasis @ lung | exact | primary | 691 | 115 | 129 |
| Consolidation | consolidation @ lung | exact | primary | 315 | 49 | 59 |
| Bronchiectasis | bronchiectasis | exact | primary | 367 | 53 | 67 |
| Interlobular septal thickening | septal_thickening | exact | primary | 171 | 21 | 33 |
| Peribronchial thickening | bronchial_wall_thickening | conditional | primary | 213 | 39 | 28 |
| Lung nodule | nodule, nodulegr1cm, scattered_nod @ lung | conditional | primary | 1,734 | 279 | 385 |
| Hiatal hernia | hernia @ diaphragm, esophagus, stomach | conditional | primary | 256 | 49 | 45 |
| Coronary artery wall calcification | coronary_artery_disease @ heart | conditional | primary | 1,206 | 196 | 288 |
| Arterial wall calcification | calcification, atherosclerosis, plaque @ aorta | conditional | primary | 732 | 120 | 161 |
| Lung opacity | opacity @ lung | conditional | secondary | 1,203 | 193 | 252 |
| Pulmonary fibrotic sequela | fibrosis, scarring @ lung | conditional | secondary | 718 | 137 | 150 |
| Medical material | 13 device and surgical labels | conditional | secondary | 825 | 122 | 184 |
| Mosaic attenuation | none | unsuitable | excluded | – | – | – |

The last three columns are positive scans. The primary score is the mean AUROC over the **14 primary findings**; secondary findings are reported only individually.

## 4. Results

5-seed ensembles, 14 primary findings, 95% patient-bootstrap intervals (2,000 resamples). Differences are paired.

### 4.1 RAD test (360 scans)

| | CT-RATE test | RAD, no adaptation | B: aggregator + head | C: LoRA, then B |
|---|---|---|---|---|
| Full | 0.836 | 0.770 [0.751, 0.791] | 0.793 [0.775, 0.812] | 0.795 [0.777, 0.814] |
| **LASS** | 0.834 | 0.766 [0.746, 0.787] | 0.793 [0.775, 0.811] | 0.793 [0.776, 0.812] |
| LASS − Full | −0.0025 | −0.0044 [−0.0103, +0.0015] | −0.0002 [−0.0060, +0.0064] | −0.0014 [−0.0069, +0.0049] |

### 4.2 Replication on the holdout (492 unused scans, A8)

| | Holdout, no adaptation | Holdout, B | Holdout, C | Gain of B, holdout | Gain of B, holdout + test |
|---|---|---|---|---|---|
| Full | 0.748 [0.730, 0.767] | 0.773 [0.754, 0.790] | 0.772 [0.754, 0.789] | +0.024 [+0.015, +0.033] | +0.024 [+0.018, +0.031] |
| **LASS** | 0.751 [0.733, 0.770] | 0.769 [0.750, 0.786] | 0.768 [0.750, 0.786] | +0.017 [+0.008, +0.026] | +0.022 [+0.016, +0.029] |
| LASS − Full | +0.0030 [−0.0027, +0.0088] | −0.0041 [−0.0104, +0.0015] | −0.0033 [−0.0096, +0.0023] | | |

On holdout and test together (852 scans), LASS − Full is −0.0004 [−0.0046, +0.0038] without adaptation and −0.0022 [−0.0062, +0.0018] with B.

- **The benefit of adaptation is confirmed.** For LASS it is smaller than on RAD test alone, so +0.022 is the better estimate.
- **With strategy A, LASS is slightly behind Full** on the 852 scans: −0.0047 [−0.0092, −0.0002], uncorrected.
- **Bronchiectasis** improves on both sets (+0.096 and +0.108). The gain in **peribronchial thickening** on RAD test (+0.067) did not repeat (−0.037, 28 positives).

### 4.3 What caused the drop (A8, [details](a8_remaining_questions.md))

| Suspect | Test | Verdict |
|---|---|---|
| Reconstruction kernel | CT-RATE soft scans score like sharp ones (0.837 vs 0.841, Full) | not the cause |
| Body size, lung volume, framing | image measurements (A3) | similar in both |
| A simple shift of the embeddings | label-free alignment to CT-RATE | not the cause: scores fell by 0.004 and 0.022 |
| A lower ceiling on RAD | heads trained on RAD itself, same training size | about 40% of the drop (0.034 of 0.082) |
| Differences that local training can learn | the same heads, CT-RATE-trained vs RAD-trained | about 60% of the drop (0.049 of 0.082) |

- RAD is a clearly separate group in embedding space, 1.7 times as far from CT-RATE as CT-RATE's two kernels are from each other.
- **Arterial calcification and pericardial effusion transfer.** A head trained only on RAD finds them on CT-RATE as well as a CT-RATE head does (0.914 vs 0.917; 0.824 vs 0.834). Both heads score low on RAD, so the limit lies in the RAD scans or labels.
- **Peribronchial thickening and bronchiectasis** are where the two datasets disagree. Adaptation helps bronchiectasis on both unseen sets; for peribronchial thickening the holdout does not confirm it.

### 4.4 Adaptation and data

- All three strategies help. B is the practical choice: LoRA (C) adds +0.0001 [−0.0009, +0.0012] for LASS on holdout and test together, and raises its compute from 12.3% to 16.1% of Full.
- On RAD test, 25% of RAD train (566 scans) gives a bit over half of the gain. With about 100 scans, only the last layer is worth retraining.
- **The curve was still rising at 2,286 scans.** RAD has no more training scans, so the plateau remains unknown.
- CT-RATE thresholds do not carry over: the 95%-specificity point gives 82–84% on RAD. About 300 local scans repair thresholds and calibration.

### 4.5 Re-fitting the LASS selector on RAD (A8)

| Holdout, strategy B | Slices read | Macro AUROC | Difference from the frozen selector |
|---|---|---|---|
| LASS, frozen CT-RATE selector | 26.3 | 0.7687 | |
| LASS, selector re-fitted on RAD | 27.3 | 0.7674 | −0.0013 [−0.0063, +0.0037] |
| Full | 215 | 0.7728 | +0.0041 [−0.0015, +0.0104] |

The rule set in advance required an interval above 0. **The frozen selector stays**, and the primary method is unchanged. A control with evenly spaced slices is in the appendix of the [A8 page](a8_remaining_questions.md).

## 5. Status of the open questions

| # | Question | Status | Answer |
|---|---|---|---|
| 1 | Embedding-space comparison | **answered** | RAD is a separate group, 1.7 times as far away as a kernel change; aligning it does not help |
| 2 | Re-fitting the LASS selector | **answered for one recipe** | no gain: −0.0013 [−0.0063, +0.0037] |
| 3 | Cause of the domain gap | **partly answered** | about 40% lower ceiling on RAD, 60% recoverable by local training; label noise and image quality are not separated |
| 4 | Arterial calcification, pericardial effusion | **located, not solved** | the model has learned both; the limit is in RAD's scans or labels, and adaptation does not help on either unseen set |
| 5 | Data curve not flat at 2,286 scans | **open** | RAD has no more training scans |
| 6 | Reuse of val300 | **measured** | LASS gains were about twice as large on val300 as on the holdout; the conclusions hold, with a smaller gain |

What is left for questions 3 and 4 needs a radiologist to re-read a sample of RAD scans, if the licence allows it.

## 6. Limitations

1. **Weak labels on both sides.** Both label sets are extracted automatically from reports; no radiologist checked them. The lower ceiling on RAD may be partly label noise, and this study cannot measure how much.
2. **Mapping.** Five of the 14 findings match only under conditions. For arterial calcification the AUROC moves from 0.731 to 0.811 when heart and coronary disease are added to the RAD label (RAD train, no adaptation). That wider label overlaps another finding, so v1 stays.
3. **Size.** RAD test has 360 scans and the holdout 492, from one centre. Small findings (21–50 test positives) have wide intervals.
4. **Multiple comparisons.** Per-finding and subgroup results are descriptive and uncorrected. The Siemens result (LASS 0.010 behind Full without adaptation) is one of four such subgroup tests.
5. **val300 was reused** for stopping epochs, the LoRA learning rate, thresholds and the re-fitted exit gate. For LASS, the gain of B was +0.034 on val300 but +0.017 on the holdout, a difference of 0.017 [0.002, 0.031]. For Full the difference is not shown (0.006 [−0.009, +0.021]). val300 scores are therefore not quoted as results.
6. **Same source for holdout and test.** Both come from the same hospital and labelling system, so the holdout replicates the result within RAD; it is not a second external centre.
7. **LoRA** used one adapter seed per data share and one short learning-rate search.
8. **The selector re-fit** is one recipe with one seed for the selector itself. Five seeds cover only the heads.
9. **Narrow image range.** Almost no sharp-kernel or thick-slice scans.
10. **AUROC only ranks.** Nothing here shows clinical usefulness; sensitivity at 95% specificity is about 0.33 after adaptation.

## 7. Supplementary: the 4-head ensemble (CT-RATE only)

This is a separate experiment. It does **not** replace the 5-seed primary model, and none of its numbers enter the tables above.

It averages four different aggregators (ABMIL and QMIL, each on CLS and on CLS+mean+max features) × 5 seeds = 20 networks. CT-RATE test, 18 findings:

| | Full slices | LASS | LASS − Full |
|---|---|---|---|
| Primary: QMIL × 5 seeds | 0.8348 | **0.8314** | −0.0034 [−0.0053, −0.0015] |
| Supplementary: 4 heads × 5 seeds | 0.8370 | 0.8337 | −0.0034 [−0.0046, −0.0021] |

- It adds +0.0023 [+0.0009, +0.0036] to LASS, and +0.0022 to Full. The benefit comes from averaging, not from slice selection.
- It mixes architectures, so it cannot show what LASS itself contributes. That is why it is kept apart.
- It has not been evaluated on RAD.

(These scores are over 18 findings. The 14-finding CT-RATE scores in section 4 are 0.836 and 0.834.)

## 8. Reproducibility

### Code and fixed choices

| Phase | Commit | Fixed before the results |
|---|---|---|
| A1 plan, inventory, download | `a7c8cd9` | |
| A2 loader and preprocessing | `834cff2`, `dc733f0` | |
| A3 domain gap in images | `360ef8c` | |
| A4 label mapping v1 | `6c7c6f7` | the mapping, before any model run |
| A5 pipeline and protocol | `40098f1` | models, metrics, subgroups, validation sample |
| A5 results | `62ac59a` | |
| A6 protocol and pipeline | `c59228b` | strategies A and B, data fractions, rules |
| A6 results, A7 | `73905ba` | strategy C and the final comparisons, written before the test read |
| A8 | the commit that adds this file | protocol saved before any A8 result (`outputs/rad_chestct/a8/protocol_2026-12-16.md`) |

### Every read of the evaluation sets

| Date | Set | What was scored | Chosen from it |
|---|---|---|---|
| 14 Dec 2026 | RAD test | A5: Full and LASS, no adaptation | nothing |
| 16 Dec 2026 | RAD test | A6: all 52 runs, after the recommended strategy was recorded | nothing; B is preferred over C after the planned C − B comparison |
| 17 Dec 2026 | RAD holdout | A8: the eight A6 models at 0% and 100% of train, LASS B with the re-fitted selector, LASS B on even slices | the selector, by the rule set in advance: the frozen one stays |

Later tables (per finding, pooled) reuse the stored predictions of these reads.

### Settings

- **Seeds:** 0–4 for every 5-seed model. A RAD run with seed k starts from CT-RATE seed k. Patient order, val300 and holdout use seed 0. The LoRA adapter uses seed 0.
- **Encoder:** DALE-CT-2S (ViT-L/16, 224 px) with the CT-RATE LoRA v2 adapter. The embedding stores of CT-RATE and RAD have the same key, `3d421704`.
- **Bootstrap:** 2,000 resamples of patients, seed 0, percentile intervals.
- **Software:** Python 3.12.3, PyTorch 2.14.1 (CUDA 13.0), timm 1.0.30, NumPy 2.5.3, scikit-learn 1.9.1, pandas 3.0.6. GPU: RTX 4070 Ti SUPER, 16 GB.

### Runs and checksums

| Item | Location |
|---|---|
| CT-RATE Full + QMIL | `outputs/experiments/p5x_full_qmil_tf_q4/8bf0e87e` |
| CT-RATE LASS + QMIL | `outputs/selection/runs/p5x_qmil_tf_q4/d44a0560` |
| LoRA v2 encoder | `outputs/adapters/lora_dale2s_kernel_v2/a1a48ce9/seed0` |
| A6 heads | `outputs/rad_chestct/a6/runs/a6_<model>_<strategy>_f<share>d<draw>/` |
| A6-C encoder (100%) | `outputs/rad_chestct/a6/adapters/a6_lora_f100_lr3e-05/1d022499/seed0` |
| A8 selector and heads | `outputs/rad_chestct/a8/selector/`, `outputs/rad_chestct/a8/runs/` |

`scripts/rad_chestct/repro_record.py` stores a SHA-256 checksum of every input, model and prediction file in `outputs/rad_chestct/repro_record.json`. With `--check` it reports anything that changed. First 12 characters:

| Item | Files | SHA-256 (first 12) |
|---|---|---|
| label mapping v1 | 1 | `512650c09ec9` |
| RAD labels v1 (train, valid, test) | 3 | `9fe69d09fae3` |
| preprocessing config | 1 | `f982f261fde4` |
| run manifest a5 (test, val300) | 1 | `d619407b89f1` |
| run manifest a6 100% | 1 | `31733e32af2d` |
| holdout list (A8) | 1 | `63174ab1b408` |
| encoder: LoRA v2 adapter | 1 | `5eee4b7dc0b9` |
| encoder: A6-C adapter (100%) | 1 | `735f47c7672b` |
| CT-RATE Full + QMIL, 5 seeds | 5 | `8d45b6aaa796` |
| CT-RATE LASS + QMIL, 5 seeds | 5 | `ec065eb6ac91` |
| LASS selector parts | 3 | `9a69473c146d` |
| frozen LASS selection, A5 | 1 | `f259947651d8` |
| frozen LASS selection, A6 | 1 | `29dbe0511404` |
| A6 Full A, 100%, 5 seeds | 5 | `177a6fb6adda` |
| A6 Full B, 100%, 5 seeds | 5 | `9a5fec7f7d7a` |
| A6 Full C, 100%, 5 seeds | 5 | `5dbf121eb4e9` |
| A6 LASS A, 100%, 5 seeds | 5 | `426bfd2309cf` |
| A6 LASS B, 100%, 5 seeds | 5 | `8d4e8de0d45e` |
| A6 LASS C, 100%, 5 seeds | 5 | `fa69381863e9` |
| A5 test predictions | 2 | `9b899f790faf` |
| A6 test predictions | 52 | `239e24d36475` |
| recommendation before the A6 test read | 1 | `a090822435b0` |
| A8 protocol, saved before any A8 result | 1 | `1335ea4d4ab1` |
| run manifest A8 holdout | 1 | `0b786c1e5b56` |
| A8 re-fitted selector | 6 | `6147ddf03ca3` |
| A8 selections: re-fitted, even (val300 and holdout) | 4 | `8843be95cfd6` |
| frozen LASS selection, A8 holdout | 1 | `3f8bb85a8eaa` |
| A8 LASS B, re-fitted selector, 5 seeds | 5 | `d3dfc2b6efe6` |
| A8 LASS B, even slices, 5 seeds | 5 | `6de4e49c5a2a` |
| A8 holdout predictions | 10 | `5c9b3df94e86` |

### Commands, in order

Run from the repository root with `.venv/bin/python`. Access to Zenodo record 6406114 and a token are needed ([A1](a1_inventory.md)). Every step resumes after an interruption.

| Step | Command (`scripts/rad_chestct/` unless a path is given) |
|---|---|
| Labels | `label_map.py` |
| A5 data | `ingest.py --name a5_tst --pools tst`, then `ingest.py --name a5_val300 --pools val --sample 300 --seed 0` |
| A5 run | `a5_build_run.py --labels v1` |
| A5 embeddings | `scripts/model/encode_volumes.py --config configs/rad_chestct/encode.yaml --source radchestct --run a5 --splits val test` |
| A5 selection, scores | `a5_lass_select.py`, `a5_predict.py`, `a5_metrics.py` |
| A6 data | `ingest.py --pools trn --keys-file …/a6_train_stage1.txt` (then `stage2`), `a6_prepare.py --stage s1` (then `s2`) |
| A6 A and B | `a6_train.py --runs all-ready` |
| A6 C | `a6_lora.py adapters --fractions 25 100 50 10`, `a6_lora.py heads --fractions 100 25 50 10` |
| A6 scores | `a6_val_summary.py`, `a6_test.py recommend`, `predict`, `metrics`, then `a6_label_gains.py` |
| A8 cause analysis | `a8_domain_gap.py all` |
| A8 selector re-fit | `a8_selector.py fit`, `select`, `heads` |
| A8 holdout | `a8_holdout.py`, `a8_selector.py merge`, `a5_lass_select.py --run a8_hold --splits val`, `a8_selector.py select`, `a8_test.py score`, `a8_label_gains.py` |
| Checksums, app data | `repro_record.py`, `make_app_data.py` |

`a6_test.py metrics` and `a8_test.py score` refuse to score a second time.
