# Phase A5: zero-shot external evaluation on RAD-ChestCT

**Status (13 Dec 2026):**
- A5.1 (download and cache) is running.
- The A5.2 pipeline is built and has been piloted.
- No test result exists yet.

This page fixes the protocol **before** any test prediction is made.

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
