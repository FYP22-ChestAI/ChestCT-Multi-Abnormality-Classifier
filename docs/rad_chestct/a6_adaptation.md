# Phase A6: adapting the CT-RATE models to RAD-ChestCT

**Status (14 Dec 2026):**
- The protocol below is fixed.
- The pipeline is built and has been piloted.
- RAD train is downloading in two stages; training starts automatically after each stage.
- No adaptation result yet, and RAD test has not been read for A6.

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
| C | LoRA in selected encoder layers + head | to be fixed | – |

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
- **C (LoRA)** is a later sub-step. It changes the slice embeddings, so each run needs its own encode. It also needs a decision on whether LASS's stage 1 keeps the original encoder. C will be fixed after A and B, on validation results only.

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
