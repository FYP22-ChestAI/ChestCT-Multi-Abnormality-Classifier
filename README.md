# ChestCT-Multi-Abnormality-Classifier

Part of the ChestAI project (Resource-Efficient Multi-Abnormality Chest CT
Classification and Local Adaptation). This repo currently holds the **CT
preprocessing pipeline**: it turns raw chest CT -- the public **CT-RATE** dataset and
the local **NHRD** hospital DICOM data -- into a compact, model-ready cache of
Hounsfield-unit volumes plus a manifest with frozen patient-level train / val / test
splits. It also holds the **model side** that consumes that output (`ct_model`):
stage 2, a swappable 2D slice encoder (DALE-CT-2S first) that writes per-slice
embeddings; stage 3, MIL aggregation of those embeddings (gated ABMIL now, query-based /
QGMIL later); stage 4, the 18-abnormality classifier; plus experiment records and optional
per-label evidence (which slices, and where in them). Report-to-label extraction lives in a sibling repo in this GitHub
organization (`ChestCT-Report2Label`).

The pipeline processes data in chunks (fetch → preprocess → delete the raw data), so
datasets far larger than the server's disk can be handled unattended, and it can be
stopped and resumed at any time.

| Read this | For |
|---|---|
| **[docs/preprocessing/README.md](docs/preprocessing/README.md)** | **How to run the pipeline**: setup, the scripts and their arguments, CT-RATE and NHRD walkthroughs, running unattended, config, troubleshooting |
| [docs/preprocessing/data_contract.md](docs/preprocessing/data_contract.md) | What the pipeline produces (cache and manifest format) and why: the agreement with the model code |
| **[docs/model/README.md](docs/model/README.md)** | **How to run the model side**: stage 2 (encode), stages 3-4 (train, evaluate, compare), evidence |
| [docs/model/architecture.md](docs/model/architecture.md) | Stages 2-4 and why they are built this way: store format, ABMIL, imbalance, evaluation, evidence, roadmap |

## Quickstart

```bash
python -m pip install -e ".[dev]"
```
```bash
python scripts/preprocessing/make_worklist.py        # CT-RATE: plan the run "train-sharp"
```
```bash
python scripts/preprocessing/ingest.py --source ctrate --run train-sharp --max-chunks 1   # calibration run
```

Then the full run, merge, QC and split: see the
[pipeline README](docs/preprocessing/README.md). Every script runs with defaults from
`configs/preprocessing.yaml`; any default can be overridden with an argument.

Then stage 2, per-slice embeddings for a run (see the [model README](docs/model/README.md)):

```bash
python -m pip install -e ".[dev,model]"
```
```bash
python scripts/model/check_encoder.py --run train-sharp
```
```bash
python scripts/model/encode_volumes.py --run train-sharp
```

## Demo app (Streamlit)

A read-only browser app for demos and for looking at results. It runs nothing in the background: training,
evaluation and reports run from the scripts above.

```bash
python -m pip install -e ".[ui]"
```
```bash
streamlit run app/main.py
```

- **Overview**: where each phase got to (test macro AUROC of the 5-seed ensemble, Phase 3 at its compute),
  the best model, and the LASS configuration carried forward.
- **Dataset**: scans and patients per split, sharp / soft kernels, scanners, age, slices per scan; how often
  each finding is in the report, findings per scan and which findings appear together; and a viewer for any
  train / validation / test scan (axial, coronal, sagittal at the scan's real proportions) with its report
  labels and a button to predict it.
- **Compare models**: pick any trained models and compare them on the test or validation split: overall
  metrics (on test the seed ensemble, as in the progress reports, with single seeds as ticks), per finding,
  by scanner kernel (sharp vs soft), the clinical operating point (false alarms per scan vs sensitivity), and
  training curves.
- **Slice selection**: Phase 3 (LASS and every comparator, 174 configurations): accuracy against compute,
  every method at one budget with 95 % CIs, the Phase-3 targets, the best of each family per budget, and the
  full table. Read from the newest `outputs/reports/<version>/data.json` (the Phase-3 report's numbers).
- **Criteria**: the per-finding clinical gate of any model, the Phase-2 gate against the Phase-1 baseline
  (`ct_model.clinical.phase_gate`), and the Phase-3 targets against Phase 2.
- **Predict a scan**: pick a model (one seed, or the ensemble of its seeds) and any validation or test scan.
  The model runs live on the scan's stored slice embeddings, and shows present / uncertain / absent for
  all 18 findings next to the report labels, then which slices drove each finding (with Grad-CAM inside
  the top slices on a GPU). The ensemble output is exactly what the clinical report gives for that scan.

Everything is read from `outputs/experiments/`, so newly trained models appear by themselves. Live
prediction needs the model's embedding store under `data/embeddings/` and the HU cache. Models whose
store is not on the machine are left out of **Predict a scan**.

- **GPU**: live use of the server's GPU (busy %, memory, temperature, power, the last 15 minutes as a
  chart) and which processes of any user hold GPU memory, refreshed every 2 seconds.

Predictions run on the CPU (~30 ms a scan), so the app holds no GPU memory next to training jobs.
Grad-CAM borrows the GPU for a few seconds when at least 2.5 GB are free, and otherwise runs on the CPU
(~20 s).

On the server the app runs all the time at http://10.8.100.18:8501 (reach it over the VPN):
`app/serve.sh` starts it in the tmux session `demo_app` and starts it again whenever it stops, and the
cron `@reboot` job (`outputs/jobs/autostart.sh`) starts that session after every reboot. After pulling new
code, restart it with `pkill -f "streamlit run app/main.py"` (it comes back within 5 s); stop it for good
with `tmux kill-session -t demo_app`. Its log is `outputs/jobs/demo_app.log`.

## Project layout

```
configs/preprocessing.yaml        all defaults (paths, sources, ingest, split, preprocess, QC)
configs/model/                    encode.yaml (stage-2 defaults), clinical.yaml (clinical evaluation), encoders/<name>.yaml (one backbone each),
                                  experiments/<name>.yaml (stages 3+4: ABMIL, per-label ABMIL, mean-pool baseline)
docs/preprocessing/               README.md (how to run) and data_contract.md (what comes out)
docs/model/                       README.md (how to run stage 2) and architecture.md (stages, store format, roadmap)
src/ct_preprocessing/             the package
  pipeline.py                     the ONE shared core: load -> calibrate -> resample -> crop -> resize -> QC
  loader.py, dicom_loader.py,     NIfTI / DICOM loaders -> one standardised Volume (RAS+, real HU)
  loaders.py
  spacing.py, crop.py, resize.py  the transformation steps (optional GPU path)
  quality.py                      automatic QC checks + montage images
  preprocess.py                   preprocess_one: saves the cache + fingerprint sidecar
  manifest.py                     manifest rows (CT-RATE and folder builders); no labels, no split
  config.py                       typed config loading, with validation
  runs.py                         runs: one folder per worklist, sharing one cache
  kernels.py                      sharp / soft kernel classes (configs/kernel_classes.csv)
  cache_record.py                 the cache remembers its preprocessing settings
  inference.py                    run_inference: the same core for one scan or a batch, nothing saved
  ingest/                         the chunked ingest engine
    worklist.py, ctrate.py          CT-RATE: what to fetch, and fetching it from Hugging Face
    archives.py                     NHRD: .zip/.tar archives from Drive (rclone) or a folder
    engine.py                       the resumable ingest loop, disk guard, preprocessing batches
    merge.py, splits.py, state.py   merge, frozen patient-level splits, resume markers
    labels.py                       CT-RATE / NHRD labels, joined into the manifest at merge time
src/ct_model/                     the model side (stages 2-4)
  encoders/                       stage 2: SliceEncoder interface, HU input transforms, timm ViT backbones, LoRA (TODO, phase 2)
  embeddings/                     the embedding store (derived, fingerprinted) and the encode loop
  data/                           manifest -> volume records, slice samplers, datasets (HU slices, embedding bags)
  aggregators/ heads/ models/     stage 3 (ABMIL, mean pool; query MIL TODO) and 4 (linear head), composed
  training/                       experiment config, losses, metrics, trainer, evaluation, experiment records
  explain/                        optional evidence: exact slice contributions, in-slice Grad-CAM
  clinical/                       clinical evaluation of every phase: operating points from val, false labels /
                                  missed findings per scan, sharp-vs-soft decision changes, calibration, label gate
scripts/preprocessing/            make_worklist.py, ingest.py, merge_manifests.py, qc_report.py, assign_splits.py,
                                  make_kernel_table.py, kernel_survey.py
scripts/model/                    encode_volumes.py, check_encoder.py, train_mil.py, evaluate_mil.py,
                                  clinical_report.py, summarize_experiments.py, explain_volume.py
app/                              Streamlit demo app: catalog.py (models), scan.py (live prediction), charts.py,
                                  views/ (Overview, Compare models, Predict a scan)
tests/preprocessing/, tests/model/, tests/ui/  pytest, synthetic data and fake backends: no download or network needed
notebooks/                        Colab notebooks for trying the pipeline on a small sample; encoder_embeddings_report,
                                  experiments_report, clinical_report, evidence_viewer
```

## Setup notes

`pip install -e ".[dev]"` installs everything needed to run and test. Optional extras:
`".[torch]"` for GPU resampling, `".[dicom-codecs]"` if the DICOM files are compressed,
`".[model]"` (torch, timm, safetensors) for the model side.
CT-RATE needs your own Hugging Face login and NHRD needs an rclone remote for Drive;
both are explained in the [pipeline README](docs/preprocessing/README.md#setup).

## Notes for whoever builds the model side

- Read [docs/preprocessing/data_contract.md](docs/preprocessing/data_contract.md)
  first: it defines the cache and manifest you consume.
- **The cache is raw int16 HU, one channel.** Windowing (e.g. the 3-channel lung / soft
  tissue / all-tissue convention) is the model code's job; the data contract has a
  ready snippet and the agreed window ranges.
- Use only manifest rows with `split` in `train` / `val` / `test`.
- `configs/preprocessing.yaml` is the single source of truth for every tunable number.
  Do not hard-code spacing or size values elsewhere.
