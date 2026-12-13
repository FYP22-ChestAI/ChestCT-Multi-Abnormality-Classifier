# RAD-ChestCT and NHRD Research Plan

**Project:** Resource-Efficient Multi-Abnormality Chest CT Classification and Local Adaptation   
**Plan status:** Proposed experimental plan  
**Last updated:** 11 December 2026

---

## 1. Research direction

The research will investigate whether a resource-efficient chest CT classification pipeline can retain classification performance while processing substantially fewer slices, and how the pipeline behaves across different CT domains.

The work is divided into two independent research branches:

1. **Public-to-public experiments:** CT-RATE model evaluation and adaptation experiments using RAD-ChestCT.
2. **Public-to-local experiments:** CT-RATE model evaluation and, if justified, local adaptation using NHRD scans after they are received and approved for research.

**Important separation:** RAD-ChestCT-adapted model weights will not be used as the starting point for NHRD experiments. The NHRD branch will start independently from the original CT-RATE-trained model. This reflects the intended hospital-facing use case and avoids relying on a CT-RATE → RAD-ChestCT → NHRD training chain.

RAD-ChestCT experiments can inform the research methodology, but they do not establish that an RAD-adapted model is suitable for NHRD deployment.

## 2. Existing CT-RATE research baseline

The current primary method is:

**LASS + Query MIL using CLS features, trained with five random seeds.**

Current reported CT-RATE test results:

| Method | Test macro AUROC |
|---|---:|
| Full slices + Query MIL (CLS) | 0.8348 |
| LASS (~22 slices) + Query MIL (CLS) | 0.8314 |
| Difference (LASS − full slices) | −0.0034 |

The current interpretation is that LASS retains comparable classification performance to the full-slice Phase-2 recipe while reducing the number of processed slices to approximately 10%. It does not establish that LASS is more accurate than full-slice processing.

The heterogeneous four-head ensemble is a separate supplementary experiment. It should not replace the primary five-seed LASS + Query MIL method in the main comparisons.

Keep the existing CT-RATE model checkpoints, preprocessing configuration, label definitions, and test results documented and unchanged for reproducibility.

## 3. Branch A — RAD-ChestCT public-to-public experiments

### Phase A1. Dataset access, inventory, and compliance

Before downloading or processing the dataset:

- Review the access agreement and applicable license terms.
- Confirm who is authorized to access the files.
- Keep the dataset, labels, metadata, derived data, embeddings, predictions, and checkpoints access-controlled.
- Do not upload restricted data to public services or repositories.
- Do not redistribute scans, labels, embeddings, checkpoints, or derived data.
- Ask the dataset provider for clarification before publishing or sharing trained weights, derived artifacts, or any material whose redistribution status is unclear.
- Keep access tokens and credentials private and out of source control.

Create a local inventory of the files made available by the authorized record. The screenshot of the record shows a file collection of approximately 297.4 GB and includes:

- `CT_Scan_Metadata_Complete_35747.csv`
- `Extrema_35747.csv`
- `imgtest_Abnormality_and_Location_Labels.csv`
- `imgtrain_Abnormality_and_Location_Labels.csv`
- `imgvalid_Abnormality_and_Location_Labels.csv`
- `Indications_35747.csv`
- `Summary_3630.csv`
- Individual `.npz` CT volumes

These names and the displayed total are based on the record screenshot; verify the actual accessible inventory before planning storage or processing.

**Download strategy:**

1. Check for a record-level “Download all” option.
2. If unavailable, use an authorized bulk-download method supported by the record, such as its authenticated API or command-line download mechanism.
3. Download metadata and label CSV files first.
4. Download scan volumes in manageable batches rather than manually clicking every file.
5. Maintain a manifest with filename, expected size, download status, checksum, and verification status.
6. Verify checksums where supplied by the record.
7. Resume interrupted downloads rather than restarting completed files.
8. Confirm adequate storage before downloading the full collection.

Do not assume that the 3,630-scan summary file means the accessible volume collection contains exactly 3,630 scans. Reconcile the metadata, label files, and actual volume inventory.

**Deliverable:** Dataset inventory, download manifest, storage estimate, and compliance notes.

### Phase A2. Dataset understanding and preprocessing compatibility

Inspect the metadata and a small authorized sample before processing the full collection.

Investigate:

- Number of scans and patient identifiers.
- Official training, validation, and test splits.
- Patient overlap between splits.
- Volume dimensions and number of slices.
- Voxel spacing and slice thickness, where available.
- Image orientation and slice ordering.
- HU value range and intensity distribution.
- Padding and background characteristics.
- Reconstruction information, where available.
- Missing, corrupted, or unusual volumes.
- Label definitions, label prevalence, and uncertainty.

Compare RAD-ChestCT preprocessing with the established CT-RATE pipeline. Do not silently change the existing CT-RATE pipeline solely to make the datasets look similar.

Check whether differences in intensity, geometry, interpolation, cropping, or padding could affect the comparison. Perform comparisons in a consistent physical and intensity space where possible.

**Deliverable:** Dataset profile and preprocessing compatibility report.

### Phase A3. CT-RATE versus RAD-ChestCT domain-gap analysis

Compare the two public datasets using consistent measurements.

Suggested analyses:

- HU histograms and selected HU percentiles.
- Lung-region intensity distributions.
- Image sharpness and high-frequency characteristics.
- Noise estimates.
- Voxel spacing and slice-thickness distributions.
- Volume dimensions and slice counts.
- Body area, lung area, and lung-volume measurements where reliably available.
- Padding and background characteristics.
- Reconstruction characteristics where metadata supports them.

Separate acquisition and reconstruction differences from differences introduced by preprocessing.

Do not infer scanner or reconstruction properties that are not supported by metadata or image evidence.

**Deliverable:** Domain-gap tables, plots, and a concise interpretation of the differences.

### Phase A4. Label mapping

The existing CT-RATE model predicts 18 abnormalities. RAD-ChestCT has a different and larger label vocabulary.

Create a documented mapping between the existing CT-RATE output labels and RAD-ChestCT labels.

For each candidate mapping, record:

- CT-RATE label.
- RAD-ChestCT label or labels.
- Definition and scope of each label.
- Whether the mapping is exact, conditional, or unsuitable.
- Positive and negative counts in each split.
- Any ambiguity or label-quality concern.

Do not automatically treat related clinical terms as equivalent. For example, a broad opacity label must not automatically be mapped to a more specific imaging finding.

Start with only defensible shared labels. Exclude ambiguous mappings from the primary evaluation and document exclusions.

RAD-ChestCT report-derived labels are weak labels, not equivalent to independently clinician-verified ground truth. Reflect this limitation in the thesis.

**Deliverable:** Version-controlled label mapping and label prevalence report.

### Phase A5. Zero-shot external evaluation

This is the first major RAD-ChestCT model experiment.

Evaluate the existing CT-RATE-trained models on RAD-ChestCT without retraining or adapting them on RAD-ChestCT.

Primary comparison:

| Model | Slice input | Aggregator |
|---|---|---|
| Full-slice baseline | All eligible slices | Query MIL, CLS |
| Proposed resource-efficient method | LASS-selected slices (~22; approximately 10%) | Query MIL, CLS |

Use the same eligible RAD-ChestCT scans for both models. Apply compatible preprocessing and the documented shared-label mapping.

Where feasible, also evaluate the corresponding ABMIL models as secondary comparisons. Do not make the heterogeneous four-head ensemble the primary method.

Report:

- Number of evaluated scans and patients.
- Number of shared labels evaluated.
- Macro AUROC and macro AUPRC.
- Per-label AUROC and AUPRC.
- Sensitivity and specificity at thresholds selected without using the test set.
- Calibration measures, if the evaluation protocol supports them.
- Number and proportion of slices processed.
- Encoder FLOPs or another clearly defined compute measure.
- Inference time under a documented hardware and batching setup.
- Confidence intervals and appropriate paired comparisons.

Keep the RAD-ChestCT test split untouched during all model and threshold selection.

**Research question:** Does LASS retain its resource-efficiency and classification performance on an independent public CT dataset?

Possible interpretations:

- Similar performance for full-slice and LASS models: evidence that the slice-selection approach transfers to this dataset.
- Performance reduction for both models: evidence of a broader domain gap.
- Larger reduction for LASS: possible sensitivity of slice selection to domain characteristics.
- Smaller reduction for LASS: a potentially interesting robustness observation requiring further analysis.

Do not assume any of these outcomes in advance.

**Deliverable:** Zero-shot external evaluation report.

### Phase A6. RAD-ChestCT adaptation experiments

This is a separate public-to-public adaptation study. It does not feed into the NHRD model branch.

Only begin after completing and documenting the zero-shot evaluation.

Use the official RAD-ChestCT training and validation partitions for adaptation and model selection. Keep the official test partition untouched until the experimental configuration is finalized.

Compare a limited set of adaptation strategies:

| Experiment | Adapted components | Purpose |
|---|---|---|
| A | Classification layer only | Minimum adaptation baseline |
| B | Query MIL aggregator and classifier | Adapt the aggregation and decision layers |
| C | LoRA in selected encoder layers plus head | Lightweight visual representation adaptation |

Use the same label mapping and evaluation definitions as the zero-shot study.

Investigate limited-data adaptation using patient-level subsets of the RAD-ChestCT training data, for example:

- 1%
- 5%
- 10%
- 25%
- 50%
- 100%

These are proposed sampling levels, not guaranteed feasible sample sizes. Check class availability and patient counts before finalizing them. Repeat random patient-level sampling where feasible and report the sampling procedure.

Compare full-slice and LASS input where compute and experiment scope allow. This will show whether resource-efficient inference remains useful after adaptation.

Report training cost, trainable parameters, inference cost, and performance. Avoid comparing adaptation strategies with inconsistent data splits or label definitions.

**Research question:** How much target-domain training data and how much model adaptation are needed to improve performance on RAD-ChestCT?

**Deliverable:** RAD-ChestCT adaptation and data-efficiency report.

### Phase A7. RAD-ChestCT conclusions

Summarize:

- Whether the CT-RATE model generalizes zero-shot to RAD-ChestCT.
- Whether LASS retains its computational advantage and classification performance.
- Which abnormalities transfer well or poorly.
- Whether the observed domain gap helps explain performance changes.
- Whether lightweight adaptation improves performance.
- How much RAD-ChestCT data is needed for the measured adaptation benefit.
- Limitations arising from weak labels, label mapping, and dataset differences.

Keep conclusions specific to the public-to-public experiments.

## 4. Branch B — NHRD public-to-local experiments

**Status: Pending. NHRD CT scans have not yet been received.**

Do not schedule NHRD model evaluation or adaptation as an active experiment until the CT scans are received and the relevant approvals, data agreements, and access arrangements are in place.

When NHRD scans become available, begin a separate branch from the original CT-RATE-trained model.

### Phase B1. NHRD data readiness

After receiving authorized scans:

- Confirm scan inventory and patient-level identifiers.
- Confirm scan-to-report linkage.
- Review available acquisition and reconstruction metadata.
- Check scan protocols, including slice thickness and contrast status.
- Identify missing or inconsistent metadata.
- Confirm the approved data storage and processing environment.
- Confirm the permitted research use and access permissions.
- Work with clinical advisors to establish the available label-review process.

Keep different acquisition protocols distinguishable. Do not casually mix thin-slice HRCT, routine thicker-slice CT, and angiographic studies without accounting for their differences.

### Phase B2. Local domain-gap analysis

Compare NHRD with CT-RATE using the established analysis framework:

- HU distribution.
- Noise and sharpness.
- Voxel spacing and slice thickness.
- Padding and image dimensions.
- Lung and body measurements.
- Reconstruction and protocol differences.

Use the RAD-ChestCT analysis as a methodological reference, not as a source of model weights for NHRD.

### Phase B3. Independent CT-RATE-to-NHRD evaluation

Use the original CT-RATE-trained model as the starting point.

Evaluate:

- Full-slice baseline.
- LASS + Query MIL (CLS), five-seed primary method.
- Per-finding performance for labels that can be reliably established.
- Resource use and inference cost.

Use clinician-reviewed labels where available. Distinguish report-derived weak labels from clinician-verified labels.

### Phase B4. Minimum local adaptation

If the amount and quality of NHRD data permit, compare:

- Zero-shot CT-RATE model.
- Classifier-only adaptation.
- Query MIL head adaptation.
- LoRA adaptation.
- Full fine-tuning only if justified by data and compute.

Use patient-level separation and avoid leakage between adaptation, validation, and evaluation data.

Investigate how much local data is needed to obtain a useful improvement. Report uncertainty and limitations, especially where sample sizes are small.

### Phase B5. Hospital-facing assessment

Before any hospital use, assess:

- Per-finding sensitivity and specificity.
- False-positive and false-negative patterns.
- Calibration and uncertainty handling.
- Performance across acquisition protocols.
- Inference time and hardware requirements.
- Failure cases requiring clinician review.
- Data governance, security, and operational requirements.

The model is intended as a decision-support tool, not a replacement for clinicians. Any deployment or prospective use requires the appropriate hospital, ethics, and institutional approvals.

## 5. Explicit separation of the two branches

| Item | RAD-ChestCT branch | NHRD branch |
|---|---|---|
| Starting model | Original CT-RATE model | Original CT-RATE model |
| Main purpose | Public-to-public generalization and adaptation | Public-to-local evaluation and adaptation |
| RAD-adapted weights used? | Used only within RAD experiments | **No** |
| Data availability | Access granted; inventory/download to verify | CT scans not yet received |
| Start condition | After access, inventory, and compliance checks | After scans are received and approvals/access are confirmed |
| Evaluation labels | Mapped RAD report-derived labels | Available local labels, preferably clinician-reviewed |
| Intended conclusion | Public-domain transfer behaviour | Local-domain transfer and minimum local adaptation |

The RAD-ChestCT experiments may inform methodological choices, but the NHRD branch must be independently evaluated from the original CT-RATE-trained model.

## 6. Recommended execution order

| Order | Work | Status |
|---:|---|---|
| 1 | Confirm RAD-ChestCT access terms and authorized users | To do |
| 2 | Check storage and establish bulk-download workflow | To do |
| 3 | Download metadata and label files; inventory the volumes | To do |
| 4 | Inspect dataset structure, splits, labels, and preprocessing | To do |
| 5 | Compare CT-RATE and RAD-ChestCT domain characteristics | To do |
| 6 | Finalize shared-label mapping | To do |
| 7 | Run zero-shot full-slice and LASS external evaluation | To do |
| 8 | Analyze per-label results and compute costs | To do |
| 9 | Run RAD-ChestCT adaptation experiments | To do |
| 10 | Document public-to-public findings | To do |
| 11 | Wait for NHRD CT scans and confirm approvals | Pending external data |
| 12 | Run independent CT-RATE-to-NHRD evaluation | Pending NHRD data |
| 13 | Investigate minimum local adaptation | Pending NHRD data |
| 14 | Complete hospital-facing assessment | Pending results and approvals |

## 7. Immediate next actions

1. **Check the download options:** Look for a record-level bulk download. If unavailable, identify the authorized API or command-line method. Do not manually download thousands of volumes one by one unless no supported bulk method exists.
2. **Download the metadata first:** Obtain the CSV files and inspect their columns, identifiers, split definitions, and label structure.
3. **Create a dataset manifest:** Reconcile scan identifiers across metadata, labels, and `.npz` files before downloading the full volume collection.
4. **Confirm storage capacity:** The record displays approximately 297.4 GB. Allow additional room for extracted data, preprocessing outputs, and temporary files.
5. **Preserve the existing CT-RATE baseline:** Do not retrain or change the primary model before the zero-shot RAD-ChestCT experiment.

## 8. Reporting and reproducibility requirements

For every experiment, record:

- Experiment ID and date.
- Dataset version and split.
- Patient-level inclusion criteria.
- Label mapping version.
- Preprocessing configuration and code version.
- Model checkpoint and seed.
- Training and validation configuration.
- Threshold-selection procedure.
- Test metrics and confidence intervals.
- Hardware, inference time, and compute estimates.
- Deviations, exclusions, and failed runs.

Do not use the test set to select methods, thresholds, or adaptation settings. Keep primary and supplementary experiments clearly separated.

## 9. Expected research contribution

The planned work can support the following research claims, depending on the eventual results:

1. A LASS-based approach can reduce the number of processed CT slices while retaining performance comparable to the full-slice baseline on CT-RATE.
2. The resource-efficiency and generalization behaviour of LASS can be evaluated on an independent public dataset, RAD-ChestCT.
3. Limited-data adaptation strategies can be compared on RAD-ChestCT to investigate public-to-public domain adaptation.
4. The original CT-RATE-trained model can be independently evaluated on NHRD once local data becomes available.
5. The minimum local adaptation required for useful performance can then be investigated using approved NHRD data.

These are research questions and intended contributions, not predetermined findings. Final claims must be based on the completed experiments and their limitations.

---

**Core principle:** RAD-ChestCT is an independent public-to-public evaluation and adaptation study. NHRD is a separate public-to-local evaluation and adaptation study, starting from the original CT-RATE-trained model only after the local scans are received and approved.
