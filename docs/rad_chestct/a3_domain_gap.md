# Phase A3: CT-RATE vs RAD-ChestCT domain gap

**Date:** 13 December 2026
**Space:** every measure is computed on preprocessed cache volumes, i.e. exactly what the encoder receives (1.5 × 0.75 × 0.75 mm, foreground crop, 224 × 224). Measures are converted to physical units using each volume's crop shape.
**Script:** `scripts/rad_chestct/a3_domain_gap.py`
**Outputs (git-ignored):** `outputs/rad_chestct/a3_domain_gap/`, containing `measures.csv`, `summary.csv`, `effect_sizes.csv` and `figures/`.

## Samples

| Group | n | Source |
|---|---:|---|
| CT-RATE train, sharp kernel | 100 | random cached, QC-passed |
| CT-RATE train, soft kernel | 100 | random cached, QC-passed |
| CT-RATE test, sharp kernel | 100 | random, QC-passed |
| CT-RATE test, soft kernel | 100 | random, QC-passed |
| RAD-ChestCT | 68 | 10 A2 samples + 58 random patients, stratified by manufacturer; **train/valid only** |

Before sampling, I checked which CT-RATE files are still on disk:
- about half of the cached CT-RATE train volumes are no longer on disk, so the train groups are drawn only from those still cached;
- test and validation are complete.

The RAD scans were ingested with `scripts/rad_chestct/ingest.py`:
- fetch → preprocess → delete the raw file;
- 68 cached volumes take 1.4 GB, and no raw files are kept;
- no RAD test scan was used.

Effect sizes are Cliff's delta, RAD vs each group (+ means RAD is higher):
- large: |d| > 0.47;
- medium: |d| > 0.33;
- small: |d| > 0.15.

## Findings

### 1. Reconstruction texture is the main gap, and it is a kernel effect

| Median [IQR] | CT-RATE sharp (test) | CT-RATE soft (test) | RAD-ChestCT |
|---|---:|---:|---:|
| Lung \|Laplacian\| | 221 [195, 249] | 115 [103, 132] | 131 [118, 147] |
| Sharpness score (kernel survey) | 227 [203, 247] | 104 [94, 115] | 120 [111, 132] |
| Soft-tissue noise σ (HU, Immerkær) | 24.1 [21.9, 25.5] | 8.4 [7.0, 10.0] | 12.6 [10.5, 15.1] |

**RAD vs CT-RATE sharp:**
- |d| = 0.93–0.99 on all three measures;
- the distributions barely overlap.

**RAD vs CT-RATE soft:**
- RAD is only moderately sharper and noisier (d = +0.39 to +0.70).

**By RAD kernel:**
- GE STANDARD scores 126 and Siemens B31f 114 on the sharpness score;
- these are close to CT-RATE's Siemens Br40f soft kernel (126);
- the 2 RAD BONE scans score 183, closer to sharp.

So RAD looks like CT-RATE's **soft** reconstructions. The model was trained mostly on sharp reconstructions: the train ingest preferred the sharp kernel and added a 1,000-scan soft set.

**Why this points to the kernel, not preprocessing:**
- Both CT-RATE kernels share the same preprocessing, yet they are as far apart from each other as sharp CT-RATE is from RAD.
- RAD goes through an extra interpolation step (the provider's 0.8 mm resample), yet it is not smoother than CT-RATE soft.

### 2. Anatomy and framing are comparable

| Median | CT-RATE (four groups) | RAD | Largest \|d\| |
|---|---|---:|---:|
| Lung volume (L) | 3.9–4.6 | 3.9 | 0.13 |
| Body volume (L) | 21.8–24.4 | 22.3 | 0.22 |
| Lung share of body | 0.18–0.19 | 0.18 | 0.04 |
| Field width (mm) | 350–380 | 358 | 0.36 |
| Pixel size in cache (mm) | 1.40–1.48 | 1.43 | 0.19 |
| Body-axis extent (mm) | 333–342 | 319 | 0.33 |
| Lung HU p50 | −850 to −828 | −826 | 0.14 |

- RAD scans are about 15–20 mm shorter along the body axis (about 10 fewer cache slices). This is a small-to-medium effect.
- Otherwise, the patients' size and lung inflation look alike.
- Lung density is similar once the kernel is accounted for. The low-attenuation fraction (LAA-950) is higher in CT-RATE sharp only because sharp-kernel noise pushes lung voxels below −950.

### 3. Intensity differences: partly kernel, partly population

| Body HU percentile | CT-RATE test sharp | CT-RATE test soft | RAD |
|---|---:|---:|---:|
| p50 | −2.5 | 10 | −19 |
| p95 | 226 | 222 | 182 |
| p99 | 700 | 624 | 564 |
| Voxels at encoder clip (≥ 888 HU) | 0.27% | 0.15% | 0.10% |

- **High tail (p99 and voxels at the encoder clip):** largest vs sharp (d ≈ −0.6 to −0.8), so it is mostly sharp-kernel overshoot at bone.
- **Soft-tissue median (p50):** lower in RAD even vs CT-RATE soft (d ≈ −0.3 to −0.4). One possible cause is more body fat in the US population, but this is **not established** by these data.
- Contrast is not a factor: both datasets are non-contrast (A2).

### 4. Differences introduced by preprocessing, with no effect on the model

| Difference | Cause | Effect on the model |
|---|---|---|
| More frame pixels at ≤ −1000 (RAD 0.118 vs CT-RATE 0.066–0.098) | the provider's [−1000, 1000] clip turns all outside air into exactly −1000 | none: the encoder clips at −997 |
| Small steps at −500 / −400 in the histograms | the body and lung mask thresholds used for the measures | none: a measurement artefact |

## What this means for A5 (fixed before any test use)

1. **Use CT-RATE test performance by kernel as the reference point.** The CT-RATE test pool contains both kernels. Model performance on CT-RATE test-soft scans is the in-domain reference that best matches RAD's texture. Reporting both lets A5 separate the kernel shift from the dataset shift:
   - CT-RATE test-sharp → CT-RATE test-soft: kernel shift only;
   - CT-RATE test-soft → RAD: everything else.
2. **Do not report a RAD sharp-kernel subgroup.** It has too few scans: BONE and B70f/B80f together are about 1% (≈ 34 scans in total, about 4 in test).
3. **LASS operates on scans that are about 10 slices shorter.** It picks a fixed number of slices (K ≈ 22) per scan, so its relative coverage is slightly higher on RAD. This needs no change.
4. **Planned extension (A5):**
   - measure the gap in encoder-embedding space, using a domain classifier and the distance between the CT-RATE and RAD embedding distributions, with the same sharp/soft split;
   - this needs the encoder run on RAD, which A5 does anyway.
5. **Kernel adaptation in A6:** if the zero-shot drop on RAD resembles the CT-RATE sharp → soft drop, kernel-aware adaptation is the most targeted option. LoRA on soft-kernel data is that option.
