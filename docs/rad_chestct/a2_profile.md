# Phase A2: dataset profile and preprocessing compatibility

**Date:** 13 December 2026
**Inputs:**
- metadata for all 3,630 accessible scans;
- 10 sample volumes from **train/valid only** (7 `trn`, 3 `val`), chosen to cover:
  - GE and Siemens scanners;
  - thin slices (0.6/0.625 mm) and thick slices (1.25, 1.5 and 5 mm);
  - the longest and shortest scans along the body axis.

Test volumes were not used for any decision here.

**Outputs (git-ignored):** `outputs/rad_chestct/a2_profile/`, containing `profile.csv`, `summary_median.csv`, montages, and the orientation figures `orientation_raw.png`, `orientation_flipped.png` and `pipeline_vs_ctrate.png`.

## Result in one line

RAD-ChestCT volumes go through the **unchanged** CT-RATE preprocessing pipeline. The only addition is a loader that reverses all three axes. All 10 samples pass the existing QC. Nothing in the CT-RATE pipeline was changed.

## 1. File format and orientation

- Each `.npz` holds one key, `ct`: int16 HU at 0.8 mm isotropic, already resampled by the provider.
- **Axis order in the file:** superior→inferior, anterior→posterior, patient right→left. This is the usual radiological display.
- **Our cache convention:** (Z, Y, X) in RAS+, i.e. inferior→superior, posterior→anterior, patient left→right.
- **The two are related by reversing all three axes.** That is a z flip plus a 180° in-plane rotation, not a mirror.
- **How this was checked:**
  1. Visual comparison against a CT-RATE cache volume: lung apex, spine and table side.
  2. A numeric left–right test: the liver-density soft tissue below the lungs falls on the high-X half in 10 of 12 CT-RATE volumes. In all 5 RAD volumes checked, it falls on the low index of axis 2 before the flip.
- **Code:**
  - `src/ct_preprocessing/rad_npz_loader.py` holds the loader;
  - `loaders.py` detects `.npz` files as format `rad_npz`;
  - `tests/preprocessing/test_rad_npz_loader.py` tests it.

## 2. Intensities

- **The provider clipped HU to [−1000, +1000].** This loses nothing the model sees, because DALE-CT-2S clips its input to [−997, 888] HU anyway.
  - Below −1000: CT-RATE is floored at −1024, so the difference is only in values the encoder clips.
  - Above +1000: only 0.005–0.15% of voxels are at the cap. These are bone cortex and metal, which the encoder clips at 888.
- **Background:** air and padding outside the body is about −925 HU on average in the processed cache for both datasets.

## 3. Comparison in cache space (what the encoder receives)

The comparison uses 10 RAD samples against 60 random CT-RATE cache volumes. Values are medians. Body = voxels above −500 HU, clipped to the encoder range.

| | CT-RATE | RAD-ChestCT | Note |
|---|---:|---:|---|
| Slices after preprocessing | 232 | 206 | RAD range 130–467 |
| Body share of the 224×224 frame | 0.54 | 0.55 | same framing after the crop |
| Lung share | 0.20 | 0.17 | |
| Body HU p50 | 1 | −26 | |
| Body HU p95 | 210 | 178 | |
| Body HU p99 | 678 | 510 | both non-contrast; likely sharp-kernel overshoot at bone in CT-RATE (checked in A3) |
| Lung sharpness (mean \|Laplacian\|) | 207 | 136 | **RAD is smoother** (CT-RATE 10–90%: 133–250) |

## 4. Whole-dataset metadata (3,630 scans)

- **Protocol:** all non-contrast chest CT (3D-MIP protocol).
- **CT-RATE is non-contrast too.** Its metadata has no contrast field, so this was measured from the scans: the soft-tissue p75 in the heart region is about 60 HU in 300 CT-RATE cache volumes. Only 1% of train scans and 0% of test-pool scans are above 120 HU, against about 45 HU in RAD. Contrast is therefore not a domain difference.
- **Reconstruction kernel:** about 95% soft/standard (GE STANDARD 2,114 scans, Siemens B31f 1,334 scans). Only a few are sharp (BONE 29, B70f/B80f 5).
  - Our CT-RATE training ingest preferred the **sharp** reconstruction of each train scan, plus a 1,000-scan soft set.
  - This kernel difference is the most likely main domain gap. Phase A3 will quantify it, and the Phase-1 kernel-gap finding points the same way.
- **Slice thickness:** 0.6/0.625 mm in 3,456 scans. 1–5 mm in 172 scans (4.7%), of which 50 are 5 mm. The share of thick scans is similar across splits (test 3.6%, train 5.3%, valid 4.0%).
- **Body-axis extent** (final slices × 0.8 mm): RAD p1/p50/p99 = 245/321/400 mm, against CT-RATE 255/336/404 mm.
  - Only 4 RAD scans exceed 450 mm. These are chest–abdomen–pelvis studies; e.g. trn13603 is 700 mm and gives 467 cache slices.
- **Geometry:** no gantry tilt. 136 scans have unequal slice spacing; the provider's resampling to 0.8 mm already handled these.

## 5. Decisions for A5, fixed now before any test-set use

1. **Preprocessing:**
   - CT-RATE `preprocess` settings unchanged: 1.5 × 0.75 × 0.75 mm, crop, stretch to 224, version `m1-v3`.
   - Applied through the `rad_npz` loader.
   - RAD cache files go to a **separate** folder, `data/rad_chestct/cache/`, so the restricted data stays together and can be removed in one step.
2. **Inclusion:** every scan that passes the existing QC (thresholds unchanged).
3. **Pre-specified subgroups,** reported separately but not excluded:
   - slice thickness ≥ 1 mm;
   - body-axis extent > 450 mm;
   - Siemens vs GE.
4. **Thresholds and calibration** are chosen on RAD **valid**, never on test.

## 6. Housekeeping

- The 11 sample volumes (~0.9 GB, including `tst34780` from A1) are kept until A3 is done, then deleted.
- A3 works on the saved preprocessed copies (`montages/*_cache.npy`).
- **Download speed:** Zenodo serves about 0.4 MB/s per connection. With 8 parallel downloads (`zenodo_fetch.py --workers 8`) the total is about 2.4 MB/s, so the 360 test volumes take roughly 3.5 hours.
