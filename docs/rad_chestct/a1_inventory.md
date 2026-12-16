# Phase A1: RAD-ChestCT inventory, storage plan and compliance

**Date:** 13 December 2026
**Record:** Zenodo 6406114, "RAD-ChestCT Dataset" (restricted access, granted)

## 1. What the record contains (verified via the Zenodo API)

| Item | Value |
|---|---|
| Files | 3,637: 3,630 `.npz` volumes + 7 CSVs |
| Total size | 297.4 GB (volumes); the CSVs are 83 MB |
| Volume size | median 78 MB, range 5.5–195 MB |
| Checksums | md5 for every file, given by the record |

The accessible volumes are a **subset**. The metadata CSVs describe all 35,747 scans,
but only 3,630 volumes are in the record. These are the scans named in `Summary_3630.csv`.

| Prefix | Subset | Volumes | Patients | Size |
|---|---|---:|---:|---:|
| `trn` | imgtrain | 2,286 | 2,114 | 187.5 GB |
| `val` | imgvalid_a | 984 | 616 | 80.9 GB |
| `tst` | imgtest_a/b/c/d | 360 (118/84/91/67) | 342 | 28.9 GB |

- **Patient separation:** 3,072 patients in total, and no patient appears in more than one subset.
- **Labels:** every volume has a row in its split's label file (2,286 / 984 / 360), and every label row has a volume.
- **Label vocabulary:** 84 abnormalities × 52 locations, giving 4,368 columns (`abnormality*location`).
- **Not separate patient-level splits:** `imgtest_a…d` are four parts of one test set.

### Scan characteristics (from the metadata, 3,630 scans)

- **Protocol:** essentially all are "CT chest without contrast with 3D MIPs" (3,628 of 3,630).
- **Manufacturer:** GE 2,145 scans, Siemens 1,485.
- **Slice thickness:** median 0.625 mm, maximum 5 mm. Thin slices are the norm, as with CT-RATE.
- **Provider preprocessing:** the volumes are already resampled to **0.8 mm isotropic**, with about 403 slices and an in-plane size of about 443 × 443.
- **Intensities are clipped to [−1000, 1000] HU** (checked on `tst34780.npz`: int16, key `ct`). CT-RATE is floored at −1024 and is **not** capped at +1000.
- Phase A2 must check two things:
  - whether this cap changes what the encoder sees;
  - the axis order and orientation.

## 2. Storage plan: never hold the whole record

Free disk on 13 Dec 2026 was **42 GB** of 913 GB, so the 297 GB record cannot be stored.

The plan streams the volumes in small batches through the same steps as the CT-RATE ingest pipeline:

> fetch a batch (about 20 volumes, ~1.6 GB) → check md5 → preprocess into our cache format → encode → **delete the raw `.npz`**

`scripts/rad_chestct/zenodo_fetch.py` resumes interrupted fetches and stops above a free-disk floor (`--min-free-gb`, default 15).

| Stage | Needs | Disk kept |
|---|---|---|
| A2 profile | ~10 sample volumes | under 1 GB, deleted afterwards |
| A5 zero-shot | **test only**, 360 volumes | preprocessed cache ~15 GB (~40 MB/scan); raw files deleted per batch |
| A5 thresholds | validation, 984 volumes, for thresholds and calibration (never test) | embeddings / LASS slices only; raw files deleted |
| A6 head adaptation (A, B) | train + validation embeddings | embeddings only |
| A6 LoRA (C) | volumes during training | only a patient subset (e.g. 10–25%), cached and then removed |

The 4,368 location columns are kept only in the label CSVs. The models use only the mapped abnormality-level labels (Phase A4).

## 3. Compliance notes

- **Licence:** CC BY-NC-ND 4.0 plus the access agreement. The recipient must not share, disclose or transfer the data, or allow access to it.
- **Storage:** scans, labels, metadata, embeddings, predictions and checkpoints all live under `data/rad_chestct/` and `outputs/rad_chestct/`, both of which are git-ignored. Nothing from them is committed or pushed.
- **No uploads:** no RAD-derived file goes to a public service.
  - That includes artifacts, Hugging Face and GitHub.
  - The demo app shows no RAD scans or per-scan outputs unless the team decides it is covered by the agreement. Aggregate metrics in the thesis are fine.
- **Weights:** RAD-adapted weights (Phase A6) are not shared or published. Ask the provider first if that is ever needed.
- **Access token:**
  - It is kept in `~/.config/zenodo/token` (mode 600) or `$ZENODO_TOKEN`, and never in the repo, logs or the manifest.
  - The copy in the uploaded `Rad-ChestCT-Dataset.txt` should be deleted or kept private.
  - If it was ever shared more widely, rotate it on Zenodo.
- **Authorised users:** to be confirmed by the team. This is plan step 1 and is still open.

## 4. Files

| Path | What |
|---|---|
| `data/rad_chestct/manifest/zenodo_files.csv` | key, size, md5, url, status for all 3,637 files (git-ignored) |
| `data/rad_chestct/metadata/*.csv` | the 7 CSVs, md5-verified (git-ignored) |
| `data/rad_chestct/volumes/` | transient raw volumes (git-ignored, emptied after each batch) |
| `outputs/rad_chestct/a1_inventory/record.json` | raw API listing (git-ignored) |
| `scripts/rad_chestct/zenodo_fetch.py` | inventory / fetch / verify / resume |
