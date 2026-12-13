# Phase A4: CT-RATE → RAD-ChestCT label mapping (v1)

**Date:** 13 December 2026. The mapping was fixed **before** any model was run on RAD-ChestCT.

| File | What |
|---|---|
| `configs/rad_chestct/label_map_v1.yaml` | the mapping, versioned: a change becomes v2 |
| `scripts/rad_chestct/label_map.py` | applies the mapping |
| `data/rad_chestct/labels/v1/{train,valid,test}.csv` | git-ignored label files, columns in the model's head order |
| `outputs/rad_chestct/a4_label_map/v1_prevalence.csv` | positives and prevalence per label and split |

## Rules used

1. **How a RAD positive is defined.** RAD labels are *abnormality × location* (84 × 52). A mapped label is positive if any listed abnormality is present at any listed location.
2. **Lung findings are restricted to lung locations.** The lung locations are: lung, left/right lung, the six lobes and zones, subpleural, centrilobular, interstitial and airways. This keeps out, for example:
   - thyroid, adrenal and liver nodules;
   - subcutaneous emphysema.
3. **Related terms are not treated as equivalent.**
   - The broad *opacity* label is not mapped to groundglass, consolidation or any other specific finding.
   - Granuloma is not added to nodule.
   - Bronchiolectasis is not added to bronchiectasis.
4. **Mapping decisions used only definitions and train/valid structure.** That means location co-occurrence and prevalence. Test counts are reported, never used to decide.
5. **Both label sets are weak labels.** Both are extracted automatically from reports, not clinician-verified ground truth: RAD with SARLE, CT-RATE with its own report classifier. This is a stated limitation.

## Mapping

| CT-RATE label | RAD abnormality @ locations | Match | Tier | Test pos. (n = 360) |
|---|---|---|---|---:|
| Cardiomegaly | cardiomegaly | exact | primary | 30 |
| Pericardial effusion | pericardial_effusion | exact | primary | 50 |
| Pleural effusion | pleural_effusion | exact | primary | 73 |
| Lymphadenopathy | lymphadenopathy | exact | primary | 68 |
| Emphysema | emphysema @ lung | exact | primary | 108 |
| Atelectasis | atelectasis @ lung | exact | primary | 115 |
| Consolidation | consolidation @ lung | exact | primary | 49 |
| Bronchiectasis | bronchiectasis | exact | primary | 53 |
| Interlobular septal thickening | septal_thickening | exact | primary | 21 |
| Peribronchial thickening | bronchial_wall_thickening | conditional (synonym) | primary | 39 |
| Lung nodule | nodule ∪ nodulegr1cm ∪ scattered_nod @ lung | conditional | primary | 279 |
| Hiatal hernia | hernia @ diaphragm, esophagus, stomach | conditional | primary | 49 |
| Coronary artery wall calcification | coronary_artery_disease @ heart | conditional | primary | 196 |
| Arterial wall calcification | calcification ∪ atherosclerosis ∪ plaque @ aorta | conditional | primary | 120 |
| Lung opacity | opacity @ lung | conditional | secondary | 193 |
| Pulmonary fibrotic sequela | fibrosis ∪ scarring @ lung | conditional | secondary | 137 |
| Medical material | 13 device and surgical-material labels | conditional | secondary | 122 |
| Mosaic attenuation pattern | none | unsuitable | **excluded** | — |

The result is **14 primary labels** (9 exact, 5 conditional), 3 secondary labels and 1 excluded.

### Why the conditional and secondary labels are classed this way

- **Hiatal hernia → primary.** SARLE codes "hiatal hernia" as hernia at the diaphragm, which holds 10.6% of RAD train/valid scans. Abdominal-wall hernias (location abdomen and others) are excluded. Rare non-hiatal diaphragmatic hernias cannot be separated out and stay in.
- **Coronary artery wall calcification → primary.** On chest CT, RAD's coronary label is almost always coronary calcification or atherosclerosis. Its prevalence is high (54% vs CT-RATE 25%), which fits an older, sicker hospital population. AUROC does not depend on prevalence.
- **Arterial wall calcification → primary.**
  - It is taken at the aorta only, the dominant site.
  - The "heart" location is coronary and is covered by the coronary label; "aortic_valve" is a valve.
  - Calcified branches coded under other_location or abdomen are not counted, so this is a slight undercount.
- **Peribronchial thickening → primary.** "Peribronchial thickening" and "bronchial wall thickening" are used interchangeably in CT reports.
- **Lung opacity → secondary.** Both are umbrella terms whose scope depends on each dataset's labelling rules. Mapping umbrella to umbrella is the least-wrong option, but it is not defensible enough for the primary macro.
- **Pulmonary fibrotic sequela → secondary.** RAD "fibrosis" includes interstitial-lung-disease fibrosis, a different entity from post-inflammatory sequelae.
- **Medical material → secondary.** CT-RATE does not document this label's scope. RAD's version includes surgical clips (many of them abdominal), sutures and staples. Prevalence is 34% vs CT-RATE 10%; it is still 22% with devices only.
- **Mosaic attenuation → excluded.** RAD has no mosaic label. Air trapping is a narrower finding (3% vs CT-RATE mosaic 8%).

## Prevalence

| Label | RAD test | RAD valid | RAD train | CT-RATE test |
|---|---:|---:|---:|---:|
| Coronary calcification | 54% | 58% | 53% | 25% |
| Lung nodule | 78% | 77% | 76% | 45% |
| Arterial wall calcification | 33% | 33% | 32% | 29% |
| Emphysema | 30% | 27% | 27% | 20% |
| Pleural effusion | 20% | 20% | 20% | 12% |
| Pericardial effusion | 14% | 15% | 16% | 7% |
| Consolidation | 14% | 14% | 14% | 19% |
| Lymphadenopathy | 19% | 14% | 17% | 26% |

RAD comes from a tertiary-care population with many oncology patients, and most findings are more common there. This changes AUPRC baselines and calibration, but not AUROC.

**Consequences for A5:**
- report AUPRC next to its prevalence baseline;
- check calibration against RAD valid prevalence, not CT-RATE prevalence.

## Evaluation rules carried into A5

- **Primary macro:** the mean over the **14 primary labels**. Secondary labels are reported per label only.
- **Same comparison on CT-RATE:** the CT-RATE reference is recomputed on the **same 14 labels**, so CT-RATE and RAD are compared like for like.
- **Small labels:** septal thickening (21 test positives) and cardiomegaly (30) will have wide confidence intervals. They stay in the macro but are flagged.
