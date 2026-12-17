# RAD-ChestCT external evaluation (Branch A)

**Start here:** [external_evaluation.md](external_evaluation.md), the complete record of A1–A8 (results, label mapping, limitations, reproducibility).

This folder holds the plan, the status and one write-up per phase. The full plan is in [research_plan.md](research_plan.md).

Branch B (NHRD) is pending: the scans have not been received yet. It will start from the original CT-RATE model, never from RAD-adapted weights.

## Layout

| Path | Committed | What |
|---|---|---|
| `docs/rad_chestct/` | yes | plan, status and phase write-ups (aggregate numbers only) |
| `scripts/rad_chestct/` | yes | fetch, profile, label-map and evaluation scripts |
| `configs/rad_chestct/` | yes | preprocessing and label-mapping configs |
| `data/rad_chestct/{metadata,volumes,manifest}` | **no** | restricted data; raw volumes are transient |
| `outputs/rad_chestct/a1_inventory … a8` | **no** | per-phase results derived from restricted data |

## Status

| Phase | Work | Status |
|---|---|---|
| A1 | Access, inventory, download workflow, compliance | **done**, see [a1_inventory.md](a1_inventory.md); the list of authorised users is still to be confirmed |
| A2 | Dataset profile and preprocessing compatibility | **done**, see [a2_profile.md](a2_profile.md); pipeline unchanged, `rad_npz` loader added |
| A3 | CT-RATE vs RAD-ChestCT domain gap | **done**, see [a3_domain_gap.md](a3_domain_gap.md); RAD matches CT-RATE *soft*-kernel texture, anatomy comparable |
| A4 | Label mapping (18 CT-RATE labels to RAD labels) | **done**, see [a4_label_mapping.md](a4_label_mapping.md); v1 has 14 primary, 3 secondary and 1 excluded label |
| A5 | Zero-shot evaluation: Full vs LASS, both with QMIL | **done**, see [a5_zero_shot.md](a5_zero_shot.md): RAD test macro AUROC 0.770 (Full) / 0.766 (LASS), LASS − Full −0.004 [−0.010, +0.002] at 12% of the compute |
| A6 | Adaptation (head / QMIL / LoRA) and data efficiency | **done**, see [a6_adaptation.md](a6_adaptation.md): RAD test LASS 0.766 → 0.793 after adaptation (+0.027 [+0.017, +0.039]), LASS not shown to differ from Full, LoRA adds nothing measurable over B for LASS |
| A7 | Conclusions | **done**, see [a7_conclusions.md](a7_conclusions.md); PDF progress report in the git-ignored `outputs/reports/rad_chestct/` |
| A8 | Open questions: cause of the drop, selector re-fit, replication on 492 unused scans | **done**, see [a8_remaining_questions.md](a8_remaining_questions.md): gain of adaptation confirmed (+0.022 [+0.016, +0.029] for LASS on 852 scans), selector re-fit gives no gain, about 40% of the drop is a lower ceiling on RAD |

### A5 sub-steps

1. **A5.1** Stream the test volumes through preprocessing and build the cache.
2. **A5.2** Encode them and run full-slice QMIL plus LASS QMIL (5 seeds each).
3. **A5.3** Pick thresholds on RAD validation, never on test.
4. **A5.4** Compute metrics, CIs and paired tests per label and macro, with the CT-RATE test sharp/soft reference.
5. **A5.5** Measure compute: slices, FLOPs, timing.
6. **A5.6** Write the report.
