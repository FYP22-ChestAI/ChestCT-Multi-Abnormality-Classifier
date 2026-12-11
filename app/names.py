"""One naming convention for every model the app shows:

    phase · slices · aggregator · training scans [· what else differs] [★]

    P5 · LASS · QMIL · 12.8k ★          the Phase-5 primary model
    P5 · Full · ABMIL · 12.8k           the Phase-2 recipe on every slice, same 12.8k training scans
    P2 · Full · ABMIL · 6.8k            the Phase-2 model

Phase = the project phase that trained it. Full = every slice of the scan (~226); LASS = only the ~22 slices LASS selects
(10% of the encoder compute). The aggregator is the head that pools the slices into one score per finding. Training
scans = the CT-RATE training set the head saw. Anything else that differs (an older encoder, another loss, a 128 px
scout) comes last. Experiment folder names (p5x_qmil_tf_q4, ...) are kept out of the labels; pages show them as a
caption where they help.
"""
from __future__ import annotations

import re

SEP = " · "
STAR = "★"

AGGREGATORS = {  # short name -> what it is (the legend)
    "ABMIL": "attention MIL, one attention branch per finding, on the CLS token of each slice",
    "QMIL": "query MIL: 4 learned queries per finding over a transformer across slices, on the CLS token",
    "CMM-ABMIL": "ABMIL on CLS + mean + max tokens of each slice (richer slice features)",
    "CMM-QMIL": "QMIL on CLS + mean + max tokens of each slice",
    "4-head ensemble": "the four aggregators above, 5 seeds each (20 networks), probabilities averaged",
    "Mean-pool": "the average of the slices (no attention)",
}

LEGEND = (f"Names read **phase · slices · aggregator · training scans**. **Full** = every slice (~226 per scan); "
          f"**LASS** = the ~22 slices LASS selects (10% of the encoder compute). **ABMIL** = attention MIL; "
          f"**QMIL** = query MIL; **CMM-** = the same head on CLS + mean + max slice features; **4-head ensemble** = "
          f"the four aggregators x 5 seeds averaged. {STAR} = the Phase-5 primary model.")

# experiment name -> (phase, aggregator, what else differs). Slices and training scans come from the run itself.
_P1 = "frozen encoder, sharp only"
EXPERIMENTS: dict[str, tuple[str, str, str]] = {
    # Phase 1: the frozen DALE-CT-2S encoder (sharp-kernel scans, then soft-kernel scans added)
    "meanpool_dale2s": ("P1", "Mean-pool", _P1),
    "abmil_dale2s": ("P1", "ABMIL", "one shared attention branch, " + _P1),
    "abmil_perlabel_dale2s": ("P1", "ABMIL", _P1),
    "abmil_perlabel_dale2s_448": ("P1", "ABMIL", _P1 + ", 448 px slices"),
    "abmil_perlabel_dale2s_clsmean": ("P1", "ABMIL", "CLS + mean features, " + _P1),
    "abmil_perlabel_mixed_dale2s": ("P1", "ABMIL", "frozen encoder, soft-kernel scans added"),
    # Phase 2: the LoRA-adapted encoder; v2 is the encoder every later model uses
    "abmil_perlabel_mixed_dale2s_lora_dale2s_kernel": ("P2", "ABMIL", "LoRA v1 encoder"),
    "abmil_perlabel_mixed_dale2s_lora_dale2s_kernel_v2": ("P2", "ABMIL", ""),  # the Phase-2 model (loss variants below)
    # Phase 3: the chosen LASS configuration (two-stage 16+16, learned acquisition, early exit)
    "p3_ts_lass_fl_16+16_learned_exit": ("P3", "ABMIL", ""),
    # Phase 4: aggregators on every slice
    "p4_qmil_none": ("P4", "QMIL", "1 query, no context across slices"),
    "p4_qmil_conv": ("P4", "QMIL", "1 query, convolution across slices"),
    "p4_qmil_tf": ("P4", "QMIL", "1 query per finding"),
    "p4_qmil_tf_q4": ("P4", "QMIL", ""),
    "p4_cmm_abmil": ("P4", "CMM-ABMIL", ""),
    "p4_cmm_qmil_tf_q4": ("P4", "CMM-QMIL", ""),
    "p4_win_abmil": ("P4", "ABMIL", "soft-tissue window"),
    # Phase 5 steps 1-1c: the Phase-4 heads on LASS slices, other exit rules and scouts (6.8k scans)
    "p5_lass_qmil_tf_q4": ("P5", "QMIL", ""),
    "p5_lass_cmm_abmil": ("P5", "CMM-ABMIL", ""),
    "p5_lass_cmm_qmil_tf_q4": ("P5", "CMM-QMIL", ""),
    "p5_lass_pfexit": ("P5", "ABMIL", "per-finding exit rule"),
    "p5_lass_pfexit_s96_local": ("P5", "ABMIL", "96 px scout, per-finding exit rule"),
    "p5_lass_pfexit_s128_local": ("P5", "ABMIL", "128 px scout, per-finding exit rule"),
    "p5_lass128_qmil_tf_q4": ("P5", "QMIL", "128 px scout"),
    "p5_lass128_cmm_abmil": ("P5", "CMM-ABMIL", "128 px scout"),
    "p5_lass128_cmm_qmil_tf_q4": ("P5", "CMM-QMIL", "128 px scout"),
    # Phase 5 steps 3 and 7: 12.8k training scans, every aggregator on LASS slices and on every slice
    "p5x_lass": ("P5", "ABMIL", ""),
    "p5x_qmil_tf_q4": ("P5", "QMIL", STAR),
    "p5x_cmm_abmil": ("P5", "CMM-ABMIL", ""),
    "p5x_cmm_qmil_tf_q4": ("P5", "CMM-QMIL", ""),
    "p5x_p2": ("P5", "ABMIL", ""),
    "p5x_full_qmil_tf_q4": ("P5", "QMIL", ""),
    "p5x_full_cmm_abmil": ("P5", "CMM-ABMIL", ""),
    "p5x_full_cmm_qmil_tf_q4": ("P5", "CMM-QMIL", ""),
}
# LASS runs (outputs/selection/runs) the app lists; the other ~190 Phase-3 search runs stay on the Slice selection page
LASS_RUNS = {n for n in EXPERIMENTS if n.startswith(("p3_", "p5_", "p5x_")) and not n.startswith(("p5x_p2", "p5x_full"))}

_VALUES = {"loss=BCE": "", "loss=weighted BCE": "weighted BCE loss", "loss=ASL": "ASL loss"}


def scans(n: int | None) -> str:
    """12775 -> '12.8k'."""
    return f"{n / 1000:.1f}k" if n else "?"


def compose(phase: str, slices: str, aggregator: str, data: str, extra: str = "") -> str:
    star = STAR in extra
    extra = extra.replace(STAR, "").strip(" ,")
    return SEP.join(p for p in (phase, slices, aggregator, data, extra) if p) + (f" {STAR}" if star else "")


def model_name(name: str, lass: bool, train_volumes: int | None, variant: str = "") -> str:
    """The label of a trained configuration (experiment name + what its run says about slices and data)."""
    phase, agg, extra = EXPERIMENTS.get(name, (_phase_of(name), "", ""))
    if not agg:  # an experiment the table does not know yet: keep its folder name visible
        agg = name
    if variant:  # settings that tell configs of the same experiment name apart (loss=ASL, max_epochs=30, ...)
        v = ", ".join(x for x in (_VALUES.get(s.strip(), s.strip()) for s in variant.split(", ")) if x)
        extra = ", ".join(x for x in (extra, v) if x)
    return compose(phase, "LASS" if lass else "Full", agg, scans(train_volumes), extra)


def _phase_of(name: str) -> str:
    m = re.match(r"p(\d)", name)
    return f"P{m.group(1)}" if m else "P?"


def parts(label: str) -> dict:
    """'P5 · LASS · QMIL · 12.8k ★' -> {'phase': 'P5', 'slices': 'LASS', ...} (for filters)."""
    p = label.replace(f" {STAR}", "").split(SEP)
    return {"phase": p[0], "slices": p[1] if len(p) > 1 else "", "aggregator": p[2] if len(p) > 2 else ""}


# labels written by the Phase-5 scripts (app_data.json, clinical_compare) -> the convention
_FIXED = {
    "Phase 2 (6.8k train, all slices)": "P2 · Full · ABMIL · 6.8k",
    "Phase 2 control (12.8k train, all slices)": "P5 · Full · ABMIL · 12.8k",
    "Phase-3 LASS (6.8k)": "P3 · LASS · ABMIL · 6.8k",
    "Phase-5 LASS (12.8k, 4-head ensemble)": "P5 · LASS · 4-head ensemble · 12.8k",
    "Phase-5 LASS, LASS head only (12.8k)": "P5 · LASS · ABMIL · 12.8k",
    "Full slices + 4-aggregator ensemble (12.8k)": "P5 · Full · 4-head ensemble · 12.8k",
    "Full slices + QMIL (12.8k)": "P5 · Full · QMIL · 12.8k",
    "Phase-5 LASS primary (12.8k, QMIL)": f"P5 · LASS · QMIL · 12.8k {STAR}",
}
_GRID_AGG = {"ABMIL (CLS)": "ABMIL", "Query MIL (CLS)": "QMIL", "ABMIL (CLS+mean+max)": "CMM-ABMIL",
             "Query MIL (CLS+mean+max)": "CMM-QMIL", "4-aggregator ensemble": "4-head ensemble"}


def display(label: str) -> str:
    """Any model label the Phase-5 data carries -> the convention ('A vs B' pairs too); unknown labels pass through."""
    if " vs " in label:
        return " vs ".join(display(x) for x in label.split(" vs "))
    if label in _FIXED:
        return _FIXED[label]
    m = re.fullmatch(r"(Full slices|LASS) \+ (.+?)( ★ primary)?", label)  # the step-7 grid (all on 12.8k scans)
    if m and m.group(2) in _GRID_AGG:
        return compose("P5", "Full" if m.group(1) == "Full slices" else "LASS", _GRID_AGG[m.group(2)], "12.8k",
                       STAR if m.group(3) else "")
    return label
