"""Phase-3 slice selection results, as the Phase-3 progress report has them.

The report generator (outputs/reports/<version>/make_figs.py) merges the selection comparisons under
outputs/selection/ (validation and test, every method against Phase 2 with paired-bootstrap CIs) into one
``data.json``. The app reads the newest of these, so it shows exactly the report's numbers.

    p3 = load(find_report())
    p3.rows            # one row per method configuration (174): family, budget, slices, compute, deltas, CIs
    p3.pick            # the configuration carried forward (LASS two-stage + early exit, budget 32)
    p3.targets("uniform_k16")   # the Phase-3 targets on test, passed or not
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

REPORTS = Path("outputs/reports")

# family code -> (name shown, colour); the report's fixed colour code
FAMILIES = {
    "L": ("LASS (ours)", "#6250d6"),
    "B": ("Other trained scout", "#d55a9a"),
    "A1": ("Training-free: slice position", "#2a78d6"),
    "A2": ("Training-free: image statistics", "#1baf7a"),
    "A3": ("Training-free: two passes", "#d99a00"),
}
TARGET_AUROC, TARGET_AUPRC, TARGET_WORST, TARGET_COMPUTE = -0.005, -0.005, -0.010, 10.0

# the main models of each phase, for the progress chart (test macro AUROC of the 5-seed ensemble)
MILESTONES = [("Phase 1", "Full · frozen encoder", "da82a90e"), ("Phase 1", "Full · + soft-kernel scans", "0d347165"),
              ("Phase 2", "Full · LoRA v1", "e996888e"), ("Phase 2", "Full · LoRA v2", "0b5dffaa")]
PHASE1_BASELINE, PHASE2_MODEL = "da82a90e", "0b5dffaa"


@dataclass
class Phase3:
    path: Path
    rows: pd.DataFrame                  # per configuration, see _columns
    ref: dict                           # Phase 2 (every slice): {"val": {...}, "test": {...}} macro AUROC / AUPRC
    pick: str                           # tag of the configuration carried forward
    gate: dict = field(default_factory=dict)          # tag -> list of target rows (test)
    per_label: dict = field(default_factory=dict)     # name -> {finding: test delta AUROC vs Phase 2}
    best: dict = field(default_factory=dict)          # budget -> family -> tag (chosen on validation)
    scout_cost: dict = field(default_factory=dict)

    def row(self, tag: str) -> pd.Series:
        return self.rows.loc[tag]

    def targets(self, tag: str) -> pd.DataFrame:
        """The Phase-3 targets on test for one configuration: target, required, value, met."""
        out = []
        for g in self.gate.get(tag, []):
            if g.get("threshold") == "(info)":
                continue
            name = next((v for k, v in _TARGET_NAMES.items() if g["criterion"].startswith(k)), g["criterion"])
            out.append({"target": name,
                        "required": g["threshold"].replace(">=", "≥").replace("<=", "≤"),
                        "value": g["value"], "met": bool(g["pass"])})
        return pd.DataFrame(out)


_TARGET_NAMES = {
    "macro AUROC vs all slices": "Macro AUROC (change)",
    "macro AUPRC vs all slices": "Macro AUPRC (change)",
    "worst label AUROC vs all slices": "Weakest single finding, AUROC (change)",
    "false labels per scan (report rule) - all slices": "False findings per scan (change)",
    "missed labels per scan (report rule) - all slices": "Missed findings per scan (change)",
    "paired sharp/soft flips per scan - all slices": "Decisions changing between sharp and soft (change)",
    "mean encoder FLOPs per volume, % of full (scout included)": "Encoder compute, % of Phase 2",
}


def targets_table(p3: Phase3, configs: dict[str, str] | None = None) -> pd.DataFrame:
    """The Phase-3 targets side by side for some configurations (name -> tag): one row per target with the
    required value and, per configuration, its value and ✓ / ✗; the last row counts the targets met."""
    configs = configs or {"Phase-3 LASS": p3.pick, "Uniform, 16 slices": "uniform_k16"}
    frames = {name: p3.targets(tag) for name, tag in configs.items()}
    frames = {name: f for name, f in frames.items() if not f.empty}
    if not frames:
        return pd.DataFrame()
    first = next(iter(frames.values()))
    table = pd.DataFrame({"Target (test, change vs Phase 2)": first["target"], "Required": first["required"]})
    for name, f in frames.items():
        table[name] = [(f"{v:.2f} %" if "compute" in t else f"{v:+.4f}") + ("  ✓" if ok else "  ✗")
                       for t, v, ok in zip(f["target"], f["value"], f["met"])]
    table.loc[len(table)] = ["Targets met", "", *[f"{int(f['met'].sum())} of {len(f)}" for f in frames.values()]]
    return table


def find_report(root: Path = REPORTS) -> Path | None:
    """The newest report data file that holds slice-selection rows."""
    found = []
    for p in root.glob("*/data.json"):
        try:
            if "rows" in json.loads(p.read_text()):
                found.append(p)
        except (OSError, ValueError):
            continue
    return max(found, key=lambda p: p.stat().st_mtime, default=None)


def load(path: Path) -> Phase3:
    d = json.loads(Path(path).read_text())
    rows = pd.DataFrame(d["rows"]).drop_duplicates("tag").set_index("tag", drop=False)
    rows["family"] = rows["group"].map(lambda g: FAMILIES.get(g, (g, "#8a8984"))[0])
    rows["carried_forward"] = rows.index == d.get("pick")
    per_label = {}
    if d.get("per_label_pick"):
        per_label["Phase-3 LASS"] = d["per_label_pick"]
    if d.get("per_label_uniform16"):
        per_label["Uniform, 16 slices"] = d["per_label_uniform16"]
    return Phase3(path=Path(path), rows=rows, ref={"val": d.get("ref_val", {}), "test": d.get("ref_test", {})},
                  pick=d.get("pick", ""), gate={k: v for k, v in d.get("gate", {}).items() if isinstance(v, list)},
                  per_label=per_label, best=d.get("best", {}), scout_cost=d.get("scout_cost", {}))


def split_view(rows: pd.DataFrame, split: str) -> pd.DataFrame:
    """The columns of one split under common names: slices, compute, auroc, d_auroc (+ CI), d_auprc, worst."""
    if split == "test":
        cols = {"slices": "slices", "flops": "compute", "auroc": "auroc", "d_au": "d_auroc", "au_lo": "lo",
                "au_hi": "hi", "d_ap": "d_auprc", "ap_lo": "ap_lo", "ap_hi": "ap_hi", "worst": "worst",
                "worst_label": "worst_finding", "d_uni": "d_uniform"}
    else:
        cols = {"v_slices": "slices", "v_flops": "compute", "v_auroc": "auroc", "v_d_au": "d_auroc",
                "v_au_lo": "lo", "v_au_hi": "hi", "v_d_ap": "d_auprc", "v_worst": "worst",
                "v_worst_label": "worst_finding", "v_d_uni": "d_uniform"}
    keep = ["tag", "group", "family", "method", "k", "exit_rate", "carried_forward"]
    out = rows[keep + [c for c in cols if c in rows]].rename(columns=cols)
    out["meets"] = (out["d_auroc"] >= TARGET_AUROC).astype(int) + (out["d_auprc"] >= TARGET_AUPRC).astype(int) \
        + (out["worst"] >= TARGET_WORST).astype(int)
    out["clear_loss"] = out["hi"] < 0 if "hi" in out else np.nan
    return out
