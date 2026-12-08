"""Phase 5: score LASS variants on VALIDATION against Phase-3 LASS and Phase 2 (5-seed ensembles, paired patient bootstrap).

A model is one Phase-3/5 run under outputs/selection/runs/ (or outputs/experiments/), or an equal-weight probability average
of several written with '+', e.g.  p3_ts_lass_fl_16+16_learned_exit+p5_lass_qmil_tf_q4  ('++' would be ambiguous, so the
tag's own '+' is escaped as '%': p3_ts_lass_fl_16%16_learned_exit).

    python scripts/phase5/compare_lass.py --name step1 p5_lass_qmil_tf_q4 "p3_ts_lass_fl_16%16_learned_exit+p5_lass_qmil_tf_q4"
    python scripts/phase5/compare_lass.py --name step1c --scouts conv s64_local p3_lass_fl_k16 p3_lass_fl_k16_s64_local

Writes outputs/phase5/compare/<name>_macro.csv, <name>_per_finding.csv, <name>.md (and <name>_scouts.csv with --scouts).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/phase4"))
sys.path.insert(0, str(ROOT / "scripts/phase5"))
import common as C  # noqa: E402
from step0b_lass_rootcause import WEAK, auc_cols  # noqa: E402

OUT = ROOT / "outputs/phase5/compare"
LASS = "p3_ts_lass_fl_16+16_learned_exit"


def run_dir(name: str) -> Path:
    for base in (ROOT / "outputs/selection/runs", ROOT / "outputs/experiments"):
        d = sorted(p for p in (base / name).glob("*") if p.is_dir())
        if len(d) == 1:
            return d[0]
    raise SystemExit(f"{name}: no single config folder under outputs/selection/runs or outputs/experiments")


def probs(spec: str, vids, labs) -> np.ndarray:
    parts = [p.replace("%", "+") for p in spec.split("+")]
    out = []
    for p in parts:
        df = C.ensemble("val", run_dir(p)).set_index("volume_id").reindex(vids)
        if df[[f"prob_{l}" for l in labs]].isna().any().any():
            raise SystemExit(f"{p}: missing val scans")
        out.append(df[[f"prob_{l}" for l in labs]].to_numpy(float))
    return np.mean(out, axis=0)


def mean_slices(spec: str) -> float | None:
    """Mean val slices of the (first) run's selection, when it has one."""
    name = spec.split("+")[0].replace("%", "+")
    cfg = run_dir(name) / "seed0" / "config.yaml"
    if not cfg.is_file():
        return None
    import yaml
    s = yaml.safe_load(cfg.read_text())["data"].get("eval_slice_sampler") or {}
    if s.get("mode") == "selected":
        m = json.loads(str(np.load(ROOT / s["selection"])["meta"]))
        return m.get("mean_slices", {}).get("val")
    if s.get("mode") == "uniform_k":
        return float(s["k"])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--name", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--scouts", nargs="*", default=[], help="also report scout quality for these scouts")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    labs = C.labels()
    base = C.ensemble("val").set_index("volume_id").sort_index()
    vids = base.index.to_numpy()
    y = base[[f"true_{l}" for l in labs]].to_numpy(float)
    pat = base["patient_id"].to_numpy()
    P = {"phase2": base[[f"prob_{l}" for l in labs]].to_numpy(float), "lass": probs(LASS.replace("+", "%"), vids, labs)}
    for m in args.models:
        P[m] = probs(m, vids, labs)
    weak = [labs.index(w) for w in WEAK]

    rng = np.random.default_rng(0)
    up = np.unique(pat)
    rows_of = {p: np.nonzero(pat == p)[0] for p in up}
    boot = {m: {"vs_lass": [], "vs_p2": [], "lab_vs_lass": [], "weak_vs_lass": []} for m in args.models}
    for _ in range(args.boot):
        r = np.concatenate([rows_of[p] for p in rng.choice(up, len(up))])
        a = {k: auc_cols(y[r], v[r]) for k, v in P.items()}
        for m in args.models:
            boot[m]["vs_lass"].append(np.nanmean(a[m]) - np.nanmean(a["lass"]))
            boot[m]["vs_p2"].append(np.nanmean(a[m]) - np.nanmean(a["phase2"]))
            boot[m]["lab_vs_lass"].append(a[m] - a["lass"])
            boot[m]["weak_vs_lass"].append(np.nanmean(a[m][weak]) - np.nanmean(a["lass"][weak]))
    q = lambda v: np.nanpercentile(np.asarray(v), [2.5, 97.5], axis=0)
    pt = {k: auc_cols(y, v) for k, v in P.items()}

    macro, per = [], []
    for m in args.models:
        b = boot[m]
        (l1, h1), (l2, h2), (l3, h3) = q(b["vs_lass"]), q(b["vs_p2"]), q(b["weak_vs_lass"])
        macro.append({"model": m, "val_auroc": np.nanmean(pt[m]), "mean_slices": mean_slices(m),
                      "d_vs_lass": np.nanmean(pt[m]) - np.nanmean(pt["lass"]), "lass_lo": l1, "lass_hi": h1,
                      "d_vs_phase2": np.nanmean(pt[m]) - np.nanmean(pt["phase2"]), "p2_lo": l2, "p2_hi": h2,
                      "weak7_vs_lass": np.nanmean(pt[m][weak]) - np.nanmean(pt["lass"][weak]), "weak_lo": l3, "weak_hi": h3})
        lo, hi = q(b["lab_vs_lass"])
        for j, l in enumerate(labs):
            per.append({"model": m, "finding": l, "auroc": pt[m][j], "lass": pt["lass"][j], "phase2": pt["phase2"][j],
                        "d_vs_lass": pt[m][j] - pt["lass"][j], "lo": lo[j], "hi": hi[j]})
    macro, per = pd.DataFrame(macro), pd.DataFrame(per)
    macro.to_csv(OUT / f"{args.name}_macro.csv", index=False)
    per.to_csv(OUT / f"{args.name}_per_finding.csv", index=False)

    L = [f"# Phase 5 compare `{args.name}` (validation, {args.boot} patient bootstraps)", "",
         f"Phase 2 {np.nanmean(pt['phase2']):.4f} · Phase-3 LASS {np.nanmean(pt['lass']):.4f} "
         f"(22.1 slices, {np.nanmean(pt['lass']) - np.nanmean(pt['phase2']):+.4f} vs Phase 2)", "",
         "| Model | slices | val AUROC | Δ vs LASS [CI] | Δ vs Phase 2 [CI] | weak-7 Δ vs LASS [CI] | findings up / down (CI) |",
         "|---|---|---|---|---|---|---|"]
    for _, r in macro.iterrows():
        s = per[per.model == r["model"]]
        L.append(f"| {r['model']} | {'' if r['mean_slices'] is None or pd.isna(r['mean_slices']) else f'{r.mean_slices:.1f}'} | "
                 f"{r['val_auroc']:.4f} | {r['d_vs_lass']:+.4f} [{r['lass_lo']:+.4f}, {r['lass_hi']:+.4f}] | "
                 f"{r['d_vs_phase2']:+.4f} [{r['p2_lo']:+.4f}, {r['p2_hi']:+.4f}] | "
                 f"{r['weak7_vs_lass']:+.4f} [{r['weak_lo']:+.4f}, {r['weak_hi']:+.4f}] | {int((s.lo > 0).sum())} / {int((s.hi < 0).sum())} |")
    if args.scouts:
        from step0b_lass_rootcause import SEL, scout_quality
        t = np.load(SEL / "teacher/teacher.npz")
        sq = []
        for sc in args.scouts:
            d = scout_quality(labs, vids, y, t["val_volume_ids"].astype(str), t["val_offsets"], t["val_att"].astype(np.float32), scout=sc)
            d.insert(0, "scout", sc)
            sq.append(d)
        sq = pd.concat(sq)
        sq.to_csv(OUT / f"{args.name}_scouts.csv", index=False)
        L += ["", "## Scout quality on validation (mean over findings; positives)", "",
              "| Scout | rho | peak hit | mass ratio | worst-6 focal mass ratio |", "|---|---|---|---|---|"]
        focal = ["coronary_artery_wall_calcification", "consolidation", "lung_opacity", "arterial_wall_calcification",
                 "medical_material", "bronchiectasis"]
        for sc, d in sq.groupby("scout", sort=False):
            L.append(f"| {sc} | {d.rho_pos.mean():.3f} | {d.peak_hit_pos.mean():.3f} | {d.mass_ratio_pos.mean():.3f} | "
                     f"{d[d.finding.isin(focal)].mass_ratio_pos.mean():.3f} |")
    (OUT / f"{args.name}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
