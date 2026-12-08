"""Phase 5, step 0b: root cause of the accuracy LASS loses against Phase 2, finding by finding (VALIDATION only).

The carried-forward LASS model (two-stage 16+16, learned acquisition, early exit; about 22 slices, 10% compute) is
compared with Phase 2 (every slice) and with the other Phase-3 runs that isolate one cause each:

    exit cost       LASS with exit        vs  the same two-stage LASS without exit (always 32 slices)
    selection cost  LASS one-pass, K=32   vs  oracle stratified selection, K=32 (Phase 2's own attention, spread over
                                          the volume; top-attention alone clusters neighbours and is worse)
    budget cost     oracle selection K=32 vs  Phase 2 (every slice): what K slices cannot carry even when ideal
    vs uniform      LASS one-pass, K      vs  uniform K

It also measures, from Phase 2's own per-slice attention (the Phase-3 teacher), how much of each finding's attention
mass the LASS selection keeps on positive scans, and whether low coverage goes with a lower score.

    python scripts/phase5/step0b_lass_rootcause.py [--boot 1000]

Writes outputs/phase5/step0b/: per_finding.csv, decomposition.csv, budget_curve.csv, exit.csv, coverage.csv, summary.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/phase4"))
import common as C  # noqa: E402

SEL = ROOT / "outputs/selection"
OUT = ROOT / "outputs/phase5/step0b"
LASS = "p3_ts_lass_fl_16+16_learned_exit"
NOEXIT = "p3_ts_lass_fl_16+16_learned"
WEAK = ["lung_nodule", "bronchiectasis", "pulmonary_fibrotic_sequela", "lymphadenopathy", "hiatal_hernia", "atelectasis",
        "peribronchial_thickening"]
MODELS = {  # short name -> Phase-3 run
    "lass": LASS, "lass_noexit": NOEXIT,
    "lass_k8": "p3_lass_fl_k8", "lass_k16": "p3_lass_fl_k16", "lass_k24": "p3_lass_fl_k24",
    "lass_k32": "p3_lass_fl_k32", "lass_k48": "p3_lass_fl_k48",
    "uniform_k16": "p3_uniform_k16", "uniform_k32": "p3_uniform_k32", "uniform_k48": "p3_uniform_k48",
    "oracle_k16": "p3_oracle_strat_k16", "oracle_k32": "p3_oracle_strat_k32", "oracle_k48": "p3_oracle_strat_k48",
    "oracletop_k16": "p3_oracle_top_k16", "oracletop_k32": "p3_oracle_top_k32",
}


def run_dir(name: str) -> Path:
    d = sorted(p for p in (SEL / "runs" / name).glob("*") if p.is_dir())
    if len(d) != 1:
        raise SystemExit(f"{name}: expected one config hash, found {[x.name for x in d]}")
    return d[0]


def auc_cols(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """AUROC per column from ranks (ties averaged); works on bootstrap resamples with repeated rows."""
    r = rankdata(p, axis=0)
    n1 = y.sum(0)
    n0 = len(y) - n1
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.sum(r * y, 0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def selection(tag: str) -> dict[str, np.ndarray]:
    z = np.load(SEL / "selections" / f"{tag}.npz")
    vids, off, idx = z["volume_ids"].astype(str), z["offsets"], z["indices"]
    return {v: idx[off[i]:off[i + 1]] for i, v in enumerate(vids)}, dict(zip(vids, z["n_slices"]))


def pct_rank(score: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Fraction of negative scans each scan outscores (a per-scan AUROC contribution)."""
    s = np.sort(neg)
    return (np.searchsorted(s, score, "left") + np.searchsorted(s, score, "right")) / (2 * len(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    labs = C.labels()
    base = C.ensemble("val").set_index("volume_id").sort_index()
    vids = base.index.to_numpy()
    y = base[[f"true_{l}" for l in labs]].to_numpy(float)
    pat = base["patient_id"].to_numpy()
    P = {"phase2": base[[f"prob_{l}" for l in labs]].to_numpy(float)}
    for k, run in MODELS.items():
        df = C.ensemble("val", run_dir(run)).set_index("volume_id").reindex(vids)
        if df.isna().any().any():
            raise SystemExit(f"{run}: missing val scans")
        if not np.array_equal(df[[f"true_{l}" for l in labs]].to_numpy(float), y):
            raise SystemExit(f"{run}: labels differ from Phase 2")
        P[k] = df[[f"prob_{l}" for l in labs]].to_numpy(float)

    # ---------------------------------------------------------------- per-finding AUROC, paired patient bootstrap vs Phase 2
    names = list(P)
    point = {k: auc_cols(y, P[k]) for k in names}
    rng = np.random.default_rng(0)
    up = np.unique(pat)
    rows_of = {p: np.nonzero(pat == p)[0] for p in up}
    dl = {k: [] for k in names if k != "phase2"}           # per-label deltas
    dm = {k: [] for k in dl}                                 # macro deltas
    extra = {"exit_cost": ("lass", "lass_noexit"), "selection_cost_k32": ("lass_k32", "oracle_k32"),
             "lass_vs_uniform_k32": ("lass_k32", "uniform_k32"), "lass_vs_uniform_k16": ("lass_k16", "uniform_k16")}
    de = {k: [] for k in extra}
    for _ in range(args.boot):
        r = np.concatenate([rows_of[p] for p in rng.choice(up, len(up))])
        a = {k: auc_cols(y[r], P[k][r]) for k in names}
        for k in dl:
            dl[k].append(a[k] - a["phase2"])
            dm[k].append(np.nanmean(a[k]) - np.nanmean(a["phase2"]))
        for k, (m1, m2) in extra.items():
            de[k].append(a[m1] - a[m2])
    q = lambda v: np.nanpercentile(np.asarray(v), [2.5, 97.5], axis=0)

    rows = []
    for k in dl:
        lo, hi = q(dl[k])
        mlo, mhi = q(dm[k])
        for j, l in enumerate(labs):
            rows.append({"model": k, "finding": l, "auroc": point[k][j], "phase2": point["phase2"][j],
                         "delta": point[k][j] - point["phase2"][j], "lo": lo[j], "hi": hi[j]})
        rows.append({"model": k, "finding": "MACRO", "auroc": np.nanmean(point[k]), "phase2": np.nanmean(point["phase2"]),
                     "delta": np.nanmean(point[k]) - np.nanmean(point["phase2"]), "lo": mlo, "hi": mhi})
    pf = pd.DataFrame(rows)
    pf.to_csv(OUT / "per_finding.csv", index=False)

    dec = []
    for k, (m1, m2) in extra.items():
        lo, hi = q(de[k])
        for j, l in enumerate(labs):
            dec.append({"part": k, "finding": l, "delta": point[m1][j] - point[m2][j], "lo": lo[j], "hi": hi[j]})
    dec = pd.DataFrame(dec)
    dec.to_csv(OUT / "decomposition.csv", index=False)

    curve = pd.DataFrame({k: point[k] - point["phase2"] for k in names if k != "phase2"}, index=labs)
    curve.to_csv(OUT / "budget_curve.csv")

    # ---------------------------------------------------------------- early exit
    sel_lass, nsl = selection(LASS.removeprefix("p3_"))
    n_sel = np.array([len(sel_lass[v]) for v in vids])
    n_tot = np.array([nsl[v] for v in vids])
    exited = n_sel < np.minimum(32, n_tot)                   # stage 2 adds slices unless the scan exited
    ex_rows = []
    for j, l in enumerate(labs):
        pos, neg = y[:, j] == 1, y[:, j] == 0
        g = {}
        for name, m in (("exit", exited), ("stage2", ~exited)):
            yy, ok = y[m, j], (y[m, j].sum() > 0) & (y[m, j].sum() < m.sum())
            g[name] = (auc_cols(yy[:, None], P["lass"][m, j][:, None])[0] - auc_cols(yy[:, None], P["phase2"][m, j][:, None])[0]
                       if ok else np.nan)
        # exited positives: would the 32-slice pass have ranked them higher? (rank vs all negatives, each model's own scores)
        ep = pos & exited
        r_exit = pct_rank(P["lass"][ep, j], P["lass"][neg, j])
        r_full = pct_rank(P["lass_noexit"][ep, j], P["lass_noexit"][neg, j])
        r_p2 = pct_rank(P["phase2"][ep, j], P["phase2"][neg, j])
        ex_rows.append({"finding": l, "positives": int(pos.sum()), "pos_exited": int(ep.sum()),
                        "pos_exit_rate": ep.sum() / max(pos.sum(), 1), "neg_exit_rate": (neg & exited).sum() / max(neg.sum(), 1),
                        "delta_in_exited": g["exit"], "delta_in_stage2": g["stage2"],
                        "exited_pos_rank_lass": r_exit.mean() if ep.any() else np.nan,
                        "exited_pos_rank_noexit": r_full.mean() if ep.any() else np.nan,
                        "exited_pos_rank_phase2": r_p2.mean() if ep.any() else np.nan,
                        "exited_pos_rescued": int(((r_full - r_exit) > 0.1).sum()),
                        "exited_pos_hurt": int(((r_exit - r_full) > 0.1).sum())})
    ex = pd.DataFrame(ex_rows)
    ex.to_csv(OUT / "exit.csv", index=False)

    # ---------------------------------------------------------------- attention coverage on positives
    t = np.load(SEL / "teacher/teacher.npz")
    t_ids, t_off, t_att = t["val_volume_ids"].astype(str), t["val_offsets"], t["val_att"].astype(np.float32)
    t_pos = {v: i for i, v in enumerate(t_ids)}
    sel_k32, _ = selection("lass_fl_k32")
    cov_rows = []
    for j, l in enumerate(labs):
        pos_idx = np.nonzero(y[:, j] == 1)[0]
        neg = y[:, j] == 0
        cov, cov32, covu, top_rec, drop = [], [], [], [], []
        for i in pos_idx:
            v = vids[i]
            a = t_att[j, t_off[t_pos[v]]:t_off[t_pos[v] + 1]]
            n = len(a)
            if n != n_tot[i]:
                raise SystemExit(f"{v}: teacher has {n} slices, selection {n_tot[i]}")
            a = a / max(a.sum(), 1e-12)
            s = sel_lass[v]
            cov.append(a[s].sum())
            cov32.append(a[sel_k32[v]].sum())
            u = np.unique(np.round(np.linspace(0, n - 1, min(len(s), n))).astype(int))  # uniform with LASS's slice count
            covu.append(a[u].sum())
            top = np.argsort(a)[-5:]
            top_rec.append(np.isin(top, s).mean())
            drop.append(pct_rank(P["phase2"][i:i + 1, j], P["phase2"][neg, j])[0] -
                        pct_rank(P["lass"][i:i + 1, j], P["lass"][neg, j])[0])
        cov, drop = np.array(cov), np.array(drop)
        rho = spearmanr(cov, drop).statistic if len(cov) > 5 else np.nan
        lo_t = cov <= np.quantile(cov, 1 / 3)
        hi_t = cov >= np.quantile(cov, 2 / 3)
        cov_rows.append({"finding": l, "positives": len(pos_idx), "mass_lass": cov.mean(), "mass_uniform_same_n": np.mean(covu),
                         "mass_lass_k32": np.mean(cov32), "top5_recall_lass": np.mean(top_rec),
                         "mean_rank_drop": drop.mean(), "rho_coverage_vs_drop": rho,
                         "rank_drop_low_coverage": drop[lo_t].mean(), "rank_drop_high_coverage": drop[hi_t].mean(),
                         "attention_peak_share": float(np.mean([np.sort(t_att[j, t_off[t_pos[vids[i]]]:t_off[t_pos[vids[i]] + 1]]
                                                                         / max(t_att[j, t_off[t_pos[vids[i]]]:t_off[t_pos[vids[i]] + 1]].sum(), 1e-12))[-max(1, int(0.1 * n_tot[i])):].sum()
                                                                 for i in pos_idx]))})
    cv = pd.DataFrame(cov_rows)
    cv.to_csv(OUT / "coverage.csv", index=False)

    sq = scout_quality(labs, vids, y, t_ids, t_off, t_att)
    sq.to_csv(OUT / "scout_quality.csv", index=False)
    write_summary(labs, pf, dec, curve, ex, cv, sq, exited, n_sel)
    print((OUT / "summary.md").read_text())


def scout_quality(labs, vids, y, t_ids, t_off, t_att, k=16, scout="conv") -> pd.DataFrame:
    """How well LASS's 64 px scout predicts Phase 2's per-slice attention (the target it was trained on).

    rho: within-scan Spearman of scout relevance vs teacher attention. Stratified picks: split the scan into k equal
    z-strata and take each stratum's top slice by the teacher (oracle) or by the scout; peak hit = the two picks are within
    one slice; mass ratio = teacher attention captured by the scout's picks / by the oracle's picks.
    """
    z = np.load(SEL / "scouts" / scout / "outputs_val.npz")
    z_pos = {v: i for i, v in enumerate(z["volume_ids"].astype(str))}
    t_pos = {v: i for i, v in enumerate(t_ids)}
    rel, zo = z["rel"].astype(np.float32), z["offsets"]
    rows = []
    for j, l in enumerate(labs):
        rho, hit, mass = {1: [], 0: []}, {1: [], 0: []}, {1: [], 0: []}
        for n, v in enumerate(vids):
            a = t_att[j, t_off[t_pos[v]]:t_off[t_pos[v] + 1]]
            r = rel[zo[z_pos[v]]:zo[z_pos[v] + 1], j]
            a = a / max(a.sum(), 1e-12)
            e = np.linspace(0, len(a), k + 1).astype(int)
            ta = np.array([s + np.argmax(a[s:e2]) for s, e2 in zip(e[:-1], e[1:]) if e2 > s])
            sr = np.array([s + np.argmax(r[s:e2]) for s, e2 in zip(e[:-1], e[1:]) if e2 > s])
            g = int(y[n, j])
            rho[g].append(spearmanr(a, r).statistic)
            hit[g].append(np.mean(np.abs(ta - sr) <= 1))
            mass[g].append(a[sr].sum() / max(a[ta].sum(), 1e-12))
        rows.append({"finding": l, "rho_pos": np.nanmean(rho[1]), "rho_neg": np.nanmean(rho[0]),
                     "peak_hit_pos": np.mean(hit[1]), "peak_hit_neg": np.mean(hit[0]),
                     "mass_ratio_pos": np.mean(mass[1]), "mass_ratio_neg": np.mean(mass[0])})
    return pd.DataFrame(rows)


def write_summary(labs, pf, dec, curve, ex, cv, sq, exited, n_sel):
    g = lambda m, l: pf[(pf.model == m) & (pf.finding == l)].iloc[0]
    d = lambda part, l: dec[(dec.part == part) & (dec.finding == l)].iloc[0]
    f = lambda r: f"{r['delta']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"
    L = ["# Phase 5 step 0b: why LASS loses accuracy against Phase 2 (validation)", ""]
    m = g("lass", "MACRO")
    L += [f"LASS (16+16, learned, exit): macro {m['auroc']:.4f} vs Phase 2 {m['phase2']:.4f}, delta {f(m)}. "
          f"Mean slices {n_sel.mean():.1f}; {exited.mean():.0%} of scans exit after stage 1.", ""]
    for k in ("lass_noexit", "lass_k16", "lass_k32", "lass_k48", "uniform_k16", "uniform_k32", "oracle_k16", "oracle_k32", "oracle_k48", "oracletop_k32"):
        r = g(k, "MACRO")
        L.append(f"- {k}: macro {r['auroc']:.4f}, delta vs Phase 2 {f(r)}")
    L += ["", "## Per finding: where the loss comes from", "",
          "Columns are AUROC deltas. *LASS* = carried-forward model vs Phase 2. *Exit* = LASS minus the same model without early exit. "
          "*Selection* = LASS one-pass K=32 minus the stratified oracle K=32. *Budget* = oracle K=32 minus Phase 2 (what 32 ideal "
          "slices cannot carry). Coverage = share of Phase 2's attention mass on positive scans that LASS keeps (uniform with the "
          "same number of slices in brackets).", "",
          "| Finding | Phase 2 | LASS | Exit | Selection | Budget | Coverage LASS (uniform) | Low-vs-high coverage rank drop | Main cause |",
          "|---|---|---|---|---|---|---|---|---|"]
    for l in sorted(labs, key=lambda l: g("lass", l)["delta"]):
        r = g("lass", l)
        ec, sc, bc = d("exit_cost", l), d("selection_cost_k32", l), g("oracle_k32", l)
        c = cv[cv.finding == l].iloc[0]
        parts = {"exit": ec["delta"], "selection": sc["delta"], "budget": bc["delta"]}
        sig = {"exit": ec["hi"] < 0, "selection": sc["hi"] < 0, "budget": bc["hi"] < 0}
        worst = min(parts, key=parts.get)
        cause = (worst + (" (CI<0)" if sig[worst] else "")) if parts[worst] < -0.003 else "none clear"
        L.append(f"| {l}{' *' if l in WEAK else ''} | {r['phase2']:.3f} | {f(r)} | {ec['delta']:+.3f} | {sc['delta']:+.3f} | "
                 f"{bc['delta']:+.3f} | {c['mass_lass']:.2f} ({c['mass_uniform_same_n']:.2f}) | "
                 f"{c['rank_drop_low_coverage']:+.3f} / {c['rank_drop_high_coverage']:+.3f} | {cause} |")
    L += ["", "\\* = one of the seven weak findings.", "", "## Budget curve (AUROC delta vs Phase 2)", "",
          "| Finding | LASS k8 | k16 | k24 | k32 | k48 | uniform k16 | k32 | k48 | strat. oracle k16 | k32 | k48 |", "|---|" + "---|" * 11]
    for l in labs:
        c = curve.loc[l]
        L.append(f"| {l} | " + " | ".join(f"{c[k]:+.3f}" for k in ("lass_k8", "lass_k16", "lass_k24", "lass_k32", "lass_k48",
                                                                    "uniform_k16", "uniform_k32", "uniform_k48",
                                                                    "oracle_k16", "oracle_k32", "oracle_k48")) + " |")
    L += ["", "## Early exit", "",
          "| Finding | positives | exit rate pos / neg | delta in exited scans | delta in stage-2 scans | exited positives: rank LASS / no-exit / Phase 2 | rescued / hurt by stage 2 |",
          "|---|---|---|---|---|---|---|"]
    for _, r in ex.iterrows():
        L.append(f"| {r['finding']} | {r['positives']} | {r['pos_exit_rate']:.2f} / {r['neg_exit_rate']:.2f} | {r['delta_in_exited']:+.3f} | "
                 f"{r['delta_in_stage2']:+.3f} | {r['exited_pos_rank_lass']:.3f} / {r['exited_pos_rank_noexit']:.3f} / "
                 f"{r['exited_pos_rank_phase2']:.3f} | {r['exited_pos_rescued']} / {r['exited_pos_hurt']} |")
    L += ["", "## Scout quality: does the 64 px scout predict Phase 2's slice attention?", "",
          "Within-scan Spearman of scout relevance vs Phase-2 attention; stratified picks (16 z-strata, top slice per stratum): "
          "peak hit = scout and oracle pick within one slice; mass = attention the scout's picks keep relative to the oracle's.", "",
          "| Finding | rho pos / neg | peak hit pos / neg | mass ratio pos / neg |", "|---|---|---|---|"]
    for _, r in sq.sort_values("mass_ratio_pos").iterrows():
        L.append(f"| {r['finding']} | {r['rho_pos']:.2f} / {r['rho_neg']:.2f} | {r['peak_hit_pos']:.2f} / {r['peak_hit_neg']:.2f} | "
                 f"{r['mass_ratio_pos']:.2f} / {r['mass_ratio_neg']:.2f} |")
    L += ["", "## Selection vs selection-independent comparisons", ""]
    for part in ("lass_vs_uniform_k16", "lass_vs_uniform_k32"):
        s = dec[dec.part == part]
        L.append(f"- {part}: better on {int((s['lo'] > 0).sum())} findings, worse on {int((s['hi'] < 0).sum())} (CI excludes 0); "
                 f"mean {s['delta'].mean():+.4f}")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    meta = {"lass_run": LASS, "boot": "patient bootstrap", "split": "val", "exit_rate": float(exited.mean()),
            "mean_slices": float(n_sel.mean())}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
