"""The phase-3 comparison table (VAL; test is run once, at the end, through the clinical report).

For every experiment (one selector at one budget, heads retrained for it, several seeds): the seed-ensemble VAL
probabilities -> macro AUROC / AUPRC, the change against the full-slice reference (the previous phase; paired
patient-bootstrap 95 % CI for AUROC and AUPRC) and against uniform at the same budget (paired CI), the worst label, the mean encoder slices and FLOPs (scout included), and
the share of the teacher's attention that the selected slices cover (per-label slice recall).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..training import metrics as M
from .selection_file import load_selection

ENCODER_GFLOPS_PER_SLICE = 119.3   # DALE-CT-2S ViT-L/16 at 224 px, measured (phase-3 feasibility)


def ensemble_val(config_dir: str | Path) -> pd.DataFrame | None:
    """Mean of the seeds' predictions_val.csv (aligned on volume_id); None if no seed finished."""
    frames = [pd.read_csv(p) for p in sorted(Path(config_dir).glob("seed*/predictions_val.csv"))]
    if not frames:
        return None
    base = frames[0].set_index("volume_id")
    probs = [c for c in base.columns if c.startswith("prob_")]
    stack = np.stack([f.set_index("volume_id").loc[base.index, probs].to_numpy() for f in frames])
    out = base.copy()
    out[probs] = stack.mean(0)
    out.attrs["seeds"] = len(frames)
    return out.reset_index()


def _arrays(frame: pd.DataFrame, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    return frame[[f"true_{n}" for n in names]].to_numpy(float), frame[[f"prob_{n}" for n in names]].to_numpy(float)


def paired_bootstrap(y, pa, pb, patients, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95 % CI of macro AUROC(pa) - macro AUROC(pb), resampling patients."""
    uniq = np.unique(patients)
    rows = {u: np.nonzero(patients == u)[0] for u in uniq}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        r = np.concatenate([rows[u] for u in rng.choice(uniq, len(uniq))])
        diffs.append(np.nanmean(M.auroc_per_label(y[r], pa[r])) - np.nanmean(M.auroc_per_label(y[r], pb[r])))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def paired_bootstrap_both(y, pa, pb, patients, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float, float]:
    """95 % CIs of macro AUROC(pa) - AUROC(pb) and macro AUPRC(pa) - AUPRC(pb) on the same patient resamples."""
    uniq = np.unique(patients)
    rows = {u: np.nonzero(patients == u)[0] for u in uniq}
    rng = np.random.default_rng(seed)
    d_au, d_ap = [], []
    for _ in range(n_boot):
        r = np.concatenate([rows[u] for u in rng.choice(uniq, len(uniq))])
        d_au.append(np.nanmean(M.auroc_per_label(y[r], pa[r])) - np.nanmean(M.auroc_per_label(y[r], pb[r])))
        d_ap.append(np.nanmean(M.auprc_per_label(y[r], pa[r])) - np.nanmean(M.auprc_per_label(y[r], pb[r])))
    q = lambda d: (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))
    return (*q(d_au), *q(d_ap))


def _ci_full_job(job):
    y, p, pref, patients, n_boot = job
    return paired_bootstrap_both(y, p, pref, patients, n_boot)


def slice_recall(selection_path: str | Path, teacher_split, volume_ids: list[str]) -> np.ndarray:
    """(C,) mean share of the teacher's per-label attention that falls on the selected slices."""
    sel = load_selection(selection_path)
    rec = [teacher_split.attention(v)[:, sel.indices(v)].sum(1) for v in volume_ids if v in sel]
    return np.mean(rec, axis=0)


def _ci_job(job):
    y, p, pu, patients, n_boot = job
    return paired_bootstrap(y, p, pu, patients, n_boot)


def compare(experiments: list[dict], reference_frame: pd.DataFrame, names: list[str], teacher=None,
            n_boot: int = 1000, frames: dict | None = None, split: str = "val",
            workers: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``experiments``: dicts with tag, family, k, config_dir, and cost info (mean_slices, scout_gflops, selection).
    ``frames`` (tag -> seed-ensemble predictions) replaces reading each config's VAL predictions (e.g. TEST).
    Returns (summary, per-label) tables."""
    ref = reference_frame.set_index("volume_id")
    y_ref, p_ref = _arrays(ref.reset_index(), names)
    ref_lab = M.auroc_per_label(y_ref, p_ref)
    ref_au, ref_ap = float(np.nanmean(ref_lab)), float(np.nanmean(M.auprc_per_label(y_ref, p_ref)))
    frames = frames if frames is not None else {e["tag"]: ensemble_val(e["config_dir"]) for e in experiments}
    # paired-bootstrap CIs against uniform at the same budget, in parallel
    jobs, keys = [], []
    for e in experiments:
        f = frames.get(e["tag"])
        uni = next((u for u in experiments if u["family"] == "uniform" and u["k"] == e["k"] and frames.get(u["tag"]) is not None), None)
        if f is None or uni is None or uni["tag"] == e["tag"]:
            continue
        f = f.set_index("volume_id").loc[ref.index].reset_index()
        fu = frames[uni["tag"]].set_index("volume_id").loc[ref.index].reset_index()
        y, p = _arrays(f, names)
        jobs.append((y, p, _arrays(fu, names)[1], f["patient_id"].to_numpy(), n_boot))
        keys.append(e["tag"])
    # paired-bootstrap CIs (AUROC and AUPRC) against the all-slice reference (the previous phase)
    jobs_f, keys_f = [], []
    for e in experiments:
        f = frames.get(e["tag"])
        if f is None:
            continue
        f = f.set_index("volume_id").loc[ref.index].reset_index()
        y, p = _arrays(f, names)
        jobs_f.append((y, p, p_ref, f["patient_id"].to_numpy(), n_boot))
        keys_f.append(e["tag"])
    if workers > 1 and (jobs or jobs_f):
        from multiprocessing import get_context
        with get_context("fork").Pool(workers) as pool:
            cis = dict(zip(keys, pool.map(_ci_job, jobs)))
            cis_full = dict(zip(keys_f, pool.map(_ci_full_job, jobs_f)))
    else:
        cis = dict(zip(keys, map(_ci_job, jobs)))
        cis_full = dict(zip(keys_f, map(_ci_full_job, jobs_f)))
    rows, per_label = [], []
    for e in experiments:
        f = frames[e["tag"]]
        if f is None:
            continue
        f = f.set_index("volume_id").loc[ref.index].reset_index()
        y, p = _arrays(f, names)
        lab = M.auroc_per_label(y, p)
        au, ap = float(np.nanmean(lab)), float(np.nanmean(M.auprc_per_label(y, p)))
        uni = next((u for u in experiments if u["family"] == "uniform" and u["k"] == e["k"] and frames.get(u["tag"]) is not None), None)
        lo = hi = d_uni = np.nan
        if uni is not None and uni["tag"] != e["tag"]:
            fu = frames[uni["tag"]].set_index("volume_id").loc[ref.index].reset_index()
            _, pu = _arrays(fu, names)
            d_uni = au - float(np.nanmean(M.auroc_per_label(y, pu)))
            lo, hi = cis[e["tag"]]
        mean_slices = e.get("mean_slices", np.nan)
        flops = mean_slices * ENCODER_GFLOPS_PER_SLICE + e.get("scout_gflops", 0.0)
        full = e.get("mean_n", np.nan) * ENCODER_GFLOPS_PER_SLICE
        row = {"tag": e["tag"], "family": e["family"], "k": e["k"], "seeds": f.attrs.get("seeds", np.nan) if hasattr(f, "attrs") else np.nan,
               "macro_auroc": au, "macro_auprc": ap, "d_auroc_vs_full": au - ref_au, "d_auprc_vs_full": ap - ref_ap,
               "worst_label_d": float(np.nanmin(lab - ref_lab)), "worst_label": names[int(np.nanargmin(lab - ref_lab))],
               "full_ci95_lo": cis_full[e["tag"]][0], "full_ci95_hi": cis_full[e["tag"]][1],
               "full_auprc_ci95_lo": cis_full[e["tag"]][2], "full_auprc_ci95_hi": cis_full[e["tag"]][3],
               "d_auroc_vs_uniform": d_uni, "ci95_lo": lo, "ci95_hi": hi,
               "ci_excludes_0": bool(lo > 0) if np.isfinite(lo) else False,
               "mean_slices": mean_slices, "flops_pct_of_full": 100 * flops / full if np.isfinite(full) else np.nan,
               "scout_gflops": e.get("scout_gflops", 0.0), "exit_rate": e.get("exit_rate", np.nan)}
        if teacher is not None and e.get("selection"):
            rec = slice_recall(e["selection"], teacher[split], list(f["volume_id"]))
            row["teacher_att_recall"] = float(rec.mean())
            per_label += [{"tag": e["tag"], "label": n, "teacher_att_recall": float(r)} for n, r in zip(names, rec)]
        rows.append(row)
        per_label += [{"tag": e["tag"], "label": n, "auroc": float(a), "d_auroc_vs_full": float(a - r)}
                      for n, a, r in zip(names, lab, ref_lab)]
    summary = pd.DataFrame(rows)
    if len(summary):
        summary = summary.sort_values(["k", "macro_auroc"], ascending=[True, False])
    summary.attrs["reference"] = {"macro_auroc": ref_au, "macro_auprc": ref_ap}
    return summary, pd.DataFrame(per_label)


def experiment_cost(selection_path: str | Path | None, split_ns: dict[str, int], k: int, family: str) -> dict:
    """Mean encoded slices on val (from the selection file; uniform / stride from the budget) and the scout cost."""
    mean_n = float(np.mean(list(split_ns.values())))
    if selection_path:
        sel = load_selection(selection_path)
        counts = [len(sel.indices(v)) for v in split_ns if v in sel]
        meta = sel.meta
        return {"mean_slices": float(np.mean(counts)), "mean_n": mean_n,
                "scout_gflops": float(meta.get("scout_gflops_per_volume", 0.0)),
                "exit_rate": meta.get("exit_rate", {}).get("val", np.nan) if isinstance(meta.get("exit_rate"), dict) else np.nan}
    if family == "stride":
        return {"mean_slices": float(np.mean([len(range(0, n, k)) for n in split_ns.values()])), "mean_n": mean_n, "scout_gflops": 0.0}
    return {"mean_slices": float(np.mean([min(k, n) for n in split_ns.values()])), "mean_n": mean_n, "scout_gflops": 0.0}


def write_tables(summary: pd.DataFrame, per_label: pd.DataFrame, out_dir: str | Path, split: str = "val") -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / f"summary_{split}.csv", index=False)
    per_label.to_csv(out_dir / f"per_label_{split}.csv", index=False)
    (out_dir / "reference.json").write_text(json.dumps(summary.attrs.get("reference", {}), indent=1))
