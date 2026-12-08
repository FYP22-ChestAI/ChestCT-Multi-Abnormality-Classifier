"""Phase 5, step 1b: a per-finding early-exit rule for LASS (fix for step 0b, cause 3).

Today's gate (Phase 3) uses ONE logit margin for all 18 findings: a scan exits after stage 1 when at most m=3 labels are
within delta=0.5 logits of their threshold, chosen on VALIDATION. Step 0b showed the exit costs -0.0011 macro, almost all on
lung opacity and atelectasis, whose stage-1 scores are unreliable further from the threshold than other findings'.

New rule: each finding j gets its own margin delta_j. A label is "uncertain" when |logit(p1_j) - logit(t_j)| < delta_j, and a
scan exits when at most m labels are uncertain. delta_j is the smallest margin at which the stage-1 decision agrees with
Phase 2 (all slices, the teacher) on at least `agree` of TRAIN scans beyond it -- fitted on the cross-fitted (out-of-fold)
stage-1 and teacher probabilities of the TRAIN split, so validation stays untouched for the comparison. (agree, m) is then
chosen on TRAIN by SIMULATED macro AUROC -- exited scans keep their stage-1 score, the others get Phase 2's full-slice score
(both out-of-fold on TRAIN) -- among gates whose train exit rate is at least today's (same or lower compute). The same
objective is run over the Phase-3 global rule's own grid, so the two families are compared like for like.

Writes outputs/selection/selections/ts_lass_fl_16+16_learned_pfexit.npz (exited: stage-1 slices; others: stage 1 + 2, from
the existing no-exit selection), its experiment config, and outputs/phase5/step1b/gate.json + gate_table.csv.

    python scripts/phase5/step1b_exit_rule.py                       # the Phase-3 scout (conv)
    python scripts/phase5/step1b_exit_rule.py --scout s64_local     # a Phase-5 scout's two-stage chain
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ct_model.selection.selection_file import build_selection, save_selection  # noqa: E402
from ct_model.training import metrics as M  # noqa: E402

SEL = ROOT / "outputs/selection"
OUT = ROOT / "outputs/phase5/step1b"
WORK = SEL / "two_stage/lass_fl_k16"
OLD, NOEXIT, NEW = "ts_lass_fl_16+16_learned_exit", "ts_lass_fl_16+16_learned", "ts_lass_fl_16+16_learned_pfexit"
SPLITS = ("train", "val", "test")
DELTAS = np.round(np.arange(0.0, 4.01, 0.25), 2)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load_sel(tag):
    z = np.load(SEL / "selections" / f"{tag}.npz")
    v, o, i = z["volume_ids"].astype(str), z["offsets"], z["indices"]
    return {x: np.sort(i[o[k]:o[k + 1]]) for k, x in enumerate(v)}, dict(zip(v, z["n_slices"])), json.loads(str(z["meta"]))


def per_label_deltas(margin, agree_mat, target):
    """Smallest delta per label with agreement >= target among scans whose margin >= delta (inf if never)."""
    out = np.full(margin.shape[1], np.inf)
    for j in range(margin.shape[1]):
        for d in DELTAS:
            m = margin[:, j] >= d
            if m.sum() >= 20 and agree_mat[m, j].mean() >= target:
                out[j] = d
                break
    return out


def main():
    global WORK, OLD, NOEXIT, NEW, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--scout", default="conv")
    args = ap.parse_args()
    if args.scout != "conv":
        sfx = f"_{args.scout}"
        WORK = SEL / f"two_stage/lass_fl_k16{sfx}"
        OLD, NOEXIT, NEW = f"ts_lass_fl_16+16_learned_exit{sfx}", f"ts_lass_fl_16+16_learned{sfx}", f"ts_lass_fl_16+16_learned_pfexit{sfx}"
        OUT = OUT.parent / f"step1b_{args.scout}"
    exp_name = "p5_lass_pfexit" if args.scout == "conv" else f"p5_lass_pfexit_{args.scout}"
    OUT.mkdir(parents=True, exist_ok=True)
    p1 = pickle.loads((WORK / "pass1.pkl").read_bytes())
    stage1 = pickle.loads((WORK / "stage1.pkl").read_bytes())
    t = np.load(SEL / "teacher/teacher.npz")
    thr = np.where(np.isnan(p1.thresholds), 0.5, p1.thresholds)
    ex_old, nsl, meta_old = load_sel(OLD)
    ne, _, _ = load_sel(NOEXIT)

    # teacher decisions at its own max-F1 thresholds (as the Phase-3 gate did), per split
    ids, margin, agree = {}, {}, {}
    for s in SPLITS:
        ids[s] = t[f"{s}_volume_ids"].astype(str)
        if len(ids[s]) != len(p1.probs[s]):
            raise SystemExit(f"{s}: teacher and pass-1 differ in length")
        margin[s] = np.abs(logit(p1.probs[s]) - logit(thr)[None])
    # teacher thresholds: max-F1 on TRAIN labels (cross-fitted teacher probs)
    ytr = _train_labels(ids["train"])
    t_thr = M.max_f1_thresholds(ytr, t["train_probs"])
    t_thr = np.where(np.isnan(t_thr), 0.5, t_thr)
    for s in SPLITS:
        dec_t = t[f"{s}_probs"] >= t_thr[None]
        dec_1 = p1.probs[s] >= thr[None]
        agree[s] = dec_t == dec_1

    # today's gate, measured on TRAIN for reference
    d0, m0 = meta_old["delta"], meta_old["max_uncertain"]
    old_ex = {s: (margin[s] < d0).sum(1) <= m0 for s in SPLITS}
    rate0 = old_ex["train"].mean()
    sim = lambda ex: float(np.nanmean(M.auroc_per_label(ytr, np.where(ex[:, None], p1.probs["train"], t["train_probs"]))))
    sim_full = float(np.nanmean(M.auroc_per_label(ytr, t["train_probs"])))
    rows = [{"rule": "phase3_global(chosen)", "agree_target": None, "delta": d0, "m": m0, "train_sim_auroc": sim(old_ex["train"]),
             **_stats(old_ex, agree, margin)}]
    best_global = None
    for d in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        for m in range(0, 7):
            ex = {s: (margin[s] < d).sum(1) <= m for s in SPLITS}
            st = {"train_sim_auroc": sim(ex["train"]), **_stats(ex, agree, margin)}
            rows.append({"rule": "global", "agree_target": None, "delta": d, "m": m, **st})
            if ex["train"].mean() >= rate0 - 1e-9 and (best_global is None or st["train_sim_auroc"] > best_global[1]):
                best_global = ((d, m), st["train_sim_auroc"], st["train_exit_rate"])

    best = None
    for target in (0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99):
        dj = per_label_deltas(margin["train"], agree["train"], target)
        for m in range(0, 7):
            ex = {s: (margin[s] < dj[None]).sum(1) <= m for s in SPLITS}
            st = {"train_sim_auroc": sim(ex["train"]), **_stats(ex, agree, margin)}
            rows.append({"rule": "per_finding", "agree_target": target, "delta": None, "m": m, **st})
            if ex["train"].mean() >= rate0 - 1e-9 and (best is None or st["train_sim_auroc"] > best[2]["train_sim_auroc"]):
                best = (target, m, st, dj, ex)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "gate_table.csv", index=False)
    if best is None:
        raise SystemExit("no per-finding gate reaches today's exit rate")
    target, m, st, dj, ex = best

    # build the selection: exited -> stage-1 slices, else -> stage 1 + stage 2 (no-exit selection)
    chosen, ns = {}, {}
    for s in SPLITS:
        for i, v in enumerate(ids[s]):
            s1 = np.sort(np.asarray(stage1.indices[s][i]))
            if not np.isin(s1, ne[v]).all():
                raise SystemExit(f"{v}: stage-1 slices not inside the no-exit selection")
            if old_ex[s][i] and not np.array_equal(s1, ex_old[v]):
                raise SystemExit(f"{v}: stage-1 slices differ from the old exit selection")
            chosen[v], ns[v] = (s1 if ex[s][i] else ne[v]), nsl[v]
    meta = {**{k: v for k, v in meta_old.items() if k not in ("exit_table", "delta", "max_uncertain", "exit_rate", "mean_slices")},
            "exit": True, "gate": "per_finding", "agree_target": target, "max_uncertain": int(m),
            "deltas_per_label": [None if not np.isfinite(x) else float(x) for x in dj],
            "exit_rate": {s: float(ex[s].mean()) for s in SPLITS},
            "mean_slices": {s: float(np.mean([len(chosen[v]) for v in ids[s]])) for s in SPLITS}}
    path = save_selection(build_selection(chosen, ns, meta), SEL / "selections" / f"{NEW}.npz")

    ref = yaml.safe_load((SEL / "experiments" / f"{OLD}.yaml").read_text())
    ref["name"] = exp_name
    ref["data"]["train_slice_sampler"]["selection"] = str(path.relative_to(ROOT))
    ref["data"]["eval_slice_sampler"]["selection"] = str(path.relative_to(ROOT))
    (ROOT / f"configs/model/experiments/{exp_name}.yaml").write_text(
        "# Phase 5 step 1b: Phase-3 LASS (two-stage 16+16, learned acquisition) with a per-finding early-exit gate fitted on\n"
        "# TRAIN (scripts/phase5/step1b_exit_rule.py); heads recipe identical to p3_ts_lass_fl_16+16_learned_exit.\n"
        + yaml.safe_dump(ref, sort_keys=False))

    labs = _labels()
    gate = {"agree_target": target, "max_uncertain": int(m), "deltas": dict(zip(labs, meta["deltas_per_label"])),
            "phase3_gate": {"delta": d0, "max_uncertain": m0}, "selection": str(path.relative_to(ROOT)),
            "exit_rate": meta["exit_rate"], "mean_slices": meta["mean_slices"],
            "old_exit_rate": {s: float(old_ex[s].mean()) for s in SPLITS},
            "old_mean_slices": meta_old["mean_slices"], "train_stats": st,
            "train_sim_auroc": {"no_exit(teacher)": sim_full, "phase3_gate": sim(old_ex["train"]), "per_finding_gate": st["train_sim_auroc"],
                                "best_global_same_rate": {"delta_m": best_global[0], "auroc": best_global[1], "exit_rate": best_global[2]}}}
    (OUT / "gate.json").write_text(json.dumps(gate, indent=1))
    print(json.dumps(gate, indent=1))
    print(table.to_string())


def _stats(ex, agree, margin):
    return {"train_exit_rate": float(ex["train"].mean()), "val_exit_rate": float(ex["val"].mean()),
            "train_disagree_exited": float((~agree["train"][ex["train"]]).sum() / max(len(ex["train"]), 1)),
            "train_agree_exited": float(agree["train"][ex["train"]].mean()) if ex["train"].any() else 1.0,
            "val_agree_exited": float(agree["val"][ex["val"]].mean()) if ex["val"].any() else 1.0}


def _labels():
    cols = pd.read_csv(ROOT / "outputs/experiments/abmil_perlabel_mixed_dale2s_lora_dale2s_kernel_v2/0b5dffaa/seed0/predictions_val.csv",
                       nrows=0).columns
    return [c[5:] for c in cols if c.startswith("prob_")]


def _train_labels(vids):
    """0/1 training labels in the teacher's volume order, from the ingest run's label table."""
    from ct_model.selection.context import SelectionContext
    ctx = SelectionContext.open("outputs/experiments/abmil_perlabel_mixed_dale2s_lora_dale2s_kernel_v2/0b5dffaa", device="cpu")
    d = ctx.split("train")
    if list(d.volume_ids) != list(vids):
        raise SystemExit("train volume order differs between the context and the teacher")
    return np.asarray(d.y, dtype=float)


if __name__ == "__main__":
    main()
