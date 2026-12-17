"""Phase A8, part 3: continue every learned part of the LASS selector on RAD train, then select slices with it.

    python scripts/rad_chestct/a8_selector.py fit        # teacher -> scout -> pass-1 head -> acquisition -> exit gate
    python scripts/rad_chestct/a8_selector.py select     # re-fitted and even-spacing selections of train + val300 (+ holdout)
    python scripts/rad_chestct/a8_selector.py heads      # LASS B heads (5 seeds) on both selections
    python scripts/rad_chestct/a8_selector.py merge      # holdout blocks -> run a8_hold with one thumbnail file

Protocol: docs/rad_chestct/a8_remaining_questions.md. Starts from the CT-RATE parts used by a5_lass_select.py; trains on
RAD train, stops on val300, and sets the exit gate's width so that val300 exits as often as with the frozen selector.
RAD test is never loaded. Holdout labels are never read here. Everything is written to outputs/rad_chestct/a8/selector/
and data/rad_chestct/selections/ (git-ignored).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a5_lass_select as A5  # noqa: E402  (also puts scripts/model and scripts/phase5 on the path)
import phase3 as P3  # noqa: E402
import step3_extend_lass as X3  # noqa: E402

from ct_model.selection import two_stage as TS  # noqa: E402
from ct_model.selection.context import SelectionContext, patient_folds  # noqa: E402
from ct_model.selection.geometry import uniform  # noqa: E402
from ct_model.selection.heads import forward_bags, train_heads  # noqa: E402
from ct_model.selection.scout import export_scout, load_scout, train_scout  # noqa: E402
from ct_model.selection.scout_cache import ScoutCache  # noqa: E402
from ct_model.selection.selection_file import build_selection, load_selection, save_selection  # noqa: E402
from ct_model.selection.teacher import TeacherSplit, _pack, ensemble_outputs  # noqa: E402
from ct_model.training import metrics as M  # noqa: E402
from ct_model.utils.log import say  # noqa: E402

RUN, POOL, HOLD = "a6_f100_d0", "a6_pool_s2", "a8_hold"
LR, EPOCHS, FOLDS, K1, K2 = 1e-4, 15, 5, 16, 16
W = A5.ROOT / "outputs/rad_chestct/a8/selector"
SEL = A5.SEL_OUT
FROZEN = SEL / f"{X3.TAG}_rad_{POOL}.npz"


def state(model) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def context(run: str, prevalence=None):
    base = SelectionContext.open(A5.ROOT / P3.REFERENCE)
    ctx = A5.RadContext.from_base(base, run, prevalence)
    return base, ctx


def rad_prevalence(ctx) -> np.ndarray:
    return np.nan_to_num(np.nanmean(ctx.split("train").y, axis=0), nan=0.0)   # mosaic has no RAD label: weight 0


def saved(path: Path, make):
    if path.is_file():
        return pickle.loads(path.read_bytes())
    out = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out


def teacher(base, ctx, dev) -> dict[str, TeacherSplit]:
    """Phase-3 ABMIL heads continued on RAD: cross-fitted attention on train, the 5-seed ensemble on val300."""
    tr, va = ctx.split("train"), ctx.split("val")
    start = [state(t.model) for t in base.reference]
    C, names = len(base.label_names), base.label_names

    def fit(keep, s):
        return train_heads(base.cfg, C, names, lambda i, ep, rng: tr.bags[keep[i]], tr.y[keep], va.bags, va.y, tr.bags[:1],
                           seed=s, device=dev, epochs=EPOCHS, init=start[s], lr=LR, log=say)
    folds, atts, probs = patient_folds(tr.patient_ids, FOLDS, 0), [None] * len(tr), np.zeros((len(tr), C), np.float32)
    for f in range(FOLDS):
        say(f"teacher fold {f + 1}/{FOLDS}")
        held = np.nonzero(folds == f)[0]
        p, a = forward_bags(fit(np.nonzero(folds != f)[0], f), [tr.bags[i] for i in held], dev, attention=True)
        probs[held] = p
        for i, ai in zip(held, a):
            atts[i] = ai
    say("teacher, all train, 5 seeds")
    vp, va_att = ensemble_outputs([fit(np.arange(len(tr)), s) for s in range(len(start))], va.bags, dev)
    return {"train": TeacherSplit(np.array(tr.volume_ids), *_pack(atts), probs, folds),
            "val": TeacherSplit(np.array(va.volume_ids), *_pack(va_att), vp.astype(np.float32))}


def pass_one(base, ctx, stage1, dev) -> dict:
    """The CT-RATE pass-1 head continued on RAD stage-1 slices: cross-fitted on train, one model for everything else."""
    tr, va = ctx.split("train"), ctx.split("val")
    start = torch.load(X3.X / "pass1_full.pt", map_location="cpu", weights_only=True)
    C, names = len(base.label_names), base.label_names
    vb = [b[i] for b, i in zip(va.bags, stage1["val"])]

    def fit(rows, s):
        def bag(i, ep, rng):
            idx = stage1["train"][rows[i]]
            b = tr.bags[rows[i]]
            return b[np.unique(np.clip(idx + rng.integers(-1, 2, len(idx)), 0, b.shape[0] - 1))]
        return train_heads(base.cfg, C, names, bag, tr.y[rows], vb, va.y, tr.bags[:1], seed=s, device=dev, epochs=EPOCHS,
                           init=start, lr=LR, log=say)
    folds, probs = patient_folds(tr.patient_ids, FOLDS, 0), {"train": np.zeros((len(tr), C), np.float32)}
    for f in range(FOLDS):
        say(f"pass-1 fold {f + 1}/{FOLDS}")
        held = np.nonzero(folds == f)[0]
        probs["train"][held], _ = forward_bags(fit(np.nonzero(folds != f)[0], f), [tr.bags[i][stage1["train"][i]] for i in held], dev)
    say("pass-1, all train")
    full = fit(np.arange(len(tr)), 100)
    probs["val"], _ = forward_bags(full, vb, dev)
    return {"probs": probs, "thresholds": M.max_f1_thresholds(va.y, probs["val"]), "full": state(full)}


def stage_one(ctx, split: str, scout_dir: Path) -> list[np.ndarray]:
    return P3.run_selector(ctx, "lass_fl", K1, str(scout_dir), splits=(split,))[split]


def fit(dev) -> None:
    W.mkdir(parents=True, exist_ok=True)
    base, ctx = context(RUN)
    ctx._prev = rad_prevalence(ctx)
    tr, va = ctx.split("train"), ctx.split("val")
    T = saved(W / "teacher.pkl", lambda: teacher(base, ctx, dev))

    thumbs, _ = A5.scout_dirs(POOL)
    cache = {s: ScoutCache(thumbs, s) for s in ("train", "val")}
    ck = torch.load(A5.ROOT / P3.OUT / "scouts/conv/scout.pt", map_location="cpu", weights_only=True)
    train_scout(cache["train"], cache["val"], T["train"], T["val"], tr.volume_ids, va.volume_ids,
                dict(zip(tr.volume_ids, tr.bags)).__getitem__, base.reference[0].model.feature_norm, len(base.label_names),
                W / "scout", dev, epochs=EPOCHS, lr=LR, init=ck["model"])
    scout = load_scout(W / "scout/scout.pt", dev)
    for s, d in (("train", tr), ("val", va)):
        if not (W / f"scout/outputs_{s}.npz").is_file():
            export_scout(scout, cache[s], d.volume_ids, W / f"scout/outputs_{s}.npz", dev)

    stage1 = saved(W / "stage1.pkl", lambda: {s: stage_one(ctx, s, W / "scout") for s in ("train", "val")})
    p1 = saved(W / "pass1.pkl", lambda: pass_one(base, ctx, stage1, dev))
    bags1 = TS.StageOneBags(stage1)
    if not (W / "acquisition.pt").is_file():
        start = torch.load(X3.WORK / "acquisition.pt", map_location="cpu", weights_only=True)
        net, info = TS.train_acquisition(ctx, T, bags1, dev, epochs=EPOCHS, lr=LR, init=start)
        torch.save(net.state_dict(), W / "acquisition.pt")
        (W / "acquisition.json").write_text(json.dumps(info, indent=1))

    # exit gate: the frozen rule (at most m uncertain findings), its width set to the frozen selector's val300 exit rate
    frozen = load_selection(FROZEN)
    _, m = X3.gate_from_meta()
    target = float(np.mean([len(frozen.indices(v)) <= K1 for v in va.volume_ids]))
    rate = lambda d: float(TS.exit_mask(p1["probs"]["val"], p1["thresholds"], d, m).mean())  # noqa: E731
    grid = np.linspace(0.05, 3.0, 591)
    delta = float(min(grid, key=lambda d: abs(rate(d) - target)))
    gate = {"max_uncertain": m, "delta": delta, "val300_exit_rate": rate(delta), "frozen_val300_exit_rate": target}
    (W / "gate.json").write_text(json.dumps(gate, indent=1))
    say(f"exit gate {gate}")


def choose(base, ctx, split, scout_dir, dev, head, net, p1, gate, crossfit=None) -> list[np.ndarray]:
    d = ctx.split(split)
    s1 = stage_one(ctx, split, scout_dir)
    probs = crossfit if crossfit is not None else forward_bags(head, [b[i] for b, i in zip(d.bags, s1)], dev)[0]
    bags1 = TS.StageOneBags({split: s1})
    q = TS.predict_cell_mass(net, ctx, split, bags1, dev)
    ex = TS.exit_mask(probs, p1["thresholds"], gate["delta"], gate["max_uncertain"])
    idx = TS.stage_two(bags1, split, [b.shape[0] for b in d.bags], K2, probs, q, ex, "learned")
    say(f"  re-fitted selector on {split}: {np.mean([len(np.unique(i)) for i in idx]):.2f} slices, exit rate {ex.mean():.3f}")
    return [np.unique(i) for i in idx]


def select(dev) -> None:
    from ct_model.training.trainer import build_model
    base, ctx = context(RUN)
    ctx._prev = rad_prevalence(ctx)
    p1, gate = pickle.loads((W / "pass1.pkl").read_bytes()), json.loads((W / "gate.json").read_text())
    head = build_model(base.cfg, 1024, base.label_names)
    head.load_state_dict(p1["full"])
    head.to(dev)
    net = TS.AcquisitionNet(len(base.label_names), in_dim=1024).to(dev)
    net.load_state_dict(torch.load(W / "acquisition.pt", map_location=dev, weights_only=True))
    net.eval()
    todo = [(ctx, "train", W / "scout", p1["probs"]["train"]), (ctx, "val", W / "scout", None)]
    frozen = {v: load_selection(FROZEN).indices(v) for s in ("train", "val") for v in ctx.split(s).volume_ids}
    hold = SEL / f"{X3.TAG}_rad_{HOLD}.npz"
    if hold.is_file():
        _, hctx = context(HOLD, ctx._prev)
        ids, folder = hctx.split("val").volume_ids, W / "scout_hold"
        folder.mkdir(exist_ok=True)
        export_scout(load_scout(W / "scout/scout.pt", dev), ScoutCache(A5.scout_dirs(HOLD)[0], "val"), ids, folder / "outputs_val.npz", dev)
        todo.append((hctx, "val", folder, None))
        h = load_selection(hold)
        frozen |= {v: h.indices(v) for v in ids}
    refit, even, ns = {}, {}, {}
    for c, split, scout_dir, cf in todo:
        d = c.split(split)
        for v, i, b in zip(d.volume_ids, choose(base, c, split, scout_dir, dev, head, net, p1, gate, cf), d.bags):
            n = b.shape[0]
            refit[v], even[v], ns[v] = i, uniform(n, len(np.unique(frozen[v]))), n
    k = {name: float(np.mean([len(np.unique(x[v])) for v in ns])) for name, x in (("frozen", frozen), ("refit", refit), ("even", even))}
    overlap = float(np.mean([len(np.intersect1d(refit[v], frozen[v])) / len(np.unique(frozen[v])) for v in ns]))
    tag = "_hold" if hold.is_file() else ""
    for name, x in (("refit", refit), ("even", even)):
        save_selection(build_selection(x, ns, {"made_by": "a8_selector.py", "gate": gate, "mean_slices": k[name]}), SEL / f"a8_{name}{tag}.npz")
    info = {"volumes": len(ns), "mean_slices": k, "share_of_frozen_slices_kept": overlap}
    (W / f"select{tag}.json").write_text(json.dumps(info, indent=1))
    say(f"selections{tag}: {info}")


def heads(_dev) -> None:
    from a6_train import adapt_config
    from ct_model.training.trainer import AlreadyTrained, train_experiment
    for name in ("refit", "even"):
        sel = str((SEL / f"a8_{name}.npz").relative_to(A5.ROOT))
        for seed in range(5):
            cfg = adapt_config("lass", "B", RUN, seed)
            data = dataclasses.replace(cfg.data, train_slice_sampler={**cfg.data.train_slice_sampler, "selection": sel},
                                       eval_slice_sampler={**cfg.data.eval_slice_sampler, "selection": sel})
            cfg = dataclasses.replace(cfg, name=f"a8_lass_B_{name}", data=data, output_dir="outputs/rad_chestct/a8/runs")
            try:
                r = train_experiment(cfg)
                say(f"A8 {cfg.name} seed{seed}: val macro AUROC {r.val_summary['macro_auroc']:.4f}")
            except AlreadyTrained:
                say(f"A8 {cfg.name} seed{seed}: already trained")


def merge(_dev) -> None:
    """Holdout blocks -> one run (a8_hold) and one thumbnail file in the run's volume order."""
    import subprocess
    man = A5.ROOT / "data/rad_chestct/manifest"
    v = pd.read_csv(man / "a8_holdout.csv")
    blocks = sorted(v.block.unique())
    if not all((man / f"a8_keys/block{b}.done").is_file() for b in blocks):
        raise SystemExit("the holdout is not complete yet")
    keys = man / "a8_keys/holdout.txt"
    keys.write_text("\n".join(v.volume_id) + "\n")
    subprocess.run([sys.executable, "scripts/rad_chestct/a5_build_run.py", "--run", HOLD, "--train-keys", str(man / "a8_keys/none.txt"),
                    "--val-keys", str(keys)], check=True)
    _, ctx = context(HOLD, None)
    recs = ctx.data.records("val", None)
    old = {i: c for b in blocks for c in [ScoutCache(A5.scout_dirs(f"{HOLD}_b{b}")[0], "val")] for i in c.volume_ids}
    folder = A5.scout_dirs(HOLD)[0]
    folder.mkdir(parents=True, exist_ok=True)
    off = np.concatenate([[0], np.cumsum([r.n_slices for r in recs])]).astype(np.int64)
    out = np.memmap(folder / "scout64_val.u8", dtype=np.uint8, mode="w+", shape=(int(off[-1]), 64, 64))
    for i, r in enumerate(recs):
        out[off[i]:off[i + 1]] = old[r.volume_id].volume(r.volume_id)
    out.flush()
    (folder / "scout64_val.json").write_text(json.dumps({"volume_ids": [r.volume_id for r in recs], "offsets": off.tolist(), "size": 64}))
    say(f"a8_hold: {len(recs)} of {len(v)} scans passed QC, thumbnails merged")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fit", "select", "heads", "merge"])
    {"fit": fit, "select": select, "heads": heads, "merge": merge}[ap.parse_args().step](P3._device())


if __name__ == "__main__":
    main()
