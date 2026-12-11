"""Phase 3: trained, label-aware slice selection (LASS) and its baselines -- every step, one sub-command.

    python scripts/model/phase3.py scout-cache                      # 64 px uint8 copy of every slice (once)
    python scripts/model/phase3.py teacher                          # full-slice attention targets (cross-fitted)
    python scripts/model/phase3.py train-scout --name conv --context conv
    python scripts/model/phase3.py export-scout --name conv         # scout outputs for every volume + measured cost
    python scripts/model/phase3.py select --selector lass_fl --k 16 # one selector, one budget -> a selection file
    python scripts/model/phase3.py two-stage --stage1 uniform --k1 8 --k2 8 --policy learned   # V2 (V3: lass_fl + --exit)
    python scripts/model/phase3.py v5 --k 8                          # end-to-end fine-tuned scout
    python scripts/model/phase3.py experiment --tag <selection tag> # experiment YAML: heads retrained on that selection
    python scripts/model/phase3.py experiment --uniform 16          # the uniform baseline (random_k train, uniform_k eval)
    python scripts/model/phase3.py compare                          # VAL comparison table of everything trained
    python scripts/model/phase3.py check-uniform --k 48             # 3.1 exit check: frozen heads, uniform K vs all

Then train heads per experiment with the normal trainer (5 seeds):
    python scripts/model/train_mil.py --experiment outputs/selection/experiments/<tag>.yaml --seed 0

Everything is written under outputs/selection/ and every step skips work that already exists. VAL only; the
test split is scored once at the end (scripts/model/evaluate_mil.py + clinical_report.py on the chosen config).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import zlib
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import yaml

from ct_preprocessing.cli import friendly_errors
from ct_model.utils.log import say, stream_logs

REFERENCE = "outputs/experiments/abmil_perlabel_mixed_dale2s_lora_dale2s_kernel_v2/0b5dffaa"
OUT = Path("outputs/selection")
SPLITS = ("train", "val", "test")


def _ctx(args, device="cpu"):
    from ct_model.selection.context import SelectionContext
    return SelectionContext.open(args.reference, device=device)


def _device(name="auto"):
    return torch.device("cuda" if name in ("auto", "cuda") and torch.cuda.is_available() else "cpu")


def _teacher():
    from ct_model.selection.teacher import load_teacher
    path = OUT / "teacher" / "teacher.npz"
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing -- run: python scripts/model/phase3.py teacher")
    return load_teacher(path)


# ------------------------------------------------------------------ data steps
def cmd_scout_cache(args):
    from ct_model.selection.scout_cache import build_scout_cache
    ctx = _ctx(args)
    for split in args.splits:
        build_scout_cache(ctx.data.records(split, None), OUT / "scout_cache", split, args.size, _device(), args.workers)


def cmd_teacher(args):
    from ct_model.selection.teacher import export_teacher
    path = OUT / "teacher" / "teacher.npz"
    if path.is_file():
        say(f"{path} exists -- skipped")
        return
    dev = _device()
    export_teacher(_ctx(args, dev), path, dev, n_folds=args.folds)


def cmd_train_scout(args):
    from ct_model.selection.scout import train_scout
    from ct_model.selection.scout_cache import ScoutCache
    dev = _device()
    ctx = _ctx(args)
    teacher = _teacher()
    tr, va = ctx.split("train"), ctx.split("val")
    emb = dict(zip(tr.volume_ids, tr.bags))
    train_scout(ScoutCache(OUT / "scout_cache", "train", args.size), ScoutCache(OUT / "scout_cache", "val", args.size),
                teacher["train"], teacher["val"], tr.volume_ids, va.volume_ids, emb.__getitem__,
                ctx.reference[0].model.feature_norm, len(ctx.label_names), OUT / "scouts" / args.name, dev,
                context=args.context, epochs=args.epochs, cos_weight=args.cos_weight, width=args.width, lr=args.lr,
                local_weight=args.local_weight, strata=tuple(args.strata), size=args.size, sharpen=args.sharpen)


def cmd_export_scout(args):
    from ct_model.selection.scout import export_scout, load_scout, scout_flops
    from ct_model.selection.scout_cache import ScoutCache
    dev = _device()
    ctx = _ctx(args)
    folder = OUT / "scouts" / args.name
    model = load_scout(folder / "scout.pt", dev)
    for split in SPLITS:
        path = folder / f"outputs_{split}.npz"
        if path.is_file():
            continue
        say(f"scout {args.name}: exporting {split}")
        export_scout(model, ScoutCache(OUT / "scout_cache", split, args.size), ctx.split(split).volume_ids, path, dev)
    mean_n = int(round(np.mean([b.shape[0] for b in ctx.split("val").bags])))
    flops = scout_flops(model, mean_n, args.size, dev)
    cost = {"gflops_per_volume_at_mean_n": flops / 1e9, "mean_n": mean_n, "size": args.size,
            "encoder_gflops_per_volume_at_mean_n": 119.3 * mean_n,
            "pct_of_full_encoder": 100 * flops / 1e9 / (119.3 * mean_n),
            "params": sum(p.numel() for p in model.parameters())}
    (folder / "cost.json").write_text(json.dumps(cost, indent=1))
    say(f"scout {args.name} cost: {cost}")


# ------------------------------------------------------------------ selection
_G = {}


def _one_blas_thread():
    """Pool workers: one BLAS thread each (16 workers x default BLAS threads oversubscribes the CPU)."""
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    torch.set_num_threads(1)


def _select_one(job):
    from ct_model.selection.selectors import VolumeInputs, select
    split, vid, n = job
    so = _G["scout"].get(split)
    t = _G["teacher"].get(split)
    sc = so.get(vid) if so is not None else {}
    v = VolumeInputs(n=n, emb=sc.get("emb"), rel=sc.get("rel"), pi_attn=sc.get("pi_attn"),
                     teacher_att=t.attention(vid) if t is not None else None)
    if _G.get("img"):                       # training-free: features from the raw 64 px thumbnails, no scout
        from ct_model.selection.image_stats import features
        u8 = _G["img"][split].volume(vid)
        if len(u8) != n:
            raise ValueError(f"{vid}: {len(u8)} thumbnails vs {n} slices")
        v.emb = features(u8, _G["opts"]["features"])
    o = _G["opts"]
    return split, vid, select(o["selector"], v, o["k"], prevalence=o["prevalence"], weights=o["weights"],
                              graph=o["graph"], knn=o["knn"], seed=zlib.crc32(vid.encode()))


def run_selector(ctx, selector, k, scout_name, weights="prevalence", graph="directed", knn=10, workers=16,
                 splits=SPLITS, features: str | None = None) -> dict[str, list[np.ndarray]]:
    from ct_model.selection.scout import ScoutOutputs
    from ct_model.selection.selectors import NEEDS_SCOUT, ORACLES
    img = {}
    if features:
        from ct_model.selection.scout_cache import ScoutCache
        img = {s: ScoutCache(OUT / "scout_cache", s) for s in splits}
    scout = {s: ScoutOutputs(OUT / "scouts" / scout_name / f"outputs_{s}.npz") for s in splits} \
        if selector in NEEDS_SCOUT and not features else {}
    teacher = _teacher() if selector in ORACLES else {}
    _G.update(scout=scout, teacher=teacher, img=img, opts={"selector": selector, "k": k, "prevalence": ctx.train_prevalence(),
                                                             "weights": weights, "graph": graph, "knn": knn, "features": features})
    jobs = [(s, v, n) for s in splits for v, n in ctx.split(s).n_slices.items()]
    with get_context("fork").Pool(workers, initializer=_one_blas_thread) as pool:
        res = pool.map(_select_one, jobs, chunksize=64)
    by = {(s, v): idx for s, v, idx in res}
    return {s: [by[(s, v)] for v in ctx.split(s).volume_ids] for s in splits}


def _scout_cost(scout_name):
    p = OUT / "scouts" / scout_name / "cost.json"
    return json.loads(p.read_text())["gflops_per_volume_at_mean_n"] if p.is_file() else 0.0


def _save(ctx, tag, indices: dict[str, list[np.ndarray]], meta: dict) -> Path:
    from ct_model.selection.selection_file import build_selection, save_selection
    chosen, ns = {}, {}
    for s, lst in indices.items():
        d = ctx.split(s)
        for v, idx, n in zip(d.volume_ids, lst, [b.shape[0] for b in d.bags]):
            chosen[v], ns[v] = idx, n
    meta = {**meta, "mean_slices": {s: float(np.mean([len(i) for i in lst])) for s, lst in indices.items()}}
    path = save_selection(build_selection(chosen, ns, meta), OUT / "selections" / f"{tag}.npz")
    say(f"selection {tag}: mean slices {meta['mean_slices']} -> {path}")
    return path


def cmd_select(args):
    from ct_model.selection.selectors import NEEDS_SCOUT, ORACLES
    if args.features:
        return _select_image_stats(args)
    tag = args.tag or f"{args.selector}_k{args.k}" + (f"_{args.weights}" if args.weights != "prevalence" else "") + \
        (f"_{args.graph}" if args.graph != "directed" and args.selector == "lass_fl" else "") + \
        (f"_{args.scout}" if args.scout != "conv" and args.selector in NEEDS_SCOUT else "")
    if (OUT / "selections" / f"{tag}.npz").is_file():
        say(f"selection {tag} exists -- skipped")
        return
    ctx = _ctx(args)
    idx = run_selector(ctx, args.selector, args.k, args.scout, args.weights, args.graph, args.knn, args.workers)
    scout_g = _scout_cost(args.scout) if args.selector in NEEDS_SCOUT else 0.0
    _save(ctx, tag, idx, {"selector": args.selector, "k": args.k, "scout": args.scout if args.selector in NEEDS_SCOUT else None,
                          "weights": args.weights, "graph": args.graph, "knn": args.knn, "deployable": args.selector not in ORACLES,
                          "scout_gflops_per_volume": scout_g, "family": args.selector})


IMG_SELECTORS = ("facility", "dpp", "divprune", "pagerank_topk", "pagerank_segment")


def _select_image_stats(args):
    """Training-free selection: a label-free selector on fixed image features of the 64 px thumbnails (no scout)."""
    from ct_model.selection.image_stats import selection_gflops
    if args.selector not in IMG_SELECTORS:
        raise ValueError(f"--features works with {IMG_SELECTORS}, not {args.selector!r}")
    tag = args.tag or f"{args.selector}_k{args.k}_img_{args.features}"
    if (OUT / "selections" / f"{tag}.npz").is_file():
        say(f"selection {tag} exists -- skipped")
        return
    # light path: volume ids and slice counts from the thumbnail cache (no embedding bags in memory)
    from ct_model.selection.scout_cache import ScoutCache
    from ct_model.selection.selection_file import build_selection, save_selection
    caches = {s: ScoutCache(OUT / "scout_cache", s) for s in SPLITS}
    _G.update(scout={}, teacher={}, img=caches, opts={"selector": args.selector, "k": args.k, "prevalence": None,
                                                      "weights": "equal", "graph": "directed", "knn": args.knn,
                                                      "features": args.features})
    jobs = [(s, v, int(c.offsets[i + 1] - c.offsets[i])) for s, c in caches.items() for i, v in enumerate(c.volume_ids)]
    with get_context("fork").Pool(args.workers, initializer=_one_blas_thread) as pool:
        res = pool.map(_select_one, jobs, chunksize=64)
    ns = {v: n for _, v, n in jobs}
    chosen = {v: idx for _, v, idx in res}
    val_n = [int(c) for c in np.diff(caches["val"].offsets)]
    g = float(np.mean([selection_gflops(n, args.k, args.features, args.selector, args.knn) for n in val_n]))
    meta = {"selector": args.selector, "k": args.k, "features": args.features, "knn": args.knn,
            "trained_selector": False, "deployable": True, "scout_gflops_per_volume": g,
            "family": f"img_{args.features}_{args.selector}",
            "mean_slices": {s: float(np.mean([len(chosen[v]) for v in c.volume_ids])) for s, c in caches.items()}}
    path = save_selection(build_selection(chosen, ns, meta), OUT / "selections" / f"{tag}.npz")
    say(f"selection {tag}: mean slices {meta['mean_slices']} -> {path}")


def cmd_img_cost(args):
    """Measured CPU time of the training-free selectors (one thread): thumbnails -> features -> selector, per volume."""
    import time
    from threadpoolctl import threadpool_limits
    from ct_model.selection.image_stats import FEATURES, features, selection_gflops
    from ct_model.selection.scout_cache import ScoutCache
    from ct_model.selection.selectors import VolumeInputs, select
    from ct_model.selection.geometry import uniform
    cache = ScoutCache(OUT / "scout_cache", "val")
    vids = cache.volume_ids[:: max(1, len(cache.volume_ids) // args.volumes)][: args.volumes]
    rows = []
    with threadpool_limits(1):
        torch.set_num_threads(1)
        vols = [cache.volume(v) for v in vids]
        t0 = time.perf_counter()
        for u8 in vols:
            uniform(len(u8), args.k)
        rows.append({"features": "-", "selector": "uniform", "ms_per_volume": 1e3 * (time.perf_counter() - t0) / len(vols),
                     "gflops_per_volume": 0.0})
        for kind in FEATURES:
            t0 = time.perf_counter()
            embs = [features(u8, kind) for u8 in vols]
            feat_ms = 1e3 * (time.perf_counter() - t0) / len(vols)
            for sel in IMG_SELECTORS:
                t0 = time.perf_counter()
                for e in embs:
                    select(sel, VolumeInputs(n=len(e), emb=e), args.k)
                rows.append({"features": kind, "selector": sel, "feature_ms": feat_ms,
                             "selector_ms": 1e3 * (time.perf_counter() - t0) / len(vols),
                             "ms_per_volume": feat_ms + 1e3 * (time.perf_counter() - t0) / len(vols),
                             "gflops_per_volume": float(np.mean([selection_gflops(len(e), args.k, kind, sel) for e in embs]))})
    import pandas as pd
    df = pd.DataFrame(rows)
    df["mean_n"] = float(np.mean([len(v) for v in vols]))
    df["k"] = args.k
    out = OUT / "img_cost.csv"
    df.to_csv(out, index=False)
    print(df.round(3).to_string(index=False))
    say(f"{len(vols)} val volumes, one CPU thread -> {out}")


def cmd_two_stage(args):
    from ct_model.selection import two_stage as TS
    tag = args.tag or f"ts_{args.stage1}_{args.k1}+{args.k2}_{args.policy}" + ("_exit" if args.exit else "") + \
        (f"_{args.scout}" if args.scout != "conv" and args.stage1 != "uniform" else "")
    if (OUT / "selections" / f"{tag}.npz").is_file():
        say(f"selection {tag} exists -- skipped")
        return
    dev = _device()
    ctx = _ctx(args, dev)
    teacher = _teacher()
    s1_tag = f"{args.stage1}_k{args.k1}" + (f"_{args.scout}" if args.scout != "conv" and args.stage1 != "uniform" else "")
    work = OUT / "two_stage" / s1_tag
    work.mkdir(parents=True, exist_ok=True)
    s1_path = work / "stage1.pkl"
    if s1_path.is_file():
        stage1 = pickle.loads(s1_path.read_bytes())
    else:
        stage1 = TS.StageOneBags(run_selector(ctx, args.stage1, args.k1, args.scout, args.weights, args.graph, workers=args.workers))
        s1_path.write_bytes(pickle.dumps(stage1))
    p1_path = work / "pass1.pkl"
    if p1_path.is_file():
        p1 = pickle.loads(p1_path.read_bytes())
    else:
        say(f"pass-1 heads on {s1_tag}")
        p1 = TS.pass_one(ctx, stage1, dev)
        p1_path.write_bytes(pickle.dumps(p1))
    q, acq_info = None, {}
    if args.policy == "learned":
        q_path = work / "cell_mass.pkl"
        if q_path.is_file():
            q, acq_info = pickle.loads(q_path.read_bytes())
        else:
            say(f"acquisition network on {s1_tag}")
            net, acq_info = TS.train_acquisition(ctx, teacher, stage1, dev)
            q = {s: TS.predict_cell_mass(net, ctx, s, stage1, dev) for s in SPLITS}
            torch.save(net.state_dict(), work / "acquisition.pt")
            q_path.write_bytes(pickle.dumps((q, acq_info)))
    (delta, m), table = (np.inf, 0), {}
    if args.exit:
        va = ctx.split("val")
        (delta, m), table = TS.choose_gate(p1.probs["val"], p1.thresholds, teacher["val"].probs, va.y, agree=args.agree)
        say(f"early exit: delta {delta}, at most {m} uncertain labels; val exit rate "
            f"{table.get(f'{delta}/{m}', {}).get('exit_rate', 0.0):.3f}")
    indices, exit_rate = {}, {}
    for s in SPLITS:
        d = ctx.split(s)
        ex = TS.exit_mask(p1.probs[s], p1.thresholds, delta, m)
        exit_rate[s] = float(ex.mean())
        indices[s] = TS.stage_two(stage1, s, [b.shape[0] for b in d.bags], args.k2, p1.probs[s],
                                  q[s] if q is not None else None, ex, args.policy, p1.attention[s])
    scout_g = _scout_cost(args.scout) if args.stage1 != "uniform" else 0.0
    _save(ctx, tag, indices, {"selector": "two_stage", "family": args.family or tag.split("_")[0], "stage1": args.stage1,
                              "k1": args.k1, "k2": args.k2, "k": args.k1 + args.k2, "policy": args.policy,
                              "exit": bool(args.exit), "delta": None if not np.isfinite(delta) else delta,
                              "max_uncertain": int(m), "exit_table": table, "exit_rate": exit_rate,
                              "acquisition_val_kl": acq_info.get("val_kl"), "scout": args.scout if args.stage1 != "uniform" else None,
                              "scout_gflops_per_volume": scout_g, "deployable": True})


def cmd_v5(args):
    from ct_model.selection.endtoend import finetune_scout_e2e
    from ct_model.selection.scout_cache import ScoutCache
    dev = _device()
    ctx = _ctx(args, dev)
    finetune_scout_e2e(OUT / "scouts" / args.from_scout / "scout.pt", ctx, ScoutCache(OUT / "scout_cache", "train", args.size),
                       ScoutCache(OUT / "scout_cache", "val", args.size), _teacher(), args.k, OUT / "scouts" / args.name, dev,
                       epochs=args.epochs)


# ------------------------------------------------------------------ experiments + comparison
def cmd_experiment(args):
    from ct_model.selection.context import SelectionContext
    ref_cfg = yaml.safe_load((Path(args.reference) / "seed0" / "config.yaml").read_text())
    cfg = {**ref_cfg, "output_dir": str(OUT / "runs")}
    if args.uniform:
        tag, family, k = f"uniform_k{args.uniform}", "uniform", args.uniform
        cfg["data"]["train_slice_sampler"] = {"mode": "random_k", "k": k}
        cfg["data"]["eval_slice_sampler"] = {"mode": "uniform_k", "k": k}
        selection = None
    elif args.stride:
        tag, family, k = f"stride_s{args.stride}", "stride", args.stride
        cfg["data"]["train_slice_sampler"] = {"mode": "stride", "stride": k}
        cfg["data"]["eval_slice_sampler"] = {"mode": "stride", "stride": k}
        selection = None
    else:
        tag = args.tag
        selection = OUT / "selections" / f"{tag}.npz"
        meta = json.loads(str(np.load(selection)["meta"]))
        family, k = meta.get("family", meta["selector"]), meta["k"]
        cfg["data"]["train_slice_sampler"] = {"mode": "selected", "selection": str(selection), "jitter": args.jitter}
        cfg["data"]["eval_slice_sampler"] = {"mode": "selected", "selection": str(selection)}
    cfg["name"] = f"p3_{tag}"
    folder = OUT / "experiments"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{tag}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (folder / f"{tag}.json").write_text(json.dumps({"tag": tag, "family": family, "k": k,
                                                    "selection": str(selection) if selection else None}, indent=1))
    say(f"experiment {tag}: {folder / f'{tag}.yaml'}")


def cmd_compare(args):
    from ct_model.selection.compare import compare, ensemble_val, experiment_cost, write_tables
    from ct_model.selection.context import SelectionContext
    ctx = SelectionContext.open(args.reference)
    names = ctx.label_names
    va = ctx.split("val")
    ns = va.n_slices
    ref = ensemble_val(args.reference)
    exps = []
    import re
    for j in sorted((OUT / "experiments").glob("*.json")):
        e = json.loads(j.read_text())
        if args.match and not re.search(args.match, e["tag"]):
            continue
        runs = OUT / "runs" / f"p3_{e['tag']}"
        dirs = sorted(runs.glob("*/")) if runs.is_dir() else []
        if not dirs:
            continue
        k_eff = e["k"] if e["family"] != "stride" else e["k"]
        exps.append({**e, "config_dir": max(dirs, key=lambda d: d.stat().st_mtime),
                     **experiment_cost(e.get("selection"), ns, k_eff, e["family"])})
    teacher = _teacher() if (OUT / "teacher" / "teacher.npz").is_file() else None
    summary, per_label = compare(exps, ref, names, teacher, n_boot=args.boot, workers=args.workers)
    write_tables(summary, per_label, Path(args.out) if args.out else OUT / "compare")
    import pandas as pd
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    cols = ["tag", "k", "seeds", "macro_auroc", "macro_auprc", "d_auroc_vs_full", "d_auroc_vs_uniform", "ci95_lo", "ci95_hi",
            "worst_label_d", "worst_label", "mean_slices", "flops_pct_of_full", "exit_rate", "teacher_att_recall"]
    print(summary[[c for c in cols if c in summary.columns]].round(4).to_string(index=False))
    print("reference (all slices):", summary.attrs.get("reference"))


def _test_folder(config_dir: Path) -> Path:
    found = sorted((config_dir / "ensemble" / "clinical").glob("*__test"))
    if not found:
        raise FileNotFoundError(f"no ensemble test clinical report under {config_dir} -- run evaluate_mil.py per seed, "
                                f"then clinical_report.py --experiment-dir {config_dir}")
    return found[-1]


def cmd_test_report(args):
    """The Phase-3 gate on TEST for one frozen selector config against the full-slice reference (run once)."""
    import pandas as pd
    from ct_model.clinical.phase_gate import at_sensitivity, fp_curve
    from ct_model.selection.compare import ENCODER_GFLOPS_PER_SLICE, experiment_cost, paired_bootstrap
    from ct_model.selection.context import SelectionContext
    from ct_model.training import metrics as M
    e = json.loads((OUT / "experiments" / f"{args.tag}.json").read_text())
    runs = OUT / "runs" / f"p3_{args.tag}"
    cfg_dir = max((d for d in runs.glob("*/") if d.is_dir()), key=lambda d: d.stat().st_mtime)
    sel_f, ref_f = _test_folder(cfg_dir), _test_folder(Path(args.reference))
    card = json.loads((sel_f / "scorecard.json").read_text())["headline"]
    ref = json.loads((ref_f / "scorecard.json").read_text())["headline"]
    ps, pr = pd.read_csv(sel_f / "predictions.csv"), pd.read_csv(ref_f / "predictions.csv").set_index("volume_id")
    pr = pr.loc[ps.volume_id].reset_index()
    names = [c[5:] for c in ps.columns if c.startswith("prob_")]
    y = ps[[f"true_{n}" for n in names]].to_numpy(float)
    p_s, p_r = ps[[f"prob_{n}" for n in names]].to_numpy(float), pr[[f"prob_{n}" for n in names]].to_numpy(float)
    lab_s, lab_r = M.auroc_per_label(y, p_s), M.auroc_per_label(y, p_r)
    lo, hi = paired_bootstrap(y, p_s, p_r, ps["patient_id"].to_numpy(), args.boot)
    ctx = SelectionContext.open(args.reference)
    ns = {r.volume_id: r.n_slices for r in ctx.data.records("test", None)}
    cost = experiment_cost(e.get("selection"), ns, e["k"], e["family"])
    flops_pct = 100 * (cost["mean_slices"] * ENCODER_GFLOPS_PER_SLICE + cost["scout_gflops"]) / (cost["mean_n"] * ENCODER_GFLOPS_PER_SLICE)
    c_s, c_r = fp_curve(sel_f), fp_curve(ref_f)
    r_point = c_r[np.isclose(c_r.spec_target, 0.95)].iloc[0]
    fp_matched = at_sensitivity(c_s, r_point.macro_sens, bound_below=True)
    worst = int(np.nanargmin(lab_s - lab_r))
    rows = [
        ("macro AUROC vs all slices", card["macro_auroc"] - ref["macro_auroc"], ">= -0.005", card["macro_auroc"] - ref["macro_auroc"] >= -0.005),
        ("macro AUPRC vs all slices", card["macro_auprc"] - ref["macro_auprc"], ">= -0.005", card["macro_auprc"] - ref["macro_auprc"] >= -0.005),
        (f"worst label AUROC vs all slices ({names[worst]})", float(lab_s[worst] - lab_r[worst]), ">= -0.010", lab_s[worst] - lab_r[worst] >= -0.010),
        ("false labels per scan (report rule) - all slices", card["report_fp_per_scan"] - ref["report_fp_per_scan"], "<= +0.05", card["report_fp_per_scan"] - ref["report_fp_per_scan"] <= 0.05),
        ("missed labels per scan (report rule) - all slices", card["report_fn_per_scan"] - ref["report_fn_per_scan"], "<= +0.05", card["report_fn_per_scan"] - ref["report_fn_per_scan"] <= 0.05),
        ("false labels per scan at the all-slice sensitivity - all slices", fp_matched - r_point.fp_per_scan, "(info)", None),
        ("paired sharp/soft flips per scan - all slices", card["paired_flips_per_scan"] - ref["paired_flips_per_scan"], "<= 0", card["paired_flips_per_scan"] - ref["paired_flips_per_scan"] <= 0),
        ("mean encoder FLOPs per volume, % of full (scout included)", flops_pct, "<= 10 %", flops_pct <= 10),
    ]
    table = pd.DataFrame(rows, columns=["criterion", "value", "threshold", "pass"])
    per_label = pd.DataFrame({"label": names, "auroc_all_slices": lab_r, "auroc_selected": lab_s, "delta": lab_s - lab_r})
    out = OUT / "test" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "phase3_gate_test.csv", index=False)
    per_label.to_csv(out / "per_label_test.csv", index=False)
    summary = {"tag": args.tag, "config_dir": str(cfg_dir), "test_n": len(ps), "macro_auroc": card["macro_auroc"],
               "macro_auprc": card["macro_auprc"], "ref_macro_auroc": ref["macro_auroc"], "ref_macro_auprc": ref["macro_auprc"],
               "d_auroc_ci95_paired_bootstrap": [lo, hi], "flops_pct": flops_pct, "mean_slices": cost["mean_slices"]}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    pd.set_option("display.width", 200)
    print(table.round(4).to_string(index=False))
    print(per_label.sort_values("delta").round(4).to_string(index=False))
    print(json.dumps(summary, indent=1))


def cmd_test_all(args):
    """Every experiment's seed ensemble on TEST, on its own eval slices, scored like the VAL table. Reporting only:
    nothing here feeds a choice (configs were chosen on val; the frozen config is uniform K=16)."""
    import pandas as pd
    from ct_model.data.slices import SliceSampler
    from ct_model.selection.compare import compare, experiment_cost, write_tables
    from ct_model.selection.context import SelectionContext
    from ct_model.selection.heads import forward_bags
    from ct_model.training.trainer import load_trained
    dev = _device()
    ctx = SelectionContext.open(args.reference, device=dev)
    te = ctx.split("test")
    names = ctx.label_names
    base = pd.DataFrame({"volume_id": te.volume_ids, "patient_id": te.patient_ids, "kernel_class": te.kernel})
    for c, n in enumerate(names):
        base[f"true_{n}"] = te.y[:, c]

    def frame(probs):
        f = base.copy()
        for c, n in enumerate(names):
            f[f"prob_{n}"] = probs[:, c]
        return f

    ref = frame(np.mean([forward_bags(t.model, te.bags, dev)[0] for t in ctx.reference], 0))
    out_dir = Path(args.out) if args.out else OUT / "compare_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    ref.to_csv(out_dir / "pred_reference_all_slices.csv", index=False)
    exps, frames = [], {}
    ns = te.n_slices
    for j in sorted((OUT / "experiments").glob("*.json")):
        e = json.loads(j.read_text())
        if args.match:
            import re
            if not re.search(args.match, e["tag"]):
                continue
        runs = OUT / "runs" / f"p3_{e['tag']}"
        dirs = sorted(d for d in runs.glob("*/") if d.is_dir()) if runs.is_dir() else []
        if not dirs:
            continue
        cfg_dir = max(dirs, key=lambda d: d.stat().st_mtime)
        seeds = sorted(d for d in cfg_dir.glob("seed*") if (d / "run_info.json").is_file())
        probs = []
        for sd in seeds:
            tr = load_trained(sd, device=dev)
            sampler = SliceSampler(**tr.cfg.data.eval_slice_sampler)
            bags = [b[sampler(b.shape[0], volume_id=v)] for v, b in zip(te.volume_ids, te.bags)]
            probs.append(forward_bags(tr.model, bags, dev)[0])
        if not probs:
            continue
        f = frame(np.mean(probs, 0))
        f.attrs["seeds"] = len(probs)
        frames[e["tag"]] = f
        exps.append({**e, "config_dir": cfg_dir, **experiment_cost(e.get("selection"), ns, e["k"], e["family"])})
        say(f"  test {e['tag']}: {len(probs)} seeds")
    teacher = _teacher()
    summary, per_label = compare(exps, ref, names, teacher, n_boot=args.boot, frames=frames, split="test", workers=args.workers)
    write_tables(summary, per_label, out_dir, split="test")
    say(f"test tables in {out_dir}; reference (all slices): {summary.attrs.get('reference')}")


def cmd_check_uniform(args):
    from ct_model.selection.context import SelectionContext
    from ct_model.selection.geometry import uniform
    from ct_model.selection.heads import forward_bags
    from ct_model.training import metrics as M
    dev = _device()
    ctx = SelectionContext.open(args.reference, device=dev)
    va = ctx.split("val")
    full = np.mean([forward_bags(t.model, va.bags, dev)[0] for t in ctx.reference], 0)
    sub = np.mean([forward_bags(t.model, [b[uniform(b.shape[0], args.k)] for b in va.bags], dev)[0] for t in ctx.reference], 0)
    a, b = M.summary(va.y, full), M.summary(va.y, sub)
    print(f"frozen 5-seed heads, val: all slices AUROC {a['macro_auroc']:.4f} AUPRC {a['macro_auprc']:.4f}; uniform K={args.k} "
          f"AUROC {b['macro_auroc']:.4f} AUPRC {b['macro_auprc']:.4f}; delta {b['macro_auroc'] - a['macro_auroc']:+.4f} / "
          f"{b['macro_auprc'] - a['macro_auprc']:+.4f}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reference", default=REFERENCE, help="the frozen full-slice reference (5-seed config folder)")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scout-cache"); s.add_argument("--size", type=int, default=64); s.add_argument("--workers", type=int, default=8)
    s.add_argument("--splits", nargs="+", default=list(SPLITS))
    s = sub.add_parser("teacher"); s.add_argument("--folds", type=int, default=5)
    s = sub.add_parser("train-scout"); s.add_argument("--name", required=True); s.add_argument("--context", default="conv", choices=["conv", "transformer"])
    s.add_argument("--epochs", type=int, default=15); s.add_argument("--cos-weight", type=float, default=0.5)
    s.add_argument("--width", type=int, default=16); s.add_argument("--lr", type=float, default=1e-3); s.add_argument("--size", type=int, default=64)
    s.add_argument("--local-weight", type=float, default=0.0, help="Phase 5: weight of the within-stratum KL (0 = Phase-3 scout)")
    s.add_argument("--strata", type=int, nargs="+", default=[16], help="Phase 5: stratum counts K for the local KL")
    s.add_argument("--sharpen", type=float, default=1.0, help="Phase 5: power on the in-stratum teacher (>1 = peak-focused)")
    s = sub.add_parser("export-scout"); s.add_argument("--name", required=True); s.add_argument("--size", type=int, default=64)
    s = sub.add_parser("select"); s.add_argument("--selector", required=True); s.add_argument("--k", type=int, required=True)
    s.add_argument("--scout", default="conv"); s.add_argument("--weights", default="prevalence", choices=["prevalence", "equal"])
    s.add_argument("--graph", default="directed", choices=["directed", "undirected", "attention"]); s.add_argument("--knn", type=int, default=10)
    s.add_argument("--tag"); s.add_argument("--workers", type=int, default=16)
    s.add_argument("--features", choices=["thumb", "hist", "stats", "all"],
                   help="training-free: use fixed image features of the 64 px thumbnails instead of the scout")
    s = sub.add_parser("img-cost", help="measured CPU time of the training-free selectors")
    s.add_argument("--k", type=int, default=16); s.add_argument("--volumes", type=int, default=200)
    s = sub.add_parser("two-stage"); s.add_argument("--stage1", required=True); s.add_argument("--k1", type=int, required=True)
    s.add_argument("--k2", type=int, required=True); s.add_argument("--policy", default="learned", choices=["learned", "attention", "uniform"])
    s.add_argument("--exit", action="store_true"); s.add_argument("--agree", type=float, default=0.97)
    s.add_argument("--scout", default="conv"); s.add_argument("--weights", default="prevalence", choices=["prevalence", "equal"])
    s.add_argument("--graph", default="directed", choices=["directed", "undirected", "attention"])
    s.add_argument("--tag"); s.add_argument("--family"); s.add_argument("--workers", type=int, default=16)
    s = sub.add_parser("v5"); s.add_argument("--k", type=int, required=True); s.add_argument("--from-scout", default="conv")
    s.add_argument("--name", default="v5"); s.add_argument("--epochs", type=int, default=6); s.add_argument("--size", type=int, default=64)
    s = sub.add_parser("experiment"); g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--tag"); g.add_argument("--uniform", type=int); g.add_argument("--stride", type=int)
    s.add_argument("--jitter", type=int, default=1)
    s = sub.add_parser("compare"); s.add_argument("--boot", type=int, default=1000)
    s.add_argument("--match", help="regex: only experiment tags matching it (uniform at the same k is needed for the CI)")
    s.add_argument("--out", help="folder for the tables (default outputs/selection/compare)")
    s.add_argument("--workers", type=int, default=12)
    s = sub.add_parser("test-all", help="score every trained config on TEST (reporting only; choices were made on val)")
    s.add_argument("--boot", type=int, default=1000); s.add_argument("--workers", type=int, default=12)
    s.add_argument("--match", help="regex: only experiment tags matching it (include uniform for the CI)")
    s.add_argument("--out", help="folder for the tables (default outputs/selection/compare_test)")
    s = sub.add_parser("check-uniform"); s.add_argument("--k", type=int, default=48)
    s = sub.add_parser("test-report"); s.add_argument("--tag", required=True); s.add_argument("--boot", type=int, default=1000)
    return p


@friendly_errors
def main() -> int:
    stream_logs()
    args = build_parser().parse_args()
    torch.set_num_threads(8)
    {"scout-cache": cmd_scout_cache, "teacher": cmd_teacher, "train-scout": cmd_train_scout, "export-scout": cmd_export_scout,
     "select": cmd_select, "two-stage": cmd_two_stage, "v5": cmd_v5, "experiment": cmd_experiment, "compare": cmd_compare,
     "check-uniform": cmd_check_uniform, "test-report": cmd_test_report, "test-all": cmd_test_all,
     "img-cost": cmd_img_cost}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
