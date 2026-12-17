"""Phase A8, parts 1 and 2: how far apart CT-RATE and RAD are in embedding space, and what causes the drop.

    python scripts/rad_chestct/a8_domain_gap.py distance | align | cross | labels | all

Protocol: docs/rad_chestct/a8_remaining_questions.md. Uses RAD train + val300 and CT-RATE train / val only; never the
RAD holdout or a test set. Nothing here selects a model. Writes aggregates to outputs/rad_chestct/a8/domain/ (git-ignored).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a5_metrics import tiers  # noqa: E402
from label_map import MD, resolve  # noqa: E402

from ct_model.selection.compare import paired_bootstrap_both  # noqa: E402
from ct_model.selection.heads import forward_bags, train_heads  # noqa: E402
from ct_model.training import metrics as M  # noqa: E402
from ct_model.training.data import open_data  # noqa: E402
from ct_model.training.trainer import load_trained  # noqa: E402
from ct_model.utils.log import say  # noqa: E402

OUT = Path("outputs/rad_chestct/a8/domain")
FULL = Path("outputs/experiments/p5x_full_qmil_tf_q4/8bf0e87e")
DEV = torch.device("cuda")
MOSAIC = "mosaic_attenuation_pattern"
N_CROSS, SEEDS, N_BOOT = 2286, 5, 2000
PRIM = tiers()["primary"]
SHARED = PRIM + tiers()["secondary"]


def load(which: str, split: str, pick: np.ndarray | None = None) -> dict:
    """Bags (float16), labels (18, model order), patients and kernel / manufacturer of a split. which = ctrate | rad."""
    cfg = load_trained(FULL / "seed0", device="cpu").cfg
    if which == "rad":
        cfg = dataclasses.replace(cfg, data_config="configs/rad_chestct/data.yaml", encode_config="configs/rad_chestct/encode.yaml",
                                  data=dataclasses.replace(cfg.data, source="radchestct", run="a6_f100_d0"))
    data = open_data(cfg)
    ds = data.dataset(split, None, preload=False)
    idx = np.arange(len(ds)) if pick is None else pick
    rec = [ds.records[i] for i in idx]
    man = data.manifest.drop_duplicates("volume_id").set_index("volume_id")
    say(f"  loading {which} {split}: {len(idx)} scans")
    return {"ids": [r.volume_id for r in rec], "patient": np.array([str(r.patient_id) for r in rec]),
            "kernel": np.array([r.kernel_class for r in rec]), "y": ds.labels()[idx], "names": data.label_names,
            "maker": man.loc[[r.volume_id for r in rec], "manufacturer"].to_numpy() if which == "rad" else None,
            "bags": [np.array(ds.bag(int(i))) for i in idx]}


def n_split(which: str, split: str) -> int:
    cfg = load_trained(FULL / "seed0", device="cpu").cfg
    return len(open_data(cfg).records(split, None))


def cols(d: dict, labels: list[str]) -> list[int]:
    return [d["names"].index(n) for n in labels]


# ---------------------------------------------------------------- part 1
def frechet(a: np.ndarray, b: np.ndarray) -> float:
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    w, v = np.linalg.eigh(ca)
    ra = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    tr = np.sqrt(np.clip(np.linalg.eigvalsh(ra @ cb @ ra), 0, None)).sum()
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(ca) + np.trace(cb) - 2 * tr)


def domain_auroc(a, b, pa, pb) -> float:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    x, y, g = np.r_[a, b], np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[pa, pb]
    p = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(x, y, g):
        p[te] = LogisticRegression(C=0.1, max_iter=2000).fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
    return float(roc_auc_score(y, p))


def distance() -> None:
    from sklearn.decomposition import PCA
    ct, rad = load("ctrate", "val"), load("rad", "train")
    mean = lambda d: np.stack([b.astype(np.float32).mean(0) for b in d["bags"]])  # noqa: E731
    xc, xr = mean(ct), mean(rad)
    mu, sd = xc.mean(0), xc.std(0) + 1e-6
    xc, xr = (xc - mu) / sd, (xr - mu) / sd
    ge = np.array(["GE" in str(m) for m in rad["maker"]])
    sharp, soft = ct["kernel"] == "sharp", ct["kernel"] == "soft"
    G = {"CT-RATE sharp": (xc[sharp], ct["patient"][sharp]), "CT-RATE soft": (xc[soft], ct["patient"][soft]),
         "RAD": (xr, rad["patient"]), "RAD GE": (xr[ge], rad["patient"][ge]), "RAD Siemens": (xr[~ge], rad["patient"][~ge])}
    n = min(len(v[0]) for v in G.values())
    pca = PCA(64, random_state=0).fit(np.r_[xc, xr])
    say(f"groups {({k: len(v[0]) for k, v in G.items()})}; {n} scans per group; 64 PCs keep {pca.explained_variance_ratio_.sum():.2f} of the variance")
    pairs = [("CT-RATE soft", "RAD"), ("CT-RATE sharp", "RAD"), ("CT-RATE sharp", "CT-RATE soft"), ("RAD GE", "RAD Siemens")]
    rows = []
    for rep in range(20):
        rng = np.random.default_rng(rep)
        take = lambda k: rng.permutation(len(G[k][0]))[:n]  # noqa: E731
        for a, b in pairs + [("RAD", "RAD"), ("CT-RATE sharp", "CT-RATE sharp")]:
            if a == b:      # two disjoint sets of patients from the same group: the zero point
                pat = rng.permutation(np.unique(G[a][1]))
                h = np.isin(G[a][1], pat[:len(pat) // 2])
                ia, ib = rng.permutation(np.nonzero(h)[0])[:n], rng.permutation(np.nonzero(~h)[0])[:n]
            else:
                ia, ib = take(a), take(b)
            za, zb = G[a][0][ia], G[b][0][ib]
            r = {"a": a, "b": b, "rep": rep, "n": min(len(ia), len(ib)), "frechet": frechet(pca.transform(za), pca.transform(zb))}
            if rep < 5:
                r["domain_auroc"] = domain_auroc(za, zb, np.char.add("a", G[a][1][ia]) if a != b else G[a][1][ia],
                                                 np.char.add("b", G[b][1][ib]) if a != b and not (a.startswith("CT") and b.startswith("CT")) else G[b][1][ib])
            rows.append(r)
    t = pd.DataFrame(rows).groupby(["a", "b"], sort=False).agg(n=("n", "min"), frechet=("frechet", "mean"), frechet_sd=("frechet", "std"),
                                                               domain_auroc=("domain_auroc", "mean")).reset_index()
    t.to_csv(OUT / "distance.csv", index=False)
    print(t.to_string(index=False))
    p2 = PCA(2, random_state=0).fit(np.r_[xc, xr])
    np.savez(OUT / "pca2.npz", ctrate=p2.transform(xc), ctrate_kernel=ct["kernel"], rad=p2.transform(xr), rad_ge=ge)


# ---------------------------------------------------------------- part 2a
def moments(bags, rng, per_scan=32):
    x = np.concatenate([b[rng.permutation(len(b))[:per_scan]] for b in bags]).astype(np.float64)
    return x.mean(0), np.cov(x, rowvar=False), x.std(0)


def root(c, inv=False):
    c = c + 1e-3 * np.trace(c) / len(c) * np.eye(len(c))
    w, v = np.linalg.eigh(c)
    return (v * (w ** (-0.5 if inv else 0.5))) @ v.T


def align() -> None:
    rng = np.random.default_rng(0)
    rad = load("rad", "train")
    ct = load("ctrate", "train", np.sort(rng.permutation(n_split("ctrate", "train"))[:N_CROSS]))
    mr, cr, sr = moments(rad["bags"], rng)
    mc, cc, sc = moments(ct["bags"], rng)
    del ct
    W = root(cr, inv=True) @ root(cc)
    T = {"unchanged": lambda b: b,
         "mean and spread aligned": lambda b: ((b - mr) / sr * sc + mc),
         "covariance aligned (CORAL)": lambda b: ((b - mr) @ W + mc)}
    c = cols(rad, SHARED)
    models = [load_trained(FULL / f"seed{s}", device=DEV).model for s in range(SEEDS)]
    P = {}
    for k, f in T.items():
        bags = [f(b.astype(np.float32)).astype(np.float32) for b in rad["bags"]]
        P[k] = np.mean([forward_bags(m, bags, DEV, batch_size=32)[0] for m in models], 0)[:, c]
        say(f"  {k}: macro AUROC (14) {M.macro_auroc(rad['y'][:, c][:, :14], P[k][:, :14]):.4f}")
    y = rad["y"][:, c]
    base, rows = P["unchanged"], []
    for k, p in P.items():
        lo, hi, *_ = paired_bootstrap_both(y[:, :14], p[:, :14], base[:, :14], rad["patient"], n_boot=N_BOOT) if k != "unchanged" else (0, 0)
        rows.append({"input": k, "macro_auroc": M.macro_auroc(y[:, :14], p[:, :14]),
                     "change": M.macro_auroc(y[:, :14], p[:, :14]) - M.macro_auroc(y[:, :14], base[:, :14]), "lo": lo, "hi": hi,
                     **dict(zip(SHARED, M.auroc_per_label(y, p)))})
    pd.DataFrame(rows).to_csv(OUT / "align.csv", index=False)
    print(pd.DataFrame(rows).iloc[:, :5].to_string(index=False))
    np.savez(OUT / "zero_shot_rad_train.npz", ids=np.array(rad["ids"]), prob=base, labels=np.array(SHARED), patient=rad["patient"])


# ---------------------------------------------------------------- part 2b
def cross() -> None:
    rng = np.random.default_rng(1)
    ct = load("ctrate", "train", np.sort(rng.permutation(n_split("ctrate", "train"))[:N_CROSS]))
    sets = {"CT-RATE": (ct, load("ctrate", "val")), "RAD": (load("rad", "train"), load("rad", "val"))}
    cfg = load_trained(FULL / "seed0", device="cpu").cfg
    c = cols(ct, SHARED)
    P = {}
    for src, (tr, va) in sets.items():
        for s in range(SEEDS):
            m = train_heads(cfg, len(SHARED), SHARED, lambda i, ep, r: tr["bags"][i], tr["y"][:, c], va["bags"], va["y"][:, c],
                            tr["bags"], seed=s, device=DEV)
            for tgt, (_, v) in sets.items():
                P.setdefault((src, tgt), []).append(forward_bags(m, v["bags"], DEV, batch_size=32)[0])
            say(f"  trained on {src} seed {s}: " + ", ".join(
                f"{t} {M.macro_auroc(sets[t][1]['y'][:, c][:, :14], P[(src, t)][-1][:, :14]):.4f}" for t in sets))
    rows = []
    for (src, tgt), ps in P.items():
        v = sets[tgt][1]
        y, p = v["y"][:, c], np.mean(ps, 0)
        lo, hi = M.bootstrap_ci(y[:, :14], p[:, :14], v["patient"], metric=M.macro_auroc, n_boot=N_BOOT, seed=0)
        rows.append({"trained_on": src, "scored_on": tgt, "macro_auroc": M.macro_auroc(y[:, :14], p[:, :14]), "lo": lo, "hi": hi,
                     **dict(zip(SHARED, M.auroc_per_label(y, p)))})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "cross.csv", index=False)
    print(t.iloc[:, :5].to_string(index=False))
    print(t.assign(k=t.trained_on + " -> " + t.scored_on).set_index("k")[SHARED].T.round(3).to_string())


# ---------------------------------------------------------------- part 2c
DEFS = {
    "arterial_wall_calcification": [
        ("v1: aorta only", ["calcification", "atherosclerosis", "plaque"], ["aorta"]),
        ("aorta or heart, with coronary disease", ["calcification", "atherosclerosis", "plaque", "coronary_artery_disease"], ["aorta", "heart"]),
        ("any location, with coronary disease", ["calcification", "atherosclerosis", "plaque", "coronary_artery_disease"], "any")],
    "pericardial_effusion": [
        ("v1: pericardial effusion", ["pericardial_effusion"], "any"),
        ("effusion or pericardial thickening", ["pericardial_effusion", "pericardial_thickening"], "any")],
}


def labels() -> None:
    z = np.load(OUT / "zero_shot_rad_train.npz")
    raw = pd.read_csv(MD / "imgtrain_Abnormality_and_Location_Labels.csv").set_index("NoteAcc_DEID").loc[z["ids"]]
    names = list(z["labels"])
    rows = []
    for lab, defs in DEFS.items():
        p = z["prob"][:, names.index(lab)]
        for name, abn, loc in defs:
            cc = resolve({"rad": abn, "locations": loc}, {}, raw.columns)
            y = (raw[cc].max(axis=1) > 0).to_numpy(float)
            lo, hi = M.bootstrap_ci(y[:, None], p[:, None], z["patient"], metric=M.macro_auroc, n_boot=N_BOOT, seed=0)
            rows.append({"finding": lab, "definition": name, "positives": int(y.sum()), "prevalence": y.mean(),
                         "auroc": M.macro_auroc(y[:, None], p[:, None]), "lo": lo, "hi": hi})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "label_definitions.csv", index=False)
    print(t.round(3).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["distance", "align", "cross", "labels", "all"])
    step = ap.parse_args().step
    OUT.mkdir(parents=True, exist_ok=True)
    todo = {"distance": distance, "align": align, "cross": cross, "labels": labels}
    for k, f in todo.items():
        if step in (k, "all"):
            say(f"== {k}")
            f()
            say(f"A8_PART {k} done")


if __name__ == "__main__":
    main()
