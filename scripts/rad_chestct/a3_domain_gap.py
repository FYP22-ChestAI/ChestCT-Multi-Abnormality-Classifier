"""Phase A3: CT-RATE vs RAD-ChestCT domain gap, measured in the same space.

Every measure is computed on preprocessed cache volumes (1.5 x 0.75 x 0.75 mm resample,
foreground crop, 224 x 224 stretch), i.e. exactly what the encoder receives, and converted
to physical units with each volume's crop shape. CT-RATE is split by reconstruction kernel
(sharp / soft) and by pool (train / test) so a kernel effect can be told apart from a
dataset effect: if RAD (95% soft kernels) matches CT-RATE *soft*, the gap is the kernel.

Groups: CT-RATE {train,test} x {sharp,soft} from data/cache (QC-passed, not excluded);
RAD-ChestCT = every QC-passed volume in data/rad_chestct/cache (train/valid only).

    python scripts/rad_chestct/a3_domain_gap.py --per-group 100

Outputs (git-ignored): outputs/rad_chestct/a3_domain_gap/{measures.csv,summary.csv,
effect_sizes.csv,figures/*.png}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from ct_preprocessing.kernels import sharpness_score

OUT = Path("outputs/rad_chestct/a3_domain_gap")
RAD_CACHE = Path("data/rad_chestct/cache")
RUNS = Path("data/runs/ctrate")
ENC_CLIP = (-997.0, 888.0)
BINS = np.arange(-1000, 901, 10)
NOISE_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


def measures(arr: np.ndarray, crop_shape: str, spacing_z: float = 1.5) -> tuple[dict, np.ndarray, np.ndarray]:
    a = arr.astype(np.float32)
    k, h, w = a.shape
    ch, cw = (int(x) for x in crop_shape.split("x")[1:])
    py, px = ch * 0.75 / h, cw * 0.75 / w                    # mm per cache pixel (stretch resize)
    vox_ml = spacing_z * py * px / 1000.0

    body = a > -500
    filled = np.stack([ndimage.binary_fill_holes(s) for s in body])   # body including the lungs
    lung = filled & (a < -400)
    lung = np.stack([ndimage.binary_opening(s, iterations=1) for s in lung])
    inside = filled.sum()

    body_vals = np.clip(a[body], *ENC_CLIP)
    lung_vals = a[lung]
    lap = np.abs(4 * a[:, 1:-1, 1:-1] - a[:, :-2, 1:-1] - a[:, 2:, 1:-1] - a[:, 1:-1, :-2] - a[:, 1:-1, 2:])

    # noise (Immerkaer 1996) on homogeneous soft tissue: 3x3 neighbourhoods all within 0..100 HU
    soft = (a > 0) & (a < 100)
    homog = ndimage.binary_erosion(soft, structure=np.ones((1, 3, 3)))
    conv = np.abs(np.stack([ndimage.convolve(s, NOISE_KERNEL, mode="nearest") for s in a]))
    noise = float(np.sqrt(np.pi / 2) / 6 * conv[homog].mean()) if homog.sum() > 500 else np.nan

    m = {
        "n_slices": k,
        "z_extent_mm": k * spacing_z,
        "fov_h_mm": ch * 0.75, "fov_w_mm": cw * 0.75,
        "pixel_mm": (py + px) / 2,
        "body_volume_l": inside * vox_ml / 1000,
        "lung_volume_l": lung.sum() * vox_ml / 1000,
        "lung_share_of_body": lung.sum() / max(inside, 1),
        "frame_outside_body": 1 - filled.mean(),
        "frame_at_floor": float((a <= -1000).mean()),
        "body_hu_p5": np.percentile(body_vals, 5), "body_hu_p50": np.percentile(body_vals, 50),
        "body_hu_p95": np.percentile(body_vals, 95), "body_hu_p99": np.percentile(body_vals, 99),
        "share_at_enc_high": float((a >= ENC_CLIP[1]).mean()),
        "lung_hu_p10": np.percentile(lung_vals, 10) if lung_vals.size else np.nan,
        "lung_hu_p50": np.percentile(lung_vals, 50) if lung_vals.size else np.nan,
        "lung_hu_p90": np.percentile(lung_vals, 90) if lung_vals.size else np.nan,
        "lung_laa950": float((lung_vals < -950).mean()) if lung_vals.size else np.nan,
        "lung_laplacian": float(lap[lung[:, 1:-1, 1:-1]].mean()) if lung.any() else np.nan,
        "sharpness_score": sharpness_score(arr),      # the kernel-survey measure
        "noise_soft_tissue": noise,
    }
    hb = np.histogram(np.clip(a[filled], -1000, 900), BINS)[0].astype(np.float64)
    hl = np.histogram(np.clip(lung_vals, -1000, 900), BINS)[0].astype(np.float64)
    return m, hb / max(hb.sum(), 1), hl / max(hl.sum(), 1)


def ctrate_pool(per_group: int, seed: int) -> pd.DataFrame:
    cols = ["volume_id", "split", "kernel_class", "kernel", "manufacturer", "npy_path", "qc_passed"]
    man = pd.concat([pd.read_csv(RUNS / r / "manifest.csv", usecols=cols, low_memory=False)
                     for r in ("train-sharp-10800", "train-soft-1000")]).drop_duplicates("volume_id")
    man = man[(man.qc_passed == True) & man.split.isin(["train", "test"]) & man.kernel_class.isin(["sharp", "soft"])]  # noqa: E712
    man = man.rename(columns={"npy_path": "cache_path"})
    man["group"] = "CT-RATE " + man.split + " " + man.kernel_class
    on_disk = man.cache_path.map(lambda c: Path(c).exists() and Path(c).with_suffix(".meta.json").exists())
    man = man[on_disk]
    return pd.concat([g.sample(min(per_group, len(g)), random_state=seed) for _, g in man.groupby("group")])


def rad_pool() -> pd.DataFrame:
    meta = pd.read_csv("data/rad_chestct/metadata/CT_Scan_Metadata_Complete_35747.csv", low_memory=False,
                       usecols=["NoteAcc_DEID", "Manufacturer", "ConvolutionKernel", "SliceThickness"])
    rows = []
    for f in sorted(RAD_CACHE.glob("*.meta.json")):
        vid = f.name.removesuffix(".meta.json")
        if vid.startswith("tst"):
            continue            # test is never used for anything but the final A5 evaluation
        st = json.loads(f.read_text())["stats"]
        if st["qc_passed"]:
            rows.append({"volume_id": vid, "cache_path": str(RAD_CACHE / f"{vid}.npy"), "group": "RAD-ChestCT"})
    df = pd.DataFrame(rows).merge(meta, left_on="volume_id", right_on="NoteAcc_DEID", how="left")
    return df.rename(columns={"Manufacturer": "manufacturer", "ConvolutionKernel": "kernel"}).drop(columns="NoteAcc_DEID")


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    x, y = np.asarray(x)[:, None], np.asarray(y)[None, :]
    return float(((x > y).mean() - (x < y).mean()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-group", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)

    pool = pd.concat([ctrate_pool(args.per_group, args.seed), rad_pool()], ignore_index=True)
    recs, hbody, hlung = [], {}, {}
    for i, r in enumerate(pool.itertuples()):
        meta = json.loads(Path(r.cache_path).with_suffix(".meta.json").read_text())["stats"]
        m, hb, hl = measures(np.load(r.cache_path), meta["crop_shape"], meta.get("spacing_z_mm", 1.5))
        recs.append({"group": r.group, "volume_id": r.volume_id, "manufacturer": r.manufacturer,
                     "kernel": r.kernel, **m})
        hbody.setdefault(r.group, []).append(hb)
        hlung.setdefault(r.group, []).append(hl)
        if i % 50 == 0:
            print(f"{i}/{len(pool)}", flush=True)
    df = pd.DataFrame(recs)
    df.to_csv(OUT / "measures.csv", index=False)

    num = [c for c in df.columns if c not in ("group", "volume_id", "manufacturer", "kernel")]
    q = df.groupby("group")[num].quantile([0.25, 0.5, 0.75]).unstack()
    summary = pd.DataFrame({g: {c: f"{q.loc[g, (c, 0.5)]:.3g} [{q.loc[g, (c, 0.25)]:.3g}, {q.loc[g, (c, 0.75)]:.3g}]"
                                for c in num} for g in q.index})
    summary.insert(0, "n", "")
    summary.loc["n_volumes"] = {g: str((df.group == g).sum()) for g in q.index} | {"n": ""}
    summary.drop(columns="n").to_csv(OUT / "summary.csv")
    print(summary.drop(columns="n").to_string())

    rad = df[df.group == "RAD-ChestCT"]
    eff = pd.DataFrame({g: {c: cliffs_delta(rad[c].dropna(), df[df.group == g][c].dropna()) for c in num}
                        for g in df.group.unique() if g != "RAD-ChestCT"})
    eff.to_csv(OUT / "effect_sizes.csv")
    print("\nCliff's delta, RAD vs each CT-RATE group (+ = RAD higher; |d|>0.47 large, 0.33 medium, 0.15 small)")
    print(eff.round(2).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = sorted(hbody, key=lambda g: (g.startswith("RAD"), g))
    centers = (BINS[:-1] + BINS[1:]) / 2
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for g in order:
        ax[0].plot(centers, np.mean(hbody[g], 0), label=g, lw=2.2 if g.startswith("RAD") else 1.2)
        ax[1].plot(centers, np.mean(hlung[g], 0), label=g, lw=2.2 if g.startswith("RAD") else 1.2)
    ax[0].set(title="HU inside the body (incl. lungs)", xlabel="HU", yscale="log", ylim=(1e-5, None))
    ax[1].set(title="HU inside the lungs", xlabel="HU", xlim=(-1000, -300))
    ax[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "figures" / "hu_histograms.png", dpi=110)

    show = ["lung_laplacian", "noise_soft_tissue", "sharpness_score", "lung_hu_p50", "lung_volume_l",
            "z_extent_mm", "fov_w_mm", "body_hu_p99"]
    fig, axs = plt.subplots(2, 4, figsize=(16, 7))
    for ax, c in zip(axs.flat, show):
        ax.boxplot([df[df.group == g][c].dropna() for g in order], showfliers=False)
        ax.set_xticks(range(1, len(order) + 1), [g.replace("CT-RATE ", "").replace("RAD-ChestCT", "RAD") for g in order],
                      rotation=30, fontsize=8)
        ax.set_title(c)
    plt.tight_layout()
    plt.savefig(OUT / "figures" / "measures_boxplots.png", dpi=110)


if __name__ == "__main__":
    main()
