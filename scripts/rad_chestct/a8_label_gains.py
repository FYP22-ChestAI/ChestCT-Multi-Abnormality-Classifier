"""Phase A8, after the holdout read: the gain per finding on three sets, and how much larger the val300 gain is than the others.

    python scripts/rad_chestct/a8_label_gains.py

Reads stored predictions only (a8_test.py, A5, A6); nothing is scored or chosen. Added after the holdout results were seen, so it is
descriptive. Writes outputs/rad_chestct/a8/holdout/{label_gains,optimism}.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a5_metrics import N_BOOT, arrays, tiers  # noqa: E402
from a8_test import A8, TRIO, stored  # noqa: E402

from ct_model.training import metrics as M  # noqa: E402

OUT = A8 / "holdout"


def boot_gains(y: np.ndarray, new: np.ndarray, old: np.ndarray, patients: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Gain in AUROC per label: the value, and N_BOOT patient resamples (one row each)."""
    rng = np.random.default_rng(seed)
    groups = list(pd.Series(range(len(patients))).groupby(patients).indices.values())
    b = []
    for _ in range(N_BOOT):
        i = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        b.append(M.auroc_per_label(y[i], new[i]) - M.auroc_per_label(y[i], old[i]))
    return M.auroc_per_label(y, new) - M.auroc_per_label(y, old), np.array(b)


def main() -> None:
    T = tiers()
    names, n_prim = T["primary"] + T["secondary"], len(T["primary"])
    hold = {k: pd.read_csv(OUT / f"predictions/{k}.csv") for k in TRIO}
    test = stored("test")
    keep = ["volume_id", "patient_id"] + [f"{k}_{n}" for n in names for k in ("true", "prob")]
    sets = {"val300": stored("val"), "holdout": hold, "test": test,
            "holdout + test": {k: pd.concat([hold[k][keep], test[k][keep]], ignore_index=True) for k in TRIO}}
    rows, macro = [], {}
    for j, (s, fr) in enumerate(sets.items()):
        for m in ("full", "lass"):
            z = fr[f"{m}_zero-shot"]
            y, pz = arrays(z, names)
            for st in "ABC":
                f = fr[f"{m}_{st}"].set_index("volume_id").loc[z.volume_id].reset_index()
                v, b = boot_gains(y, arrays(f, names)[1], pz, z.patient_id.astype(str).to_numpy(), seed=j)
                macro[s, m, st] = v[:n_prim].mean(), b[:, :n_prim].mean(1)
                if st == "B":
                    lo, hi = np.nanpercentile(b, [2.5, 97.5], axis=0)
                    rows += [{"set": s, "model": m, "label": n, "tier": "primary" if c < n_prim else "secondary", "n_pos": int(np.nansum(y[:, c])),
                              "gain": v[c], "lo": lo[c], "hi": hi[c]} for c, n in enumerate(names)]
    pd.DataFrame(rows).to_csv(OUT / "label_gains.csv", index=False)
    opt = []
    for s in ("holdout", "test", "holdout + test"):
        for m in ("full", "lass"):
            for st in "ABC":
                (a, ba), (c, bc) = macro["val300", m, st], macro[s, m, st]
                lo, hi = np.nanpercentile(ba - bc, [2.5, 97.5])   # no patient is in both sets, so the resamples are independent
                opt.append({"set": s, "model": m, "strategy": st, "val300_gain": a, "gain": c, "difference": a - c, "lo": lo, "hi": hi})
    pd.DataFrame(opt).to_csv(OUT / "optimism.csv", index=False)
    t = pd.DataFrame(rows)
    t["ci"] = [f"{g:+.3f} [{a:+.3f}, {b:+.3f}]" for g, a, b in zip(t.gain, t.lo, t.hi)]
    for m in ("lass", "full"):
        print(m, "\n", t[t.model == m].pivot(index="label", columns="set", values="ci").loc[names, list(sets)].to_string(), "\n")
    print(pd.DataFrame(opt).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
