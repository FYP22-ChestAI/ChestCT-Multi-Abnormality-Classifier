"""Per-finding change after adaptation on RAD test, with paired patient-bootstrap CIs (descriptive; no correction for 14 findings).

    python scripts/rad_chestct/a6_label_gains.py

Reads the stored predictions of a6_test.py (nothing is re-scored or chosen). Writes outputs/rad_chestct/a6/test/label_gains.csv
(adapted at 100% of train - zero-shot) and training_time.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a5_metrics import N_BOOT, arrays, tiers  # noqa: E402
from a6_test import OUT, PRED, seed_dirs  # noqa: E402
from a6_val_summary import ZERO_SHOT  # noqa: E402

from ct_model.training import metrics as M  # noqa: E402


def main() -> None:
    T = tiers()
    names = T["primary"] + T["secondary"]
    rows = []
    for m in ("full", "lass"):
        z = pd.read_csv(ZERO_SHOT / f"{m}_test.csv")
        y, pz = arrays(z, names)
        groups = list(z.groupby("patient_id").indices.values())
        for s in "ABC":
            f = pd.read_csv(PRED / f"a6_{m}_{s}_f100d0.csv")
            assert (f.volume_id == z.volume_id).all()
            p = arrays(f, names)[1]
            rng = np.random.default_rng(0)
            boot = []
            for _ in range(N_BOOT):
                i = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
                boot.append(M.auroc_per_label(y[i], p[i]) - M.auroc_per_label(y[i], pz[i]))
            lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
            d = M.auroc_per_label(y, p) - M.auroc_per_label(y, pz)
            rows += [{"model": m, "strategy": s, "label": n, "tier": "primary" if n in T["primary"] else "secondary",
                      "gain": d[c], "lo": lo[c], "hi": hi[c]} for c, n in enumerate(names)]
    pd.DataFrame(rows).to_csv(OUT / "label_gains.csv", index=False)
    times = [{"model": m, "strategy": s, "minutes_per_seed": np.mean([pd.read_csv(d / "metrics.csv").seconds.sum() / 60 for d in seed_dirs(f"a6_{m}_{s}_f100d0")])}
             for m in ("full", "lass") for s in "ABC"]
    pd.DataFrame(times).to_csv(OUT / "training_time.csv", index=False)
    t = pd.DataFrame(rows).query("strategy != 'A'")
    print(t.assign(ci=[f"{g:+.3f} [{a:+.3f}, {b:+.3f}]" for g, a, b in zip(t.gain, t.lo, t.hi)]).pivot(index="label", columns=["model", "strategy"], values="ci").to_string())
    print(pd.DataFrame(times).to_string(index=False))


if __name__ == "__main__":
    main()
