"""Phase A5: apply the FROZEN Phase-3/5 LASS selector to RAD-ChestCT volumes (zero-shot, nothing re-fitted).

LASS = ts_lass_fl_16+16_learned_exit, exactly as used by the Phase-5 primary model
(scripts/phase5/step3_extend_lass.py applies the same components to new CT-RATE scans):
  scout        outputs/selection/scouts/conv/scout.pt on 64 px thumbnails of the RAD cache
  stage 1      lass_fl, K = 16, with the Phase-3 CT-RATE train prevalence
  pass 1       the Phase-3 "all train" pass-1 head (outputs/phase5/step3/lass_x/pass1_full.pt)
  acquisition  outputs/selection/two_stage/lass_fl_k16/acquisition.pt (+16 slices)
  exit gate    delta / max_uncertain and thresholds of the saved Phase-3 selection
Feature normalisation is the CT-RATE reference model's; prevalence is CT-RATE's. RAD labels are never read.

    python scripts/rad_chestct/a5_lass_select.py --splits train val test

Writes (git-ignored): the scout outputs (A5: outputs/rad_chestct/a5_zero_shot/scouts/conv/, other runs:
outputs/rad_chestct/scouts/<run>/conv/), the RAD scout cache (data/rad_chestct/scout_cache/[<run>/]), and
data/rad_chestct/selections/ts_lass_fl_16+16_learned_exit_rad_<run>.npz (every split in one file, the format
the model's `selected` slice sampler reads). The selection of a volume depends only on that volume.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/model"))
sys.path.insert(0, str(ROOT / "scripts/phase5"))
import phase3 as P3  # noqa: E402
import step3_extend_lass as X3  # noqa: E402

from ct_model.selection.context import SelectionContext  # noqa: E402
from ct_model.selection.scout import export_scout, load_scout  # noqa: E402
from ct_model.selection.scout_cache import ScoutCache, build_scout_cache  # noqa: E402
from ct_model.selection.selection_file import build_selection, load_selection, save_selection  # noqa: E402
from ct_model.training.data import open_data  # noqa: E402
from ct_model.utils.log import say  # noqa: E402

DATA_CONFIG = "configs/rad_chestct/data.yaml"
ENCODE_CONFIG = "configs/rad_chestct/encode.yaml"
SCOUT_CACHE = ROOT / "data/rad_chestct/scout_cache"
SCOUTS = ROOT / "outputs/rad_chestct/a5_zero_shot/scouts/conv"
SEL_OUT = ROOT / "data/rad_chestct/selections"


def rad_cfg(cfg, run: str):
    """The reference experiment's config, pointed at the RAD data, encode config and run."""
    data = dataclasses.replace(cfg.data, source="radchestct", run=run)
    return dataclasses.replace(cfg, data_config=DATA_CONFIG, encode_config=ENCODE_CONFIG, data=data)


class RadContext(SelectionContext):
    """The CT-RATE reference context (models, feature norm), but splits read RAD-ChestCT and the prevalence
    stays the Phase-3 CT-RATE train prevalence."""

    @classmethod
    def from_base(cls, base: SelectionContext, run: str, prevalence: np.ndarray) -> "RadContext":
        ctx = cls(base.reference_dir, base.reference, base.label_names,
                  open_data(rad_cfg(base.cfg, run), labels=base.label_names))
        ctx._prev = prevalence
        return ctx

    def train_prevalence(self) -> np.ndarray:
        return self._prev


def ctrate_train_prevalence(base: SelectionContext) -> np.ndarray:
    """Phase-3 train prevalence from labels only (no bags loaded); what base.train_prevalence() returns."""
    ds = base.data.dataset("train", None, preload=False)
    return np.nanmean(ds.labels(), axis=0)


def scout_dirs(run: str) -> tuple[Path, Path]:
    """Thumbnail cache and scout outputs of a run (A5 keeps its original folders)."""
    if run == "a5":
        return SCOUT_CACHE, SCOUTS
    return SCOUT_CACHE / run, ROOT / "outputs/rad_chestct/scouts" / run / "conv"


def scouts_for(ctx: RadContext, split: str, dev, run: str) -> Path:
    SCOUT_CACHE, SCOUTS = scout_dirs(run)
    ds = ctx.data.dataset(split, None, preload=False)
    ids = [r.volume_id for r in ds.records]
    meta = SCOUT_CACHE / f"scout64_{split}.json"
    if meta.is_file() and json.loads(meta.read_text())["volume_ids"] != ids:
        say(f"scout cache {split} is stale (volumes changed) -- rebuilding")
        meta.unlink()
        (SCOUT_CACHE / f"scout64_{split}.u8").unlink(missing_ok=True)
    build_scout_cache(ds.records, SCOUT_CACHE, split)
    out = SCOUTS / f"outputs_{split}.npz"
    if out.is_file() and list(np.load(out)["volume_ids"].astype(str)) == ids:
        return SCOUTS
    SCOUTS.mkdir(parents=True, exist_ok=True)
    export_scout(load_scout(ROOT / P3.OUT / "scouts/conv/scout.pt", dev), ScoutCache(SCOUT_CACHE, split), ids, out, dev)
    say(f"scout outputs {split}: {len(ids)} volumes -> {out}")
    return SCOUTS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="a5")
    ap.add_argument("--splits", nargs="+", default=["val", "test"], choices=["train", "val", "test"])
    args = ap.parse_args()
    dev = P3._device()

    base = SelectionContext.open(ROOT / P3.REFERENCE)
    ctx = RadContext.from_base(base, args.run, ctrate_train_prevalence(base))
    stage1 = pickle.loads((X3.WORK / "stage1.pkl").read_bytes())
    p1 = pickle.loads((X3.WORK / "pass1.pkl").read_bytes())
    head = X3.build_head(base, stage1, dev)   # loads the saved pass1_full.pt (never re-trained here)
    net = X3.acquisition_net(base, dev)

    chosen, ns, info = {}, {}, {}
    for split in args.splits:
        scouts = scouts_for(ctx, split, dev, args.run)
        idx, probs, ex = X3.select_split(ctx, split, str(scouts), head, net, p1, dev)
        d = ctx.split(split)
        for v, i, b in zip(d.volume_ids, idx, d.bags):
            chosen[v], ns[v] = np.unique(i), b.shape[0]
        k = np.array([len(np.unique(i)) for i in idx])
        n = np.array([b.shape[0] for b in d.bags])
        info[split] = {"volumes": len(d), "mean_slices": float(k.mean()), "mean_n": float(n.mean()),
                       "slice_fraction": float((k / n).mean()), "exit_rate": float(ex.mean())}
        say(f"{split}: {info[split]}")

    saved = load_selection(X3.SEL / f"{X3.TAG}.npz")
    meta = {**{k: v for k, v in saved.meta.items() if k in ("delta", "max_uncertain")},
            "applied_to": f"radchestct/{args.run}", "frozen_from": X3.TAG, "per_split": info}
    SEL_OUT.mkdir(parents=True, exist_ok=True)
    path = save_selection(build_selection(chosen, ns, meta), SEL_OUT / f"{X3.TAG}_rad_{args.run}.npz")
    summary = scout_dirs(args.run)[1].parent.parent / f"lass_selection_summary_{args.run}.json"
    if args.run == "a5":
        summary = ROOT / "outputs/rad_chestct/a5_zero_shot" / "lass_selection_summary.json"
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(json.dumps(meta, indent=1))
    say(f"wrote {path}")


if __name__ == "__main__":
    main()
