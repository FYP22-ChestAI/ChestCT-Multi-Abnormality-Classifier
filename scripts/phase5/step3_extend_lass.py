"""Phase 5, step 3: apply the FROZEN Phase-3 LASS selector to the new train scans of run train-sharp-10800.

    python scripts/phase5/step3_extend_lass.py check     # reproduce the saved VALIDATION selection through this code path
    python scripts/phase5/step3_extend_lass.py extend    # select slices on the new train scans, write the extended file

Phase-3 LASS = ts_lass_fl_16+16_learned_exit: stage 1 lass_fl K16 on the 64 px `conv` scout, pass-1 ABMIL heads,
learned acquisition of 16 more slices, global exit gate. Nothing of it is re-fitted here:
  * scout              outputs/selection/scouts/conv/scout.pt, run on the new scans' thumbnails (scout_cache_x10800);
  * stage 1            the same selector, with the Phase-3 train prevalence (not the new train's);
  * pass-1 probs       the pass-1 head that Phase 3 trained on all 6,826 train scans (seed 100). Phase 3 did not save it,
                       so it is re-trained identically and checked against the saved validation probabilities;
  * acquisition        outputs/selection/two_stage/lass_fl_k16/acquisition.pt;
  * exit gate          delta / max_uncertain and thresholds from the saved selection and pass-1 file.
The new scans are out-of-sample for every component, as the cross-fitted original train scans were.

`extend` writes outputs/selection/selections/ts_lass_fl_16+16_learned_exit_x10800.npz: every old volume's indices
byte-identical to the Phase-3 file, plus the new train scans. Work files: outputs/phase5/step3/lass_x/.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/model"))
import phase3 as P3  # noqa: E402

from ct_model.selection import two_stage as TS  # noqa: E402
from ct_model.selection.context import SelectionContext, SplitData  # noqa: E402
from ct_model.selection.heads import forward_bags, train_heads  # noqa: E402
from ct_model.selection.scout import export_scout, load_scout  # noqa: E402
from ct_model.selection.scout_cache import ScoutCache  # noqa: E402
from ct_model.selection.selection_file import build_selection, load_selection, save_selection  # noqa: E402
from ct_model.utils.log import say  # noqa: E402

SEL = ROOT / P3.OUT / "selections"
TAG = "ts_lass_fl_16+16_learned_exit"
WORK = ROOT / P3.OUT / "two_stage" / "lass_fl_k16"
X = ROOT / "outputs/phase5/step3/lass_x"
SCOUT_X = ROOT / P3.OUT / "scout_cache_x10800"
NEW_RUN = "train-sharp-10800+train-soft-1000"
XSCOUT = "conv_x10800"  # outputs/selection/scouts/conv_x10800/outputs_train.npz = the new scans only


class ChunkScouts:
    """The new scans' 64 px thumbnails (one .npz per ingest chunk), with ScoutCache's .volume() interface."""

    def __init__(self, folder: Path):
        self.files = {}
        for f in sorted(folder.glob("chunk_*.npz")):
            for v in np.load(f)["volume_ids"].astype(str):
                self.files[v] = f
        self._cur = (None, None)

    def volume(self, vid: str) -> np.ndarray:
        f = self.files[vid]
        if self._cur[0] != f:
            self._cur = (f, np.load(f))
        z = self._cur[1]
        i = list(z["volume_ids"].astype(str)).index(vid)
        return z["data"][z["offsets"][i]:z["offsets"][i + 1]]


class NewTrainContext(SelectionContext):
    """The reference context, but split("train") = only the new train scans and the prevalence frozen at Phase 3's."""

    @classmethod
    def from_base(cls, base: SelectionContext, run: str, exclude: set[str]) -> "NewTrainContext":
        from ct_model.training.data import open_data
        ctx = cls(base.reference_dir, base.reference, base.label_names,
                  open_data(base.cfg, run=run, labels=base.label_names))
        ctx._prev = base.train_prevalence()
        ctx._exclude = exclude
        return ctx

    def split(self, name: str) -> SplitData:
        if name != "train":
            raise ValueError("the extension context only has the new train scans")
        if name not in self._splits:
            ds = self.data.dataset("train", None, preload=False)
            keep = [i for i, r in enumerate(ds.records) if r.volume_id not in self._exclude]
            say(f"  loading {len(keep)} new train bags (of {len(ds)} train)")
            y = ds.labels()
            self._splits[name] = SplitData(
                "train", [ds.records[i].volume_id for i in keep], np.array([ds.records[i].patient_id for i in keep]),
                np.array([ds.records[i].kernel_class for i in keep]), y[keep], [np.array(ds.bag(i)) for i in keep])
        return self._splits[name]

    def train_prevalence(self) -> np.ndarray:
        return self._prev


def gate_from_meta() -> tuple[float, int]:
    m = load_selection(SEL / f"{TAG}.npz").meta
    return float(m["delta"]), int(m["max_uncertain"])


def full_pass1_head(ctx: SelectionContext, stage1, dev) -> torch.nn.Module:
    """pass_one()'s "all train" head, re-trained exactly as Phase 3 did (seed 0 + 100, jitter 1)."""
    path = X / "pass1_full.pt"
    tr, va = ctx.split("train"), ctx.split("val")
    names, C = ctx.label_names, len(ctx.label_names)

    def bag_fn(i, ep, rng):
        idx = stage1.indices["train"][i]
        idx = np.unique(np.clip(idx + rng.integers(-1, 2, len(idx)), 0, tr.bags[i].shape[0] - 1))
        return tr.bags[i][idx]

    va_bags = [b[i] for b, i in zip(va.bags, stage1.indices["val"])]
    model = train_heads(ctx.cfg, C, names, bag_fn, tr.y, va_bags, va.y, tr.bags, seed=100, device=dev)
    X.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return model


def acquisition_net(ctx, dev) -> TS.AcquisitionNet:
    net = TS.AcquisitionNet(len(ctx.label_names), in_dim=1024).to(dev)
    net.load_state_dict(torch.load(WORK / "acquisition.pt", map_location=dev, weights_only=True))
    return net.eval()


def select_split(ctx, split: str, scout_name: str, head, net, p1, dev) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Frozen LASS on one split of ``ctx``: (indices per volume, pass-1 probs, exit mask)."""
    s1 = P3.run_selector(ctx, "lass_fl", 16, scout_name, splits=(split,))
    stage1 = TS.StageOneBags({split: s1[split]})
    d = ctx.split(split)
    probs, _ = forward_bags(head, [b[i] for b, i in zip(d.bags, s1[split])], dev)
    q = TS.predict_cell_mass(net, ctx, split, stage1, dev)
    delta, m = gate_from_meta()
    ex = TS.exit_mask(probs, p1.thresholds, delta, m)
    idx = TS.stage_two(stage1, split, [b.shape[0] for b in d.bags], 16, probs, q, ex, "learned")
    return idx, probs, ex


def cmd_check(dev):
    base = SelectionContext.open(ROOT / P3.REFERENCE)
    stage1 = pickle.loads((WORK / "stage1.pkl").read_bytes())
    p1 = pickle.loads((WORK / "pass1.pkl").read_bytes())
    va = base.split("val")
    out = {}

    # 1. the scout re-run on cached thumbnails reproduces the exported relevance
    model = load_scout(ROOT / P3.OUT / "scouts/conv/scout.pt", dev)
    ids = va.volume_ids[:25]
    tmp = X / "check_scout_val.npz"
    X.mkdir(parents=True, exist_ok=True)
    export_scout(model, ScoutCache(ROOT / P3.OUT / "scout_cache", "val"), ids, tmp, dev)
    a, b = np.load(tmp), np.load(ROOT / P3.OUT / "scouts/conv/outputs_val.npz")
    pos = {v: i for i, v in enumerate(b["volume_ids"].astype(str))}
    diffs = [np.abs(a["rel"][a["offsets"][i]:a["offsets"][i + 1]].astype(np.float32) -
                    b["rel"][b["offsets"][pos[v]]:b["offsets"][pos[v] + 1]].astype(np.float32)).max() for i, v in enumerate(ids)]
    out["scout_rel_max_abs_diff"] = float(max(diffs))

    # 2. stage 1 through run_selector reproduces stage1.pkl on val
    s1 = P3.run_selector(base, "lass_fl", 16, "conv", splits=("val",))
    out["stage1_val_identical"] = float(np.mean([np.array_equal(x, y) for x, y in zip(s1["val"], stage1.indices["val"])]))

    # 3. the re-trained full pass-1 head reproduces the saved val probabilities and exit decisions
    head = full_pass1_head(base, stage1, dev)
    pv, _ = forward_bags(head, [b[i] for b, i in zip(va.bags, stage1.indices["val"])], dev)
    delta, m = gate_from_meta()
    e_new, e_old = TS.exit_mask(pv, p1.thresholds, delta, m), TS.exit_mask(p1.probs["val"], p1.thresholds, delta, m)
    out.update(pass1_val_max_abs_diff=float(np.abs(pv - p1.probs["val"]).max()),
               pass1_val_corr=float(np.corrcoef(pv.ravel(), p1.probs["val"].ravel())[0, 1]),
               exit_val_agreement=float((e_new == e_old).mean()), exit_rate_saved=float(e_old.mean()), exit_rate_now=float(e_new.mean()))

    # 4. the saved acquisition net reproduces cell_mass.pkl on val
    net = acquisition_net(base, dev)
    q_saved, _ = pickle.loads((WORK / "cell_mass.pkl").read_bytes())
    q = TS.predict_cell_mass(net, base, "val", stage1, dev)
    out["acq_val_max_abs_diff"] = float(max(np.abs(x - y).max() for x, y in zip(q, q_saved["val"])))

    # 5. end to end on val vs the saved selection file
    idx, _, _ = select_split(base, "val", "conv", head, net, p1, dev)
    saved = load_selection(SEL / f"{TAG}.npz")
    same = [np.array_equal(np.unique(i), saved.indices(v))
            for v, i in zip(va.volume_ids, idx)]
    out["end_to_end_val_identical"] = float(np.mean(same))
    (X / "check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def cmd_extend(dev):
    base = SelectionContext.open(ROOT / P3.REFERENCE)
    saved = load_selection(SEL / f"{TAG}.npz")
    old_ids = set(saved.volume_ids.astype(str))
    ctx = NewTrainContext.from_base(base, NEW_RUN, exclude=old_ids)
    d = ctx.split("train")
    say(f"{len(d)} new train scans")
    scouts = ChunkScouts(SCOUT_X)
    missing = [v for v in d.volume_ids if v not in scouts.files]
    if missing:
        raise SystemExit(f"{len(missing)} new train scans have no scout thumbnails, e.g. {missing[:5]}")
    folder = ROOT / P3.OUT / "scouts" / XSCOUT
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "outputs_train.npz").is_file():
        export_scout(load_scout(ROOT / P3.OUT / "scouts/conv/scout.pt", dev), scouts, d.volume_ids, folder / "outputs_train.npz", dev)
    stage1 = pickle.loads((WORK / "stage1.pkl").read_bytes())
    p1 = pickle.loads((WORK / "pass1.pkl").read_bytes())
    head = build_head(base, stage1, dev)
    idx, probs, ex = select_split(ctx, "train", XSCOUT, head, acquisition_net(base, dev), p1, dev)

    chosen = {str(v): saved.indices(str(v)) for v in saved.volume_ids}
    ns = {str(v): int(n) for v, n in zip(saved.volume_ids, saved.n_slices)}
    for v, i, b in zip(d.volume_ids, idx, d.bags):
        chosen[v], ns[v] = i, b.shape[0]
    meta = dict(saved.meta)
    meta.update(extended_from=TAG, extended_run=NEW_RUN, new_train_volumes=len(d),
                new_train_mean_slices=float(np.mean([len(np.unique(i)) for i in idx])), new_train_exit_rate=float(ex.mean()))
    path = save_selection(build_selection(chosen, ns, meta), SEL / f"{TAG}_x10800.npz")
    ext = load_selection(path)
    assert all(np.array_equal(ext.indices(v), saved.indices(v)) for v in old_ids), "an old volume's indices changed"
    np.savez(X / "new_train_pass1.npz", volume_ids=np.array(d.volume_ids), probs=probs, exit=ex)
    say(f"wrote {path}: {len(ext)} volumes; new train: {len(d)} scans, {meta['new_train_mean_slices']:.1f} slices, "
        f"exit rate {ex.mean():.3f} (old train: {saved.meta['exit_rate']['train']:.3f})")


def build_head(base, stage1, dev):
    path = X / "pass1_full.pt"
    if not path.is_file():
        return full_pass1_head(base, stage1, dev)
    from ct_model.training.trainer import build_model
    model = build_model(base.cfg, 1024, base.label_names)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "extend"])
    args = ap.parse_args()
    dev = P3._device()
    {"check": cmd_check, "extend": cmd_extend}[args.cmd](dev)


if __name__ == "__main__":
    main()
