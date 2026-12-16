"""Stream RAD-ChestCT volumes into our preprocessed cache, never holding the record.

Per chunk: fetch N volumes in parallel (md5-checked) -> preprocess each with the
unchanged CT-RATE settings via the rad_npz loader -> write data/rad_chestct/cache/<id>.npy
+ .meta.json -> delete the raw .npz. Resumable: volumes already cached with the current
preprocessing fingerprint are skipped.

    # a stratified sample of train/valid scans (A3)
    python scripts/rad_chestct/ingest.py --name a3_sample --sample 60 --pools trn val --seed 0
    # a whole split (A5: test; thresholds: val)
    python scripts/rad_chestct/ingest.py --name test --pools tst

The run's record goes to data/rad_chestct/manifest/ingest_<name>.csv (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import zenodo_fetch as zf  # noqa: E402

from ct_preprocessing.config import load_config  # noqa: E402
from ct_preprocessing.preprocess import config_fingerprint, preprocess_one  # noqa: E402

CACHE = Path("data/rad_chestct/cache")
META = Path("data/rad_chestct/metadata")


def cached_ok(vid: str, fingerprint: str) -> bool:
    meta = CACHE / f"{vid}.meta.json"
    return (CACHE / f"{vid}.npy").exists() and meta.exists() and json.loads(meta.read_text())["fingerprint"] == fingerprint


def _prep(args: tuple) -> dict:
    path, cfg, qc = args
    r = preprocess_one(path, CACHE, cfg, volume_id=Path(path).stem, scan_format="rad_npz", qc_thresholds=qc)
    return {"volume_id": r.volume_id, "ok": r.ok, "n_slices": r.n_slices, "qc_passed": r.qc_passed,
            "crop_shape": "x".join(map(str, r.crop_shape)) if r.crop_shape else None,
            "seconds": round(r.seconds, 1), "error": r.error}


def choose(args: argparse.Namespace) -> list[str]:
    s = pd.read_csv(META / "Summary_3630.csv")
    s = s[s.NoteAcc_DEID.str[:3].isin(args.pools)]
    if args.keys_file:
        keep = {k.strip().removesuffix(".npz") for k in Path(args.keys_file).read_text().split()}
        s = s[s.NoteAcc_DEID.isin(keep)]
    if args.sample:
        m = pd.read_csv(META / "CT_Scan_Metadata_Complete_35747.csv", usecols=["NoteAcc_DEID", "Manufacturer"])
        s = s.merge(m, on="NoteAcc_DEID")
        # proportional to manufacturer, one scan per patient
        s = s.drop_duplicates("MRN_DEID")
        frac = args.sample / len(s)
        s = s.groupby("Manufacturer", group_keys=False).apply(
            lambda g: g.sample(max(1, round(len(g) * frac)), random_state=args.seed))
    return sorted(s.NoteAcc_DEID)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--pools", nargs="+", choices=["trn", "val", "tst"], required=True)
    ap.add_argument("--sample", type=int, default=0, help="random patients, stratified by manufacturer")
    ap.add_argument("--keys-file", help="restrict to these volume ids")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--fetch-workers", type=int, default=8)
    ap.add_argument("--prep-workers", type=int, default=4)
    ap.add_argument("--min-free-gb", type=float, default=20.0)
    args = ap.parse_args()

    cfg = load_config()
    fp = config_fingerprint(cfg.preprocess)
    CACHE.mkdir(parents=True, exist_ok=True)
    ids = choose(args)
    out = zf.MANIFEST.parent / f"ingest_{args.name}.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["volume_id"])
    todo = [v for v in ids if not cached_ok(v, fp)]
    print(f"{args.name}: {len(ids)} volumes chosen, {len(ids) - len(todo)} already cached, {len(todo)} to ingest",
          flush=True)

    rows = {r["volume_id"]: r for r in done.to_dict("records")}
    for v in ids:
        if v not in rows and cached_ok(v, fp):
            meta = json.loads((CACHE / f"{v}.meta.json").read_text())["stats"]
            rows[v] = {"volume_id": v, "ok": True, "n_slices": meta["n_slices"], "qc_passed": meta["qc_passed"],
                       "crop_shape": meta["crop_shape"], "seconds": None, "error": None}

    for i in range(0, len(todo), args.chunk):
        chunk = todo[i:i + args.chunk]
        keys = [f"{v}.npz" for v in chunk]
        ns = argparse.Namespace(csv=False, keys=keys, keys_file=None, prefix=None, limit=0,
                                min_free_gb=args.min_free_gb, workers=args.fetch_workers)
        zf.fetch(ns)
        paths = [zf.dest(k) for k in keys if zf.dest(k).exists()]
        with ProcessPoolExecutor(args.prep_workers) as pool:
            for r in pool.map(_prep, [(p, cfg.preprocess, cfg.qc) for p in paths]):
                rows[r["volume_id"]] = r
        man = zf.read_manifest()
        for p in paths:          # the raw file is never kept: the cache is the permanent copy
            p.unlink()
            for m in man:
                if m["key"] == p.name:
                    m["status"] = "removed"
        zf.write_manifest(man)
        pd.DataFrame(rows.values()).sort_values("volume_id").to_csv(out, index=False)
        free = shutil.disk_usage(CACHE).free / 1e9
        print(f"chunk {i // args.chunk + 1}: {len(paths)} processed; {len(rows)}/{len(ids)} in record; "
              f"{free:.0f} GB free", flush=True)
        if len(paths) < len(chunk):
            print("stop: some volumes were not fetched (disk floor or network); rerun to resume", flush=True)
            sys.exit(2)   # non-zero, so a wrapper script retries instead of moving on


if __name__ == "__main__":
    main()
