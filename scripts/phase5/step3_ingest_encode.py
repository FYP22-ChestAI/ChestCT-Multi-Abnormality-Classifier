"""Phase 5, step 3: +5,000 CT-RATE train patients (run train-sharp-10800) -- ingest, encode, scout, delete, chunk by chunk.

    python scripts/phase5/step3_ingest_encode.py [--first K] [--max-chunks N]      (resumable; run inside tmux)

Per chunk of the run's worklist (the next chunk downloads while this one is processed):
  1. ingest.py downloads + preprocesses it into the shared 224 px HU cache (data/cache/; raw deleted by ingest).
     Volumes an earlier run cached are not fetched again; for chunks 0-250 (all cached) this only writes the manifest.
  2. For the chunk's NEW volumes only (not in train-sharp-5800 / train-soft-1000), from ONE read of the HU volume:
       * QC, exactly as qc_report.py does (check_volume + loader checks) -> RUN/p5_qc/chunk_K.csv (+ montages);
       * ONE LoRA v2 forward pass with cls_mean_max pooling (outputs/phase4/encoders/lora_v2_cmm.yaml)
         -> the cls_mean_max store, and its first 1024 columns -> the CLS store (the same tokens, the same encoder);
       * the 64 px LASS scout thumbnails (ct_model.selection.scout_cache.to_scout) -> outputs/selection/scout_cache_x10800/;
     then the new volumes' HU files are deleted. The 10,045 volumes earlier runs use are never touched.
  3. A done marker (RUN/p5_done/chunk_K.done); a finished chunk is skipped on re-run.

Afterwards (scripts/phase5/step3_finalize.py): merge manifests, the run's qc_report.csv (old rows from train-sharp-5800's
report, new rows from p5_qc), assign_splits.py, and the packed scout cache of the new scans.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
RUN = ROOT / "data/runs/ctrate/train-sharp-10800"
OLD_RUNS = [ROOT / "data/runs/ctrate/train-sharp-5800", ROOT / "data/runs/ctrate/train-soft-1000"]
CACHE = ROOT / "data/cache"
EMB = ROOT / "data/embeddings"
CMM = ROOT / "outputs/phase4/encoders/lora_v2_cmm.yaml"
CLS = ROOT / "outputs/adapters/lora_dale2s_kernel_v2/a1a48ce9/seed0/encoder.yaml"
SCOUT = ROOT / "outputs/selection/scout_cache_x10800"
QC, DONE = RUN / "p5_qc", RUN / "p5_done"


def old_volumes() -> set[str]:
    return set().union(*(set(pd.read_csv(r / "worklist.csv", usecols=["volume_id"]).volume_id) for r in OLD_RUNS))


def ingest(k: int) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "scripts/preprocessing/ingest.py", "--source", "ctrate", "--run", RUN.name,
                             "--chunk", f"{k:04d}", "--min-free-gb", "40"], cwd=ROOT)


def qc_row(row, arr, cfg, montage_every_n: bool) -> dict:
    """qc_report.py's check for one cached volume."""
    from ct_preprocessing.pipeline import apply_loader_checks
    from ct_preprocessing.quality import check_volume, save_montage
    spacing = (row.get("spacing_z_mm"), row.get("spacing_y_mm"), row.get("spacing_x_mm"))
    source_name = row["source_name"] if "source_name" in row and pd.notna(row["source_name"]) else None
    res = check_volume(row["volume_id"], arr, spacing, cfg.qc_for(source_name))
    sidecar = CACHE / f"{row['volume_id']}.meta.json"
    if sidecar.exists():
        apply_loader_checks(res, json.loads(sidecar.read_text()).get("loader_checks", {}))
    if not res.passed or montage_every_n:
        save_montage(arr, RUN / "qc_montages" / f"{row['volume_id']}.png")
    return {"volume_id": res.volume_id, "passed": res.passed, "reasons": "; ".join(res.reasons),
            "flags": "; ".join(res.flags), **res.stats}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=0, help="start at this chunk (calibration)")
    ap.add_argument("--max-chunks", type=int, default=None)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()

    import torch
    from ct_preprocessing.cache_record import read_cache_fingerprint
    from ct_preprocessing.config import load_config
    from ct_model.config import load_encoder_config
    from ct_model.embeddings.extract import encode_slices
    from ct_model.embeddings.store import open_store
    from ct_model.encoders import build_encoder
    from ct_model.selection.scout_cache import to_scout
    from ct_model.utils.device import resolve_amp_dtype, resolve_device

    cfg = load_config(str(ROOT / "configs/preprocessing.yaml"))
    for d in (QC, DONE, SCOUT, RUN / "qc_montages"):
        d.mkdir(parents=True, exist_ok=True)
    old = old_volumes()
    wl = pd.read_csv(RUN / "worklist.csv")
    chunks = sorted(wl.chunk.unique())
    todo = [k for k in chunks if k >= args.first and not (DONE / f"chunk_{k:04d}.done").is_file()]
    if args.max_chunks is not None:
        todo = todo[: args.max_chunks]
    print(f"{len(todo)} chunks to do ({len(chunks)} in the run); {len(old)} volumes of earlier runs are never touched", flush=True)
    if not todo:
        print("##### p5 step3 ingest-encode DONE", flush=True)
        return 0

    device = resolve_device("auto")
    amp = resolve_amp_dtype("auto", device)
    hu_fp = read_cache_fingerprint(CACHE)
    cmm_cfg, cls_cfg = load_encoder_config(str(CMM)), load_encoder_config(str(CLS))
    enc, cmm_store, cls_store = None, None, None

    nxt = ingest(todo[0])
    for i, k in enumerate(todo):
        t0 = time.time()
        rc = nxt.wait()
        cm = RUN / "chunk_manifests" / f"chunk_{k:04d}.csv"
        if rc != 0 or not cm.is_file():
            print(f"   ingest of chunk {k} failed (exit {rc}); stopping -- re-run to resume", flush=True)
            return 1
        nxt = ingest(todo[i + 1]) if i + 1 < len(todo) else None
        rows = pd.read_csv(cm, low_memory=False)
        new = rows[~rows.volume_id.isin(old)]
        if new.empty:
            (DONE / f"chunk_{k:04d}.done").write_text("0 new volumes\n")
            print(f"=== chunk {k}: no new volumes ({len(rows)} already cached), {time.time() - t0:.0f} s", flush=True)
            continue
        if enc is None:
            enc = build_encoder(cmm_cfg).to(device).eval()
            cmm_store = open_store(EMB, cmm_cfg, hu_cache_fingerprint=hu_fp, create=False)
            cls_store = open_store(EMB, cls_cfg, hu_cache_fingerprint=hu_fp, create=False)
            assert cmm_store.read_record()["embed_dim"] == 3072 and cls_store.read_record()["embed_dim"] == 1024
        qc, ids, offs, thumbs, n_sl, failed = [], [], [0], [], 0, []
        for j, (_, row) in enumerate(new.iterrows()):
            vid = row["volume_id"]
            assert vid not in old
            path = CACHE / f"{vid}.npy"
            if not path.is_file():
                failed.append((vid, "not preprocessed"))
                qc.append({"volume_id": vid, "passed": False, "reasons": "not preprocessed", "flags": ""})
                continue
            arr = np.load(path)
            qc.append(qc_row(row, arr, cfg, (k * 40 + j) % 25 == 0))
            hu = torch.from_numpy(arr)
            emb, args.batch = encode_slices(enc, hu, device=device, amp_dtype=amp, slice_batch_size=args.batch)
            if not np.isfinite(emb).all():
                failed.append((vid, "non-finite embedding"))
                continue
            cmm_store.write(vid, emb)
            cls_store.write(vid, emb[:, :1024])
            t = to_scout(hu.to(device)).cpu().numpy()
            ids.append(vid)
            thumbs.append(t)
            offs.append(offs[-1] + t.shape[0])
            n_sl += t.shape[0]
        pd.DataFrame(qc).to_csv(QC / f"chunk_{k:04d}.csv", index=False)
        if ids:
            np.savez(SCOUT / f"chunk_{k:04d}.npz", volume_ids=np.array(ids), offsets=np.array(offs, np.int64),
                     data=np.concatenate(thumbs))
        cmm_store.write_index()
        cls_store.write_index()
        deleted = 0
        for vid in ids:  # embeddings in BOTH stores and the scouts saved -> the HU file is no longer needed
            n = int(np.load(CACHE / f"{vid}.npy", mmap_mode="r").shape[0])
            if cmm_store.has(vid, n) and cls_store.has(vid, n):
                (CACHE / f"{vid}.npy").unlink()
                (CACHE / f"{vid}.meta.json").unlink(missing_ok=True)
                deleted += 1
        (DONE / f"chunk_{k:04d}.done").write_text(json.dumps({"new": len(new), "encoded": len(ids), "deleted": deleted,
                                                              "failed": failed}) + "\n")
        print(f"=== chunk {k}: {len(new)} new, {len(ids)} encoded ({n_sl} slices), {deleted} HU deleted, "
              f"{len(failed)} failed {failed[:3]}, QC failed {sum(not q['passed'] for q in qc)}, {time.time() - t0:.0f} s",
              flush=True)
    if nxt is not None:
        nxt.wait()
    print("##### p5 step3 ingest-encode DONE" if args.max_chunks is None else "##### p5 step3 batch done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
