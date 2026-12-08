"""Phase 4, step 6: resolution pilot -- the 1,411 validation volumes re-ingested at 448 px, encoded, HU deleted.

    python scripts/phase4/step6_hr_pilot.py            (resumable; run inside tmux)

Per chunk of 40 volumes (the next chunk downloads while this one encodes): ingest.py downloads + preprocesses it into data/cache_hr448/ (raw deleted by ingest),
the LoRA v2 encoder (outputs/phase4/encoders/lora_v2_hr448.yaml) encodes it into data/embeddings/, then the chunk's
448 px HU volumes are deleted. Disk never holds more than one chunk. A marker per chunk makes it resumable.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ct_model.config import load_encoder_config  # noqa: E402
from ct_model.data.volumes import select_volumes  # noqa: E402
from ct_preprocessing.cache_record import read_cache_fingerprint  # noqa: E402

CFG = ROOT / "configs/preprocessing_hr448.yaml"
RUN = ROOT / "data/runs_hr448/ctrate/val-hr448"
CACHE = ROOT / "data/cache_hr448"
ENC = ROOT / "outputs/phase4/encoders/lora_v2_hr448.yaml"
MARK = RUN / "encoded"


def main():
    import torch  # noqa: F401
    from ct_model.embeddings.extract import encode_volumes
    from ct_model.embeddings.store import open_store
    from ct_model.encoders import build_encoder
    from ct_model.utils.device import resolve_amp_dtype, resolve_device

    MARK.mkdir(exist_ok=True)
    n_chunks = int(pd.read_csv(RUN / "worklist.csv").chunk.max()) + 1
    enc_cfg = load_encoder_config(str(ENC))
    device = resolve_device("auto")
    amp = resolve_amp_dtype("auto", device)
    encoder, store = None, None
    def ingest(k):                                          # download + preprocess one chunk (CPU / network)
        return subprocess.Popen([sys.executable, "scripts/preprocessing/ingest.py", "--config", str(CFG), "--source",
                                 "ctrate", "--run", "val-hr448", "--chunk", f"{k:04d}", "--min-free-gb", "40"], cwd=ROOT)

    todo = [k for k in range(n_chunks) if not (MARK / f"chunk_{k:04d}.done").is_file()]
    nxt = ingest(todo[0]) if todo else None
    for i, k in enumerate(todo):
        print(f"=== chunk {k}/{n_chunks} ingest", flush=True)
        rc = nxt.wait()
        cm = RUN / "chunk_manifests" / f"chunk_{k:04d}.csv"
        if rc != 0 or not cm.is_file():
            print(f"   ingest of chunk {k} failed (exit {rc}); stopping -- re-run to resume", flush=True)
            return 1
        nxt = ingest(todo[i + 1]) if i + 1 < len(todo) else None   # next download overlaps this encode
        rows = pd.read_csv(cm, low_memory=False)
        rows["split"] = "val"
        recs = [x for x in select_volumes(rows, CACHE, splits=("val",)) if x.npy_path.is_file()]
        if encoder is None:
            encoder = build_encoder(enc_cfg)
            store = open_store(ROOT / "data/embeddings", enc_cfg, hu_cache_fingerprint=read_cache_fingerprint(CACHE),
                               embed_dim=encoder.embed_dim, provenance=encoder.provenance())
        print(f"=== chunk {k} encode {len(recs)} volumes", flush=True)
        s = encode_volumes(recs, encoder, store, device=device, amp_dtype=amp, slice_batch_size=64, num_workers=2)
        store.write_index()
        if s.failed:
            print(f"   {len(s.failed)} failed: {list(s.failed)[:5]}", flush=True)
        for x in recs:                                   # keep only the embeddings
            if store.has(x.volume_id, x.n_slices):
                x.npy_path.unlink(missing_ok=True)
                x.npy_path.with_suffix(".meta.json").unlink(missing_ok=True)
        (MARK / f"chunk_{k:04d}.done").write_text(f"{len(recs)} encoded\n")
        print(f"=== chunk {k} done: {len(recs)} volumes, {s.slices_per_second:.0f} slices/s", flush=True)
    print("##### hr_pilot DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
