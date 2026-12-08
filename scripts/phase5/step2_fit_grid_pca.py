"""Phase 5, step 2a: fit the PCA that compresses the patch-grid regions of the LoRA v2 encoder (TRAIN scans only).

    python scripts/phase5/step2_fit_grid_pca.py [--grid 4] [--k 128] [--volumes 400] [--every 3]

The same LoRA v2 encoder as the CLS / cls_mean_max stores (outputs/phase4/encoders/lora_v2_cmm.yaml). For a seeded
sample of train volumes (every ``--every``-th slice), the patch tokens after the final norm are averaged over a
G x G grid of slice regions (ct_model.encoders.timm_vit.grid_regions, the exact function the encoder pools with).
One PCA, shared by all regions, is fitted on those region means (D = 1024 -> k).

Writes outputs/phase5/step2/grid_pca_g<G>_k<k>.npz (grid, mean, components (D, k), explained) and its .json summary.
The encoder config outputs/phase5/encoders/lora_v2_grid<G>.yaml then points at it (pooling cls_grid).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/model"))
ENC = ROOT / "outputs/phase4/encoders/lora_v2_cmm.yaml"
OUT = ROOT / "outputs/phase5/step2"
RUN = "train-sharp-5800+train-soft-1000"  # the run every store was encoded from


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=4)
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--volumes", type=int, default=400)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()

    from encode_volumes import build_parser, settings_from_args
    from ct_model.data.datasets import HUVolumeDataset
    from ct_model.data.volumes import load_run_manifest, select_volumes
    from ct_model.encoders import build_encoder
    from ct_model.encoders.timm_vit import grid_regions

    settings, data_cfg, enc_cfg = settings_from_args(build_parser().parse_args(["--encoder", str(ENC), "--run", RUN]))
    _, manifest = load_run_manifest(data_cfg, settings["source"], settings["run"])
    recs = select_volumes(manifest, data_cfg.paths.cache_dir, splits=("train",), qc_passed_only=settings["qc_passed_only"],
                          kernel_classes=settings["kernel_classes"])
    rng = np.random.default_rng(0)
    recs = [recs[i] for i in sorted(rng.choice(len(recs), min(args.volumes, len(recs)), replace=False))]
    print(f"{len(recs)} train volumes, every {args.every}th slice, grid {args.grid}, k {args.k}", flush=True)

    dev = torch.device("cuda")
    enc = build_encoder(enc_cfg).to(dev).eval()
    model, npre = enc.model, enc.model.num_prefix_tokens
    d = model.num_features
    s1 = torch.zeros(d, dtype=torch.float64, device=dev)
    s2 = torch.zeros(d, d, dtype=torch.float64, device=dev)
    n = 0
    ds = HUVolumeDataset(recs)
    for i in range(len(ds)):
        item = ds[i]
        if item["error"]:
            print("skip", item["volume_id"], item["error"])
            continue
        hu = item["hu"][:: args.every]
        for j in range(0, hu.shape[0], args.batch):
            x = hu[j:j + args.batch].to(dev)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                tok = model.forward_features(enc.input_transform(x))
            reg = grid_regions(tok[:, npre:], args.grid).reshape(-1, d).double()
            s1 += reg.sum(0)
            s2 += reg.T @ reg
            n += reg.shape[0]
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(ds)} volumes, {n} region vectors", flush=True)

    mean = s1 / n
    cov = s2 / n - torch.outer(mean, mean)
    evals, evecs = torch.linalg.eigh(cov)
    evals, evecs = evals.flip(0).clamp_min(0), evecs.flip(1)
    ratio = (evals / evals.sum()).cpu().numpy()
    cum = np.cumsum(ratio)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"grid_pca_g{args.grid}_k{args.k}.npz"
    np.savez(path, grid=np.int64(args.grid), mean=mean.float().cpu().numpy(),
             components=evecs[:, : args.k].float().cpu().numpy(), explained=ratio[: args.k].astype(np.float32))
    summ = {"volumes": len(recs), "every": args.every, "region_vectors": int(n), "grid": args.grid, "k": args.k,
            "width": d, "cum_explained": {str(k): float(cum[k - 1]) for k in (16, 32, 64, 128, 256, 512)}}
    path.with_suffix(".json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
