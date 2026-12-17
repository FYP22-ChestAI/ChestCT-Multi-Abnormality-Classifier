"""Phase A8: 64 px scout thumbnails of a run's validation volumes (the HU cache is deleted afterwards by a8_holdout.py).

    python scripts/rad_chestct/a8_thumbnails.py --run a8_hold_b0     -> data/rad_chestct/scout_cache/<run>/scout64_val.*
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


from ct_model.selection.scout_cache import build_scout_cache  # noqa: E402
from ct_model.training.config import parse_experiment  # noqa: E402
from ct_model.training.data import open_data  # noqa: E402


def main() -> None:
    import dataclasses

    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    run = ap.parse_args().run
    src = Path("outputs/experiments/p5x_full_qmil_tf_q4/8bf0e87e/seed0/config.yaml")
    base = parse_experiment(yaml.safe_load(src.read_text()))
    cfg = dataclasses.replace(base, data_config="configs/rad_chestct/data.yaml", encode_config="configs/rad_chestct/encode.yaml",
                              data=dataclasses.replace(base.data, source="radchestct", run=run, train_kernel_classes=None))
    recs = open_data(cfg).dataset("val", None, preload=False).records
    meta = build_scout_cache(recs, Path("data/rad_chestct/scout_cache") / run, "val")
    assert json.loads(Path(meta).read_text())["volume_ids"] == [r.volume_id for r in recs]
    print(f"{run}: {len(recs)} thumbnails", flush=True)


if __name__ == "__main__":
    main()
