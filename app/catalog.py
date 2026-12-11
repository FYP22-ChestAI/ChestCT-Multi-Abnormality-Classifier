"""The trained models the app can show: one entry per configuration, its seeds grouped together.

Built from ``ct_model.training.results`` (everything under outputs/experiments/), so a newly trained
configuration appears by itself. Labels follow the app's naming convention (app/names.py:
``P5 · LASS · QMIL · 12.8k``); configurations that share an experiment name are told apart by the settings
that differ between them (``ASL loss``).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from app import names
from ct_model.training.records import read_json
from ct_model.training.results import Results, flatten

ROOT = Path("outputs/experiments")

_IGNORED = {"name", "seed", "device", "output_dir", "data_config", "encode_config"}


@dataclass(frozen=True)
class Model:
    config_hash: str
    name: str                 # the experiment name (configs/model/experiments/<name>.yaml)
    label: str                # unique, readable: what the UI shows
    variant: str              # settings that differ from other configs of the same name ("" if the name is unique)
    dir: Path                 # outputs/experiments/<name>/<hash8>
    seeds: tuple[Path, ...]   # finished seed run folders
    embedding_store: Path     # the stored slice embeddings the model was trained on
    val_auroc: float          # validation macro AUROC, mean over seeds
    test_auroc: float | None  # test macro AUROC, mean over seeds (None: not evaluated on test)
    ensemble_auroc: float | None = None   # test macro AUROC of the seed ensemble (as in the reports)
    ensemble_auprc: float | None = None
    report_dir: Path | None = None        # the ensemble's latest clinical report on test
    lass: bool = False                    # reads only the LASS-selected slices (else every slice)
    train_volumes: int | None = None      # CT-RATE training scans the head was trained on

    @property
    def hash8(self) -> str:
        return self.config_hash[:8]

    @property
    def score(self) -> float | None:
        """The headline test macro AUROC: the seed ensemble's when it was evaluated, else the mean over seeds."""
        return self.ensemble_auroc if self.ensemble_auroc is not None else self.test_auroc

    @property
    def can_predict(self) -> bool:
        """Live prediction needs the embeddings and a checkpoint of every seed on this machine."""
        return self.embedding_store.is_dir() and bool(self.seeds) and all(
            (s / "checkpoints" / "best.pt").is_file() for s in self.seeds)

    @property
    def ensemble_dir(self) -> Path:
        return self.dir / "ensemble"


def _variants(runs: pd.DataFrame) -> dict[str, str]:
    """config hash -> the settings that tell it apart from the other configs of the same experiment name."""
    out = {}
    for _, group in runs.drop_duplicates("config_hash").groupby("name"):
        if len(group) == 1:
            out[group.config_hash.iloc[0]] = ""
            continue
        configs = pd.DataFrame(
            [flatten(yaml.safe_load(Path(d, "config.yaml").read_text(encoding="utf-8")) or {}) for d in group.dir],
            index=group.config_hash).astype(object)
        differ = [c for c in configs if c not in _IGNORED and configs[c].astype(str).nunique() > 1]
        for h, row in configs[differ].iterrows():
            out[h] = ", ".join(f"{_setting(c)}={_VALUES.get(str(row[c]), row[c])}" for c in differ)
    return out


_VALUES = {"bce": "BCE", "weighted_bce": "weighted BCE", "asl": "ASL"}


def _setting(key: str) -> str:
    """``loss.type`` -> ``loss``, ``optim.max_epochs`` -> ``max_epochs``."""
    parts = key.split(".")
    return parts[-2] if parts[-1] == "type" and len(parts) > 1 else parts[-1]


def _readable_variant(variant: str) -> str:
    """``loss=ASL, max_epochs=30, patience=30`` -> ``loss=ASL, 30 epochs, patience 30`` (loss is named in app/names)."""
    out = []
    for part in filter(None, (p.strip() for p in variant.split(","))):
        key, _, value = part.partition("=")
        out.append({"max_epochs": f"{value} epochs", "patience": f"patience {value}"}.get(key, part))
    return ", ".join(out)


def _is_lass(seed_dir: Path) -> bool:
    cfg = yaml.safe_load((seed_dir / "config.yaml").read_text(encoding="utf-8")) or {}
    return ((cfg.get("data") or {}).get("train_slice_sampler") or {}).get("mode") == "selected"


def ensemble_reports(results: Results) -> pd.DataFrame:
    """The latest clinical report of each configuration's seed ensemble on test, one row per config hash.
    These are the numbers the progress reports quote (the seeds' probabilities averaged, then scored)."""
    clin = results.clinical
    if clin.empty or "ensemble" not in clin:
        return pd.DataFrame()
    clin = clin[clin["ensemble"].astype(bool) & (clin["eval_split"] == "test")]
    return clin.sort_values("reported").drop_duplicates("config_hash", keep="last").set_index("config_hash")


def list_models(results: Results) -> list[Model]:
    """Every configuration with at least one finished seed, best test AUROC first (seed ensemble where it was
    evaluated, else the mean over seeds; then validation)."""
    runs = results.runs[results.runs["status"] == "finished"]
    if runs.empty:
        return []
    variants = _variants(runs)
    test = results.test
    if not test.empty and "group_by" in test:
        test = test[(test["group_by"] == "all") & (test["eval_split"] == "test")]
    test_auroc = test.groupby("config_hash")["macro_auroc"].mean() if not test.empty else pd.Series(dtype=float)
    ens = ensemble_reports(results)

    models = []
    for h, group in runs.groupby("config_hash", sort=False):
        name = group["name"].iloc[0]
        seeds = tuple(Path(d) for d in group.sort_values("seed")["dir"])
        data = read_json(seeds[0] / "run_info.json").get("data") or {}
        store = data.get("embedding_store") or ""
        lass, n_train = _is_lass(seeds[0]), data.get("train_volumes")
        label = names.model_name(name, lass, n_train, _readable_variant(variants.get(h, "")))
        e = ens.loc[h] if h in ens.index else None
        models.append(Model(config_hash=h, name=name, label=label, variant=variants.get(h, ""),
                            dir=seeds[0].parent, seeds=seeds, embedding_store=Path(store),
                            val_auroc=float(group["val_macro_auroc"].mean()),
                            test_auroc=float(test_auroc[h]) if h in test_auroc else None,
                            ensemble_auroc=float(e["macro_auroc"]) if e is not None else None,
                            ensemble_auprc=float(e["macro_auprc"]) if e is not None else None,
                            report_dir=Path(e["dir"]) if e is not None and pd.notna(e.get("dir")) else None,
                            lass=lass, train_volumes=n_train))
    labels = [m.label for m in models]
    models = [m if labels.count(m.label) == 1 else
              Model(**{**m.__dict__, "label": f"{m.label} [{m.hash8}]"}) for m in models]
    return sorted(models, key=lambda m: (m.score is None, -(m.score or 0.0), -m.val_auroc))
