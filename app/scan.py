"""Live prediction for one CT scan: a trained model (one seed, or the average of its seeds) applied to the
scan's stored slice embeddings, turned into the clinical report's present / uncertain / absent output.

    p = Predictor(model.seeds, model.ensemble_dir)          # all seeds: the ensemble the report evaluates
    r = p.predict("valid_1127_a_1")
    r.table()                                               # one row per finding
    r.contributions[r.findings.index("cardiomegaly")]       # which slices drove that finding

The ensemble averages the seeds' probabilities, exactly as the clinical report does
(ct_model.clinical.report), and applies the ensemble's own calibration and thresholds. Slice contributions
are averaged too (each is exact for its seed, in logit units; ct_model.explain.evidence).
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ct_model.explain.clinical import clinical_output
from ct_model.explain.heatmap import slice_heatmap
from ct_model.explain.volume import VolumeExplainer, open_explainer

# (center, width) in HU
WINDOWS = {"Lung": (-600, 1500), "Mediastinum": (50, 350), "Bone": (400, 1800)}
STATES = ("present", "uncertain", "absent")
_CAM_LOCK = threading.Lock()


@dataclass
class ScanResult:
    volume_id: str
    patient_id: str
    split: str
    kernel: str
    n_slices: int
    findings: list[str]
    probability: np.ndarray     # (C,) the model's probability (calibrated when a clinical report exists)
    report_at: np.ndarray       # (C,) present if probability >= this
    ruleout_at: np.ndarray      # (C,) absent if probability < this (== report_at with a single threshold)
    states: list[str]           # (C,) present / uncertain / absent
    truth: np.ndarray           # (C,) 1 / 0 from the radiology report labels, NaN if unknown
    contributions: np.ndarray   # (C, n_slices) each slice's share of the finding's logit
    three_state: bool           # False: no clinical report for this model, the max-F1 threshold is used

    def table(self) -> pd.DataFrame:
        """One row per finding: what the model says, its probability and cut-offs, and what the report says."""
        truth = pd.Series(self.truth).map({1.0: "present", 0.0: "absent"}).fillna("unknown")
        return pd.DataFrame({
            "finding": self.findings, "label": [readable(f) for f in self.findings],
            "model": self.states, "probability": self.probability,
            "absent below": self.ruleout_at, "present from": self.report_at, "report": truth,
            "outcome": [outcome(s, t) for s, t in zip(self.states, truth)],
        })

    def top_slices(self, finding: str, k: int = 5) -> np.ndarray:
        return np.argsort(-self.contributions[self.findings.index(finding)], kind="stable")[:k]


def readable(finding: str) -> str:
    """``pulmonary_fibrotic_sequela`` -> ``Pulmonary fibrotic sequela``."""
    return finding.replace("_", " ").capitalize()


def outcome(state: str, truth: str) -> str:
    """How the model's call compares with the report label."""
    if truth not in ("present", "absent") or state not in STATES:
        return "no label"
    if state == "uncertain":
        return "review"
    if state == "present":
        return "found" if truth == "present" else "false alarm"
    return "missed" if truth == "present" else "ruled out"


class Predictor:
    """The seeds of one configuration, loaded once (keep it in st.cache_resource)."""

    def __init__(self, seed_dirs: list[Path], ensemble_dir: Path | None = None, device: str = "auto"):
        self.members: list[VolumeExplainer] = [open_explainer(d, device=device) for d in seed_dirs]
        self.seed_dirs = [Path(d) for d in seed_dirs]
        # the clinical report of a single seed lives in its run folder, of several in <config>/ensemble
        self.clinical_dir = self.seed_dirs[0] if len(seed_dirs) == 1 else ensemble_dir
        first = self.members[0]
        self.findings: list[str] = list(first.trained.label_names)
        for m in self.members[1:]:
            if list(m.trained.label_names) != self.findings:
                raise ValueError("the seeds of this model predict different findings -- cannot average them")

    @property
    def data_run(self) -> str:
        return self.members[0].data.run.name

    def volumes(self, split: str) -> pd.DataFrame:
        """The scans of a split with embeddings: volume_id, patient_id, kernel, and one 0/1 column per finding."""
        ex = self.members[0]
        rows = []
        for vid in ex.volume_ids(split):
            rec = ex.record(vid)
            rows.append({"volume_id": vid, "patient_id": rec.patient_id, "kernel": rec.kernel_class,
                         **dict(zip(self.findings, ex.labels(vid)))})
        return pd.DataFrame(rows)

    def predict(self, volume_id: str) -> ScanResult:
        ex = self.members[0]
        rec = ex.record(volume_id)
        evidence = [m.evidence(volume_id) for m in self.members]
        probs = np.mean([e.probs for e in evidence], axis=0)
        contributions = np.mean([e.contributions for e in evidence], axis=0)
        clin = clinical_output(self.clinical_dir, self.findings, probs) if self.clinical_dir else None
        if clin is not None:
            prob, hi, lo, states, three = clin.calibrated, clin.report, clin.ruleout, list(clin.states), True
        else:  # no clinical report: the single max-F1 threshold of the seeds, averaged
            thr = np.nanmean([e.thresholds for e in evidence], axis=0)
            prob, hi, lo, three = probs, thr, thr, False
            states = ["n/a" if np.isnan(t) else "present" if p >= t else "absent" for p, t in zip(probs, thr)]
        return ScanResult(volume_id=volume_id, patient_id=rec.patient_id, split=rec.split, kernel=rec.kernel_class,
                          n_slices=int(contributions.shape[1]), findings=self.findings, probability=prob,
                          report_at=hi, ruleout_at=lo, states=states, truth=ex.labels(volume_id),
                          contributions=contributions, three_state=three)

    def hu(self, volume_id: str) -> np.ndarray:
        """(n_slices, H, W) HU, memory-mapped."""
        return self.members[0].hu(volume_id)

    def heatmaps(self, volume_id: str, finding: str, slices, device: str = "cpu",
                 min_cosine: float = 0.99) -> dict[int, np.ndarray]:
        """Grad-CAM map per slice, averaged over the seeds. Re-encodes the slices with the stage-2 encoder
        (built once and kept on the predictor's device). With ``device="cuda"`` the encoder and the heads are
        copied to the GPU for this call only and the memory is given back afterwards, so a shared GPU is
        used for seconds, not for as long as the app runs."""
        import copy

        import torch

        dev = torch.device(device)
        first = self.members[0]
        with _CAM_LOCK:  # one Grad-CAM at a time: it back-propagates through the shared models
            encoder, models = first.encoder(), [m.trained.model for m in self.members]
            if dev != torch.device(first.device):
                encoder, models = copy.deepcopy(encoder).to(dev), [copy.deepcopy(m).to(dev) for m in models]
            try:
                bag, hu = first.bag(volume_id), first.hu(volume_id)  # the seeds share one embedding store
                return {k: np.mean([slice_heatmap(model, encoder, bag, np.array(hu[k]), k, finding, dev,
                                                  min_cosine).heatmap for model in models], axis=0)
                        for k in (int(s) for s in slices)}
            finally:
                del encoder, models
                if dev.type == "cuda":
                    torch.cuda.empty_cache()


def radiological(image: np.ndarray) -> np.ndarray:
    """A (Y, X) slice of the RAS+ cache in the usual radiological view: anterior at the top and the patient's
    right on the viewer's left (the cache has row 0 posterior and column 0 on the patient's left)."""
    return np.asarray(image)[::-1, ::-1]


def window(hu_slice: np.ndarray, center: float, width: float) -> np.ndarray:
    """HU -> uint8 grey levels for one display window."""
    lo = center - width / 2
    return (np.clip((np.asarray(hu_slice, dtype=np.float32) - lo) / width, 0, 1) * 255).astype(np.uint8)


def overlay(grey: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """A [0, 1] heatmap over a uint8 grey image, as RGB uint8 (weak evidence stays transparent)."""
    from matplotlib import colormaps

    rgb = np.repeat(grey[..., None].astype(np.float32) / 255, 3, axis=2)
    colour = colormaps["turbo"](np.clip(heat, 0, 1))[..., :3]
    a = alpha * np.clip(heat, 0, 1)[..., None] ** 0.8
    return ((rgb * (1 - a) + colour * a) * 255).astype(np.uint8)
