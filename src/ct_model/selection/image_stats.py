"""Training-free slice features from the raw image, computed BEFORE the encoder (phase 3, training-free selectors).

Input: one volume's slices as the 64 px uint8 thumbnails of the scout cache (HU window [-997, 888]; building a
thumbnail from a native 512 px slice is an area downsample, ~0.26 MFLOP per slice). Nothing here is learned:
every feature is a fixed formula, so a selector fed with these features is a purely algorithmic method.

    feature set  per-slice vector                                                     dims
    thumb        the 64x64 thumbnail pixels, minus the volume's mean slice             4096
    hist         HU histogram (32 bins over the window), square-rooted (Hellinger)      32
    stats        lung area, image entropy, air / fat / soft-tissue / bone fractions,    8
                 mean and std HU
    all          the three above, each L2-normalised, concatenated                      4136

Every feature set is centred / standardised within the volume (so cosine similarity compares slices of the same
scan with each other, not with an average CT), then L2-normalised, and can go straight into the label-free
selectors of ``selectors.select`` (facility, dpp, divprune, pagerank_topk, pagerank_segment) as ``emb``.
"""
from __future__ import annotations

import numpy as np

from .scout_cache import HU_HI, HU_LO

FEATURES = ("thumb", "hist", "stats", "all")
STAT_NAMES = ("lung_area", "entropy", "air", "fat", "soft_tissue", "bone", "mean_hu", "std_hu")
HIST_BINS = 32


def to_hu(u8: np.ndarray) -> np.ndarray:
    """uint8 thumbnails -> approximate HU (float32), the inverse of the scout-cache windowing."""
    return u8.astype(np.float32) * ((HU_HI - HU_LO) / 255.0) + HU_LO


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def _standardise(x: np.ndarray) -> np.ndarray:
    """Per-dimension z-score within the volume (constant dimensions -> 0)."""
    sd = x.std(0)
    return (x - x.mean(0)) / np.where(sd > 1e-8, sd, 1.0)


def _histogram(u8: np.ndarray, bins: int) -> np.ndarray:
    """(n, bins) per-slice normalised histogram of the uint8 values (equal-width bins over the HU window)."""
    n = len(u8)
    flat = u8.reshape(n, -1).astype(np.int64) * bins // 256 + bins * np.arange(n)[:, None]
    return (np.bincount(flat.ravel(), minlength=n * bins).reshape(n, bins) / flat.shape[1]).astype(np.float32)


def thumb_features(u8: np.ndarray) -> np.ndarray:
    x = u8.reshape(len(u8), -1).astype(np.float32) / 255.0
    return _l2(x - x.mean(0))


def hist_features(u8: np.ndarray) -> np.ndarray:
    h = np.sqrt(_histogram(u8, HIST_BINS))                                     # equal-width HU bins
    return _l2(h - h.mean(0))


def slice_stats(u8: np.ndarray) -> np.ndarray:
    """(n, 8) raw statistics in STAT_NAMES order (area fractions of the whole 64x64 frame)."""
    hu = to_hu(u8).reshape(len(u8), -1)
    frac = lambda lo, hi: ((hu >= lo) & (hu < hi)).mean(1)
    lung = frac(-950, -500)                      # aerated lung parenchyma
    air = frac(-np.inf, -950)                    # outside air + trachea / large airways
    fat = frac(-190, -30)
    soft = frac(-30, 150)
    bone = frac(300, np.inf)
    p = _histogram(u8, 64)                                                         # 64-bin histogram
    ent = -(p * np.log2(np.where(p > 0, p, 1.0))).sum(1)                              # Shannon entropy (bits)
    return np.stack([lung, ent, air, fat, soft, bone, hu.mean(1), hu.std(1)], 1).astype(np.float32)


def stats_features(u8: np.ndarray) -> np.ndarray:
    return _l2(_standardise(slice_stats(u8)))


def features(u8: np.ndarray, kind: str) -> np.ndarray:
    """(n, 64, 64) uint8 thumbnails -> (n, d) L2-normalised training-free features."""
    if kind == "thumb":
        return thumb_features(u8)
    if kind == "hist":
        return hist_features(u8)
    if kind == "stats":
        return stats_features(u8)
    if kind == "all":
        return _l2(np.concatenate([thumb_features(u8), hist_features(u8), stats_features(u8)], 1))
    raise ValueError(f"features must be one of {FEATURES}, got {kind!r}")


FEATURE_DIMS = {"thumb": 64 * 64, "hist": HIST_BINS, "stats": len(STAT_NAMES), "all": 64 * 64 + HIST_BINS + len(STAT_NAMES)}
THUMB_MFLOP_PER_SLICE = 512 * 512 / 1e6     # area downsample of a native 512 px slice to 64 px (one add per pixel)


def selection_gflops(n: int, k: int, kind: str, selector: str, knn: int = 10, pagerank_iters: int = 100) -> float:
    """Analytic FLOP count of one volume's training-free selection (thumbnail + features + similarity + selector).

    Dominant terms only: thumbnails n * 0.26 MFLOP; features ~ n*4096*c; the (n, n) cosine similarity 2 n^2 d;
    facility location k greedy steps over n candidates x n slices (2 k n^2); DPP fast greedy (2 k^2 n + n^2 for the
    kernel); DivPrune k n; PageRank (kNN graph) iters * 2 n * 2 knn. An upper bound -- real code is vectorised."""
    d = FEATURE_DIMS[kind]
    f = n * THUMB_MFLOP_PER_SLICE * 1e6 + 4 * n * 64 * 64 + 2 * n * n * d
    if selector == "facility":
        f += 2 * k * n * n
    elif selector == "dpp":
        f += 2 * k * k * n + 3 * n * n
    elif selector == "divprune":
        f += 2 * k * n
    elif selector in ("pagerank_topk", "pagerank_segment"):
        f += pagerank_iters * 2 * n * 2 * knn + n * n * np.log2(max(knn, 2))
    return float(f / 1e9)
