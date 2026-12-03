"""Slice-axis geometry shared by every selector: equal segments, cells around chosen slices, budget splits.

All functions work on 0-based slice positions of one volume with ``n`` slices (foot -> head).
"""
from __future__ import annotations

import numpy as np


def segments(n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """``k`` equal segments of ``0..n-1``: (lo, hi) with hi exclusive (as SliceSampler random_k)."""
    edges = np.linspace(0, n, k + 1)
    return np.ceil(edges[:-1]).astype(np.int64), np.ceil(edges[1:]).astype(np.int64)


def uniform(n: int, k: int) -> np.ndarray:
    """Segment midpoints (SliceSampler uniform_k); every slice when n <= k."""
    if n <= k:
        return np.arange(n)
    edges = np.linspace(0, n, k + 1)
    return np.floor((edges[:-1] + edges[1:]) / 2).astype(np.int64)


def random_k(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    if n <= k:
        return np.arange(n)
    lo, hi = segments(n, k)
    return lo + (rng.random(k) * (hi - lo)).astype(np.int64)


def cells(chosen: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """The cell of each chosen slice: the slices nearer to it than to any other chosen one (Voronoi along z).
    Returns (lo, hi), hi exclusive, in the order of ``np.sort(chosen)``; the cells tile 0..n-1."""
    c = np.sort(np.asarray(chosen, dtype=np.int64))
    mids = (c[:-1] + c[1:]) // 2 + 1          # first slice of the next cell
    lo = np.concatenate([[0], mids])
    hi = np.concatenate([mids, [n]])
    return lo, hi


def cell_mass(weights: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """(..., n) per-slice weights -> (..., n_cells) summed inside each cell."""
    cs = np.concatenate([np.zeros(weights.shape[:-1] + (1,)), np.cumsum(weights, axis=-1)], axis=-1)
    return cs[..., hi] - cs[..., lo]


def dhondt(weights: np.ndarray, seats: int, capacity: np.ndarray) -> np.ndarray:
    """Split ``seats`` over cells by the D'Hondt rule on ``weights``, at most ``capacity[j]`` per cell."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(w.sum(), 1e-12) + 1e-9               # every cell can still win a seat
    cap = np.asarray(capacity, dtype=np.int64)
    alloc = np.zeros(len(w), dtype=np.int64)
    for _ in range(min(int(seats), int(cap.sum()))):
        score = np.where(alloc < cap, w / (alloc + 1), -1.0)
        alloc[int(np.argmax(score))] += 1
    return alloc


def spread_in_cell(lo: int, hi: int, taken: set[int], count: int) -> list[int]:
    """``count`` new slices in [lo, hi) not in ``taken``, as evenly spread as possible (farthest-point)."""
    free = [p for p in range(lo, hi) if p not in taken]
    if count >= len(free):
        return free
    out: list[int] = []
    anchors = sorted(p for p in taken if lo <= p < hi)
    for _ in range(count):
        ref = anchors + out
        best = max(free, key=lambda p: (min(abs(p - q) for q in ref) if ref else min(p - lo, hi - 1 - p), -p))
        out.append(best)
        free.remove(best)
    return sorted(out)


def add_by_mass(chosen: np.ndarray, n: int, mass: np.ndarray, extra: int) -> np.ndarray:
    """Stage 2: spend ``extra`` new slices over the cells of ``chosen`` in proportion to ``mass`` (one value per
    cell, in sorted-chosen order), spread inside each cell. Returns the sorted union."""
    c = np.sort(np.unique(np.asarray(chosen, dtype=np.int64)))
    lo, hi = cells(c, n)
    alloc = dhondt(mass, extra, (hi - lo) - 1)
    taken = set(c.tolist())
    new: list[int] = []
    for j in np.nonzero(alloc)[0]:
        pts = spread_in_cell(int(lo[j]), int(hi[j]), taken, int(alloc[j]))
        new += pts
        taken.update(pts)
    return np.sort(np.array(sorted(taken), dtype=np.int64))
