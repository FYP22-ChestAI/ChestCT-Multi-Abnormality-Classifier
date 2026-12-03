"""Subset objectives over one volume's slice features (phase 3, stage 1 and the label-free baselines).

``x`` is (n, d) slice features (the scout's embeddings); every function returns sorted slice indices.

    facility_location   max_S  sum_j m_j max_{i in S} sim(i, j)       (FLoC-style coverage; LASS stage 1 with m = PageRank mass)
    max_volume          MaxInfo: greedy max volume of the selected (L2-normalised) features (Gram-Schmidt residual)
    dpp_map             greedy MAP of a DPP with an RBF kernel (Chen et al. 2018 fast greedy)
    max_min             DivPrune: greedy max-min cosine distance (farthest point)
    kmeans_medoids      TAC-SUM-style: k-means on [features, position]; the slice nearest each centroid

Greedy facility location reaches at least (1 - 1/e) of the optimum (the objective is monotone submodular).
The exact greedy below evaluates every gain each step; lazy evaluation gives the same set and is not needed
at n ~ 226.
"""
from __future__ import annotations

import numpy as np


def cosine_sim(x: np.ndarray, clip: bool = True) -> np.ndarray:
    z = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    s = z @ z.T
    return np.clip(s, 0.0, None) if clip else s


def _fill(chosen: list[int], n: int, k: int) -> np.ndarray:
    """Pad with evenly spread unused slices if an objective stopped early (e.g. all gains 0)."""
    if len(chosen) < min(k, n):
        rest = [p for p in np.linspace(0, n - 1, n).astype(int) if p not in set(chosen)]
        step = max(1, len(rest) // max(1, min(k, n) - len(chosen)))
        chosen = chosen + rest[::step][: min(k, n) - len(chosen)]
    return np.sort(np.array(chosen[:k], dtype=np.int64))


def facility_location(sim: np.ndarray, k: int, mass: np.ndarray | None = None,
                      init: np.ndarray | None = None) -> np.ndarray:
    """Greedy weighted facility location on a (n, n) non-negative similarity; ``mass`` (n,) >= 0, default
    uniform. ``init`` slices are taken first (counted in k)."""
    n = sim.shape[0]
    if n <= k:
        return np.arange(n)
    m = np.ones(n) if mass is None else np.maximum(np.asarray(mass, dtype=np.float64), 0)
    cur = np.zeros(n)
    chosen: list[int] = []
    for i in ([] if init is None else list(np.asarray(init, dtype=int))):
        chosen.append(int(i))
        cur = np.maximum(cur, sim[i])
    avail = np.ones(n, dtype=bool)
    avail[chosen] = False
    while len(chosen) < k:
        gains = (np.maximum(sim - cur[None, :], 0.0) * m[None, :]).sum(1)
        gains[~avail] = -1.0
        i = int(np.argmax(gains))
        if gains[i] <= 0:
            break
        chosen.append(i)
        avail[i] = False
        cur = np.maximum(cur, sim[i])
    return _fill(chosen, n, k)


def facility_value(sim: np.ndarray, chosen: np.ndarray, mass: np.ndarray | None = None) -> float:
    m = np.ones(sim.shape[0]) if mass is None else np.asarray(mass, dtype=np.float64)
    return float((sim[np.asarray(chosen)].max(0) * m).sum())


def max_volume(x: np.ndarray, k: int) -> np.ndarray:
    """MaxInfo-style: each step adds the slice with the largest residual after projecting out the chosen ones."""
    n = x.shape[0]
    if n <= k:
        return np.arange(n)
    r = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    r = r - r.mean(0, keepdims=True)                     # centred: the shared anatomy direction does not win
    chosen: list[int] = []
    for _ in range(k):
        norms = (r * r).sum(1)
        norms[chosen] = -1
        i = int(np.argmax(norms))
        if norms[i] <= 1e-10:
            break
        chosen.append(i)
        q = r[i] / np.sqrt(norms[i])
        r = r - np.outer(r @ q, q)
    return _fill(chosen, n, k)


def dpp_map(x: np.ndarray, k: int, sigma: float | None = None) -> np.ndarray:
    """Greedy MAP inference of a DPP with an RBF kernel on L2-normalised features (fast greedy, Chen et al. 2018)."""
    n = x.shape[0]
    if n <= k:
        return np.arange(n)
    z = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    d2 = np.maximum(2 - 2 * z @ z.T, 0)
    sigma = sigma or float(np.sqrt(np.median(d2[np.triu_indices(n, 1)])) + 1e-8)
    L = np.exp(-d2 / (2 * sigma ** 2)) + 1e-6 * np.eye(n)
    cis = np.zeros((k, n))
    di2 = np.diag(L).copy()
    chosen: list[int] = []
    for t in range(k):
        di2_masked = di2.copy()
        di2_masked[chosen] = -np.inf
        j = int(np.argmax(di2_masked))
        if di2[j] <= 1e-12:
            break
        chosen.append(j)
        e = (L[j] - cis[:t].T @ cis[:t, j]) / np.sqrt(di2[j])
        cis[t] = e
        di2 = di2 - e * e
    return _fill(chosen, n, k)


def max_min(x: np.ndarray, k: int) -> np.ndarray:
    """DivPrune: start from the slice farthest (cosine) from the mean, then repeatedly the one farthest from the set."""
    n = x.shape[0]
    if n <= k:
        return np.arange(n)
    dist = 1 - cosine_sim(x, clip=False)
    z = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    mu = z.mean(0)
    chosen = [int(np.argmin(z @ mu))]
    dmin = dist[chosen[0]].copy()
    while len(chosen) < k:
        dmin[chosen] = -1
        i = int(np.argmax(dmin))
        chosen.append(i)
        dmin = np.minimum(dmin, dist[i])
    return np.sort(np.array(chosen, dtype=np.int64))


def kmeans_medoids(x: np.ndarray, k: int, pos_weight: float = 1.0, iters: int = 25, seed: int = 0) -> np.ndarray:
    """k-means (k-means++ init) on [L2-normalised features, pos_weight * z-position in [0, 1]]; per cluster the
    member nearest its centroid."""
    n = x.shape[0]
    if n <= k:
        return np.arange(n)
    z = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    f = np.concatenate([z, pos_weight * np.linspace(0, 1, n)[:, None]], axis=1)
    rng = np.random.default_rng(seed)
    centers = [f[rng.integers(n)]]
    for _ in range(1, k):
        d = np.min(((f[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
        centers.append(f[rng.choice(n, p=d / d.sum()) if d.sum() > 0 else rng.integers(n)])
    c = np.array(centers)
    for _ in range(iters):
        assign = np.argmin(((f[:, None, :] - c[None]) ** 2).sum(-1), axis=1)
        new = np.array([f[assign == j].mean(0) if (assign == j).any() else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    assign = np.argmin(((f[:, None, :] - c[None]) ** 2).sum(-1), axis=1)
    chosen = []
    for j in range(k):
        members = np.nonzero(assign == j)[0]
        if members.size:
            chosen.append(int(members[np.argmin(((f[members] - c[j]) ** 2).sum(-1))]))
    return _fill(sorted(set(chosen)), n, k)
