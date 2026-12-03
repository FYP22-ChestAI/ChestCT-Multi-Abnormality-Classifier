"""Slice graphs and PageRank (phase 3, stage 1).

* ``knn_graph``            undirected cosine kNN graph -- the training-free baseline. Its PageRank tracks node
                           degree (how typical a slice is): measured max/min ratio 1.8, lost to uniform.
* ``relevance_graph``      LASS: directed, label-aware. Slice i links to its kNN neighbours j with weight
                           sim(i, j) * r_c(j), so votes flow toward slices the scout finds relevant for label c.
* ``personalized_pagerank`` pi_c = (1 - alpha) t_c + alpha W_c^T pi_c, with one teleport vector t_c per label
                           (the scout's relevance r_c), batched over labels.
* ``attention_graph``      V3-B (Zero-TPrune): the graph is a learned attention matrix A (row-stochastic), and the
                           score follows s = A^T s with the same personalised teleport.
"""
from __future__ import annotations

import numpy as np

from .coverage import cosine_sim


def knn_mask(sim: np.ndarray, k: int) -> np.ndarray:
    """(n, n) bool: j among the k most similar slices of i (never i itself)."""
    n = sim.shape[0]
    k = min(k, n - 1)
    s = sim.copy()
    np.fill_diagonal(s, -np.inf)
    nn = np.argpartition(-s, kth=k - 1, axis=1)[:, :k] if k > 0 else np.zeros((n, 0), dtype=int)
    mask = np.zeros((n, n), dtype=bool)
    mask[np.repeat(np.arange(n), nn.shape[1]), nn.ravel()] = True
    return mask


def _row_normalise(w: np.ndarray) -> np.ndarray:
    s = w.sum(-1, keepdims=True)
    n = w.shape[-1]
    return np.where(s > 0, w / np.maximum(s, 1e-12), 1.0 / n)   # dangling rows teleport uniformly


def knn_graph(x: np.ndarray, k: int = 10) -> np.ndarray:
    """Row-stochastic undirected (symmetrised) cosine kNN graph."""
    sim = cosine_sim(x)
    m = knn_mask(sim, k)
    m = m | m.T
    return _row_normalise(np.where(m, sim, 0.0))


def relevance_graph(x: np.ndarray, relevance: np.ndarray, k: int = 10) -> np.ndarray:
    """(C, n, n) row-stochastic directed graphs: edge i -> j = sim(i, j) * relevance[c, j] on i's kNN."""
    sim = cosine_sim(x)
    w = np.where(knn_mask(sim, k), sim, 0.0)[None] * np.asarray(relevance, dtype=np.float64)[:, None, :]
    return _row_normalise(w)


def personalized_pagerank(graph: np.ndarray, teleport: np.ndarray, alpha: float = 0.85, iters: int = 50,
                          tol: float = 1e-9) -> np.ndarray:
    """``graph`` (n, n) or (C, n, n) row-stochastic; ``teleport`` (C, n) non-negative -> (C, n), each row sums to 1."""
    t = np.asarray(teleport, dtype=np.float64)
    t = t / np.maximum(t.sum(-1, keepdims=True), 1e-12)
    g = graph if graph.ndim == 3 else graph[None]
    pi = t.copy()
    for _ in range(iters):
        nxt = (1 - alpha) * t + alpha * np.einsum("cij,ci->cj", g, pi) if g.shape[0] > 1 \
            else (1 - alpha) * t + alpha * pi @ g[0]
        if np.abs(nxt - pi).max() < tol:
            pi = nxt
            break
        pi = nxt
    return pi / pi.sum(-1, keepdims=True)


def pagerank(graph: np.ndarray, alpha: float = 0.85, iters: int = 100) -> np.ndarray:
    """Plain PageRank (uniform teleport) -> (n,)."""
    n = graph.shape[0]
    return personalized_pagerank(graph, np.ones((1, n)), alpha, iters)[0]


def attention_graph(attn: np.ndarray) -> np.ndarray:
    """A learned (n, n) attention matrix (rows = queries) -> row-stochastic graph with the self loop removed."""
    a = np.asarray(attn, dtype=np.float64).copy()
    np.fill_diagonal(a, 0.0)
    return _row_normalise(a)
