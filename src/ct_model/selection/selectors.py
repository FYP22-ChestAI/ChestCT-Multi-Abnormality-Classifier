"""Single-pass slice selectors (phase 3): one volume's inputs -> ``k`` sorted slice indices.

Inputs per volume (``VolumeInputs``): its slice count, the scout's outputs (emb (n, d), rel (n, C), and for a
transformer scout pi_attn (C, n)), and -- only for the non-deployable oracles -- the full-slice teacher attention.

    name               deployable  what it does
    uniform            yes         segment midpoints (uniform_k)
    random             yes         k slices at random (seeded per volume)
    facility           yes         plain facility location on scout embeddings (label-free; FLoC-style)
    maxinfo            yes         greedy max volume on scout embeddings (MaxInfo)
    dpp                yes         greedy DPP MAP, RBF kernel on scout embeddings
    divprune           yes         greedy max-min diversity on scout embeddings (DivPrune)
    cluster            yes         k-means on [scout embedding, z]; one slice per cluster (TAC-SUM style)
    pagerank_topk      yes         training-free PageRank on an undirected kNN graph, top k (measured negative result)
    pagerank_segment   yes         the same PageRank, best slice per equal segment
    relevance_fl       yes         V4: facility location, mass = sum_c w_c softmax_n(rel_c)  (no graph)
    lass_fl            yes         V1 / LASS stage 1: facility location, mass = sum_c w_c pi_c, pi_c = personalised
                                   PageRank on the label-aware graph (graph=directed) or the kNN graph (undirected)
    attn_fl            yes         V3-B stage 1: mass from PageRank on the scout's own attention graph (pi_attn)
    scout_strat        yes         the deployable analogue of oracle_strat: per equal segment, the slice with the
                                   highest scout relevance (max over labels of softmax_n(rel_c))
    oracle_top         no          top k of the teacher's full-slice attention (max over labels)
    oracle_strat       no          per equal segment, the slice the teacher attends most
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import coverage as COV
from . import graph as G
from .geometry import segments, uniform

DEPLOYABLE = ("uniform", "random", "facility", "maxinfo", "dpp", "divprune", "cluster", "pagerank_topk",
              "pagerank_segment", "relevance_fl", "lass_fl", "attn_fl", "scout_strat")
ORACLES = ("oracle_top", "oracle_strat")
NEEDS_SCOUT = ("facility", "maxinfo", "dpp", "divprune", "cluster", "pagerank_topk", "pagerank_segment",
               "relevance_fl", "lass_fl", "attn_fl", "scout_strat")


@dataclass
class VolumeInputs:
    n: int
    emb: np.ndarray | None = None          # (n, d) scout embeddings
    rel: np.ndarray | None = None          # (n, C) scout relevance logits
    pi_attn: np.ndarray | None = None      # (C, n) PageRank on the scout's attention graph (transformer scout)
    teacher_att: np.ndarray | None = None  # (C, n) full-slice teacher attention (oracles only)


def softmax_slices(rel: np.ndarray) -> np.ndarray:
    """(n, C) logits -> (C, n) distributions over slices."""
    z = rel.T - rel.T.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def label_weights(prevalence: np.ndarray | None, n_labels: int, mode: str = "prevalence") -> np.ndarray:
    if mode == "equal" or prevalence is None:
        return np.full(n_labels, 1.0 / n_labels)
    if mode != "prevalence":
        raise ValueError(f"label weights must be prevalence or equal, got {mode!r}")
    w = np.asarray(prevalence, dtype=np.float64)
    return w / w.sum()


def lass_mass(v: VolumeInputs, weights: np.ndarray, graph: str = "directed", knn: int = 10, alpha: float = 0.85) -> np.ndarray:
    """Per-slice mass m_j = sum_c w_c pi_c(j) for the facility-location objective."""
    tele = softmax_slices(v.rel)                                          # (C, n)
    if graph == "directed":
        pi = G.personalized_pagerank(G.relevance_graph(v.emb, tele * v.n, knn), tele, alpha)
    elif graph == "undirected":
        pi = G.personalized_pagerank(G.knn_graph(v.emb, knn), tele, alpha)
    elif graph == "attention":
        pi = v.pi_attn
    else:
        raise ValueError(f"graph must be directed, undirected or attention, got {graph!r}")
    return weights @ pi


def select(name: str, v: VolumeInputs, k: int, *, prevalence: np.ndarray | None = None, weights: str = "prevalence",
           graph: str = "directed", knn: int = 10, alpha: float = 0.85, seed: int = 0) -> np.ndarray:
    n = v.n
    if n <= k:
        return np.arange(n)
    if name == "uniform":
        return uniform(n, k)
    if name == "random":
        return np.sort(np.random.default_rng(seed).choice(n, size=k, replace=False))
    if name in ORACLES:
        if v.teacher_att is None:
            raise ValueError(f"{name} needs the teacher attention")
        s = v.teacher_att.max(0)
        if name == "oracle_top":
            return np.sort(np.argsort(-s, kind="stable")[:k])
        lo, hi = segments(n, k)
        return np.array([lo_ + int(np.argmax(s[lo_:hi_])) for lo_, hi_ in zip(lo, hi)])
    if name in NEEDS_SCOUT and v.emb is None:
        raise ValueError(f"{name} needs the scout outputs")
    if name == "scout_strat":
        s = softmax_slices(v.rel).max(0)
        lo, hi = segments(n, k)
        return np.array([lo_ + int(np.argmax(s[lo_:hi_])) for lo_, hi_ in zip(lo, hi)])
    if name == "facility":
        return COV.facility_location(COV.cosine_sim(v.emb), k)
    if name == "maxinfo":
        return COV.max_volume(v.emb, k)
    if name == "dpp":
        return COV.dpp_map(v.emb, k)
    if name == "divprune":
        return COV.max_min(v.emb, k)
    if name == "cluster":
        return COV.kmeans_medoids(v.emb, k, seed=seed)
    if name in ("pagerank_topk", "pagerank_segment"):
        pr = G.pagerank(G.knn_graph(v.emb, knn), alpha)
        if name == "pagerank_topk":
            return np.sort(np.argsort(-pr, kind="stable")[:k])
        lo, hi = segments(n, k)
        return np.array([lo_ + int(np.argmax(pr[lo_:hi_])) for lo_, hi_ in zip(lo, hi)])
    C = v.rel.shape[1]
    w = label_weights(prevalence, C, weights)
    if name == "relevance_fl":
        mass = w @ softmax_slices(v.rel)
    elif name == "lass_fl":
        mass = lass_mass(v, w, graph, knn, alpha)
    elif name == "attn_fl":
        if v.pi_attn is None:
            raise ValueError("attn_fl needs a transformer scout's pi_attn")
        mass = w @ v.pi_attn
    else:
        raise ValueError(f"unknown selector {name!r}")
    return COV.facility_location(COV.cosine_sim(v.emb), k, mass=mass * n)
