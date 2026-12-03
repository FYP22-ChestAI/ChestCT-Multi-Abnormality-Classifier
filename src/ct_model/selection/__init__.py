"""Phase 3: trained, label-aware slice selection (LASS) and its baselines.

Every selector writes a selection file (selection_file) -- the slices of every volume it would encode -- and the
normal trainer retrains the MIL heads on those bags (SliceSampler mode "selected"). See scripts/model/phase3.py and
docs/model/architecture.md ("Phase 3").

    geometry      segments, cells, D'Hondt budget split
    coverage      facility location, MaxInfo, DPP, DivPrune, k-means medoids
    graph         kNN / label-aware graphs, personalised PageRank, attention graph
    selectors     single-pass selectors (baselines, V1 / V4 / V3-B stage 1, oracles)
    scout_cache   64 px uint8 slices;  scout  the slice scout network (training, export, measured cost)
    teacher       full-slice per-label attention targets (cross-fitted on train)
    two_stage     pass-1 heads, early exit, acquisition network, K2 allocation (V2, V3, V6)
    endtoend      V5: scout fine-tuned through a differentiable top-k
    compare       the VAL comparison table
"""
