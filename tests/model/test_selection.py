"""Phase 3 slice selection: selection files, the samplers, geometry, objectives, graphs, selectors, two-stage
allocation, the scout, the differentiable top-k, and heads trained end to end on a selection file."""
import importlib.util
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")

from ct_model.data.slices import SliceSampler
from ct_model.selection import coverage as COV
from ct_model.selection import graph as G
from ct_model.selection.geometry import add_by_mass, cell_mass, cells, dhondt, segments, uniform
from ct_model.selection.selection_file import build_selection, load_selection, save_selection
from ct_model.selection.selectors import DEPLOYABLE, ORACLES, VolumeInputs, select
from ct_model.training.config import parse_experiment

REPO = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------ selection file + sampler
def _sel(tmp_path, chosen, ns, name="s.npz", meta=None):
    return save_selection(build_selection(chosen, ns, meta or {"selector": "t", "k": 3}), tmp_path / name)


def test_selection_file_round_trip_and_sampler(tmp_path):
    path = _sel(tmp_path, {"a": [5, 1, 1, 9], "b": [0, 2]}, {"a": 10, "b": 3})
    sel = load_selection(path)
    assert list(sel.indices("a")) == [1, 5, 9] and list(sel.indices("b")) == [0, 2]
    assert list(sel.counts()) == [3, 2] and sel.meta["selector"] == "t"
    s = SliceSampler(mode="selected", selection=str(path))
    assert s.deterministic and list(s(10, volume_id="a")) == [1, 5, 9]
    j = SliceSampler(mode="selected", selection=str(path), jitter=1)
    assert not j.deterministic
    for seed in range(20):
        idx = j(10, np.random.default_rng(seed), volume_id="a")
        assert idx.min() >= 0 and idx.max() <= 9 and np.all(np.diff(idx) > 0)
    with pytest.raises(ValueError, match="volume_id"):
        s(10)
    with pytest.raises(KeyError):
        s(10, volume_id="zzz")
    with pytest.raises(ValueError, match="outside"):
        s(4, volume_id="a")       # the file says 10 slices; a 4-slice volume is a mismatch
    with pytest.raises(ValueError):
        build_selection({"a": [10]}, {"a": 10})


def test_eval_sampler_must_be_deterministic_and_hash_rules(tmp_path):
    from ct_model.training.records import config_hash

    raw = yaml.safe_load((REPO / "configs/model/experiments/abmil_dale2s.yaml").read_text())
    base = parse_experiment(raw)
    h0 = config_hash(base, "store", "sha")
    explicit = parse_experiment({**raw, "data": {**raw.get("data", {}), "eval_slice_sampler": {"mode": "all"}}})
    assert config_hash(explicit, "store", "sha") == h0     # the default keeps old hashes
    with pytest.raises(ValueError, match="deterministic"):
        parse_experiment({**raw, "data": {**raw.get("data", {}), "eval_slice_sampler": {"mode": "random_k", "k": 4}}})
    p1 = _sel(tmp_path, {"a": [1, 2]}, {"a": 5}, "x.npz")
    cfg = parse_experiment({**raw, "data": {**raw.get("data", {}), "eval_slice_sampler": {"mode": "selected", "selection": str(p1)}}})
    h1 = config_hash(cfg, "store", "sha")
    _sel(tmp_path, {"a": [1, 3]}, {"a": 5}, "x.npz")       # same path, other content -> other run
    assert h1 != h0 and config_hash(cfg, "store", "sha") != h1


# ------------------------------------------------------------------ geometry
def test_cells_tile_and_two_stage_allocation():
    n = 50
    chosen = np.array([3, 20, 21, 44])
    lo, hi = cells(chosen, n)
    assert lo[0] == 0 and hi[-1] == n and np.all(lo[1:] == hi[:-1])
    for c, a, b in zip(np.sort(chosen), lo, hi):
        assert a <= c < b
    w = np.ones((2, n)) / n
    assert np.allclose(cell_mass(w, lo, hi).sum(1), 1)
    assert list(dhondt([0.7, 0.3], 5, [10, 10])) == [4, 1]
    assert list(dhondt([1.0, 0.0], 5, [2, 10])) == [2, 3]       # capacity caps a cell
    out = add_by_mass(chosen, n, np.array([0.0, 0.0, 0.0, 1.0]), 4)
    assert len(out) == 8 and set(chosen) <= set(out) and (out[np.isin(out, chosen, invert=True)] > 21).all()
    lo, hi = segments(10, 3)
    assert lo[0] == 0 and hi[-1] == 10 and list(uniform(100, 4)) == list(SliceSampler("uniform_k", k=4)(100))


# ------------------------------------------------------------------ objectives
def test_facility_location_greedy_bound_and_mass():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(12, 5))
    sim = COV.cosine_sim(x)
    k = 3
    g = COV.facility_location(sim, k)
    best = max(COV.facility_value(sim, list(s)) for s in itertools.combinations(range(12), k))
    assert COV.facility_value(sim, g) >= (1 - 1 / np.e) * best - 1e-9
    mass = np.zeros(12)
    mass[7] = 1.0
    assert 7 in COV.facility_location(sim, 1, mass=mass)       # all the mass on slice 7: pick it


@pytest.mark.parametrize("fn", [COV.max_volume, COV.dpp_map, COV.max_min, COV.kmeans_medoids])
def test_diversity_selectors_return_k_distinct(fn):
    x = np.random.default_rng(1).normal(size=(40, 8))
    out = fn(x, 7)
    assert len(out) == 7 and len(set(out)) == 7 and out.min() >= 0 and out.max() < 40 and np.all(np.diff(out) > 0)
    assert list(fn(x[:5], 7)) == list(range(5))


# ------------------------------------------------------------------ graphs
def test_personalized_pagerank_follows_relevance():
    rng = np.random.default_rng(2)
    n = 30
    x = np.cumsum(rng.normal(size=(n, 6)), 0)           # smooth along z, like CT
    rel = np.full((2, n), 1e-3)
    rel[0, 5] = rel[1, 25] = 1.0
    pi = G.personalized_pagerank(G.relevance_graph(x, rel * n, 5), rel)
    assert pi.shape == (2, n) and np.allclose(pi.sum(1), 1)
    assert np.argmax(pi[0]) == 5 and np.argmax(pi[1]) == 25
    pr = G.pagerank(G.knn_graph(x, 5))
    assert np.isclose(pr.sum(), 1) and (pr > 0).all()
    a = rng.random((n, n))
    ga = G.attention_graph(a)
    assert np.allclose(ga.sum(1), 1) and np.allclose(np.diag(ga), 0)


@pytest.mark.parametrize("name", DEPLOYABLE + ORACLES)
def test_every_selector_returns_k_sorted_unique(name):
    rng = np.random.default_rng(3)
    n, C, k = 60, 4, 9
    v = VolumeInputs(n=n, emb=np.cumsum(rng.normal(size=(n, 8)), 0), rel=rng.normal(size=(n, C)),
                     pi_attn=rng.dirichlet(np.ones(n), C), teacher_att=rng.dirichlet(np.ones(n), C))
    out = select(name, v, k, prevalence=np.array([0.1, 0.2, 0.3, 0.4]))
    assert len(out) == k and np.all(np.diff(out) > 0) and out.min() >= 0 and out.max() < n
    assert len(select(name, VolumeInputs(n=5, emb=v.emb[:5], rel=v.rel[:5], pi_attn=v.pi_attn[:, :5],
                                         teacher_att=v.teacher_att[:, :5]), k)) == 5


def test_scout_strat_mirrors_oracle_strat():
    rng = np.random.default_rng(5)
    n, C, k = 40, 3, 5
    rel = rng.normal(size=(n, C))
    from ct_model.selection.selectors import softmax_slices
    att = softmax_slices(rel)                              # the scout's attention used as the "teacher"
    a = select("scout_strat", VolumeInputs(n=n, emb=rng.normal(size=(n, 4)), rel=rel), k)
    b = select("oracle_strat", VolumeInputs(n=n, teacher_att=att), k)
    assert list(a) == list(b)
    lo, hi = segments(n, k)
    assert all(l <= i < h for i, l, h in zip(a, lo, hi))   # one slice per segment


def test_lass_mass_puts_slices_where_labels_are_relevant():
    rng = np.random.default_rng(4)
    n = 80
    x = np.cumsum(rng.normal(size=(n, 6)), 0)
    rel = np.full((n, 2), -6.0)
    rel[60:64, 0] = 4.0                                   # label 0 lives in slices 60-63
    out = select("lass_fl", VolumeInputs(n=n, emb=x, rel=rel), 4, prevalence=np.array([0.9, 0.1]))
    assert any(60 <= i < 64 for i in out)
    with pytest.raises(ValueError, match="teacher"):
        select("oracle_top", VolumeInputs(n=n), 4)


# ------------------------------------------------------------------ two-stage
def test_stage_two_exit_and_policies():
    from ct_model.selection.two_stage import StageOneBags, choose_gate, exit_mask, stage_two

    s1 = StageOneBags({"val": [np.array([10, 30, 50]), np.array([5, 15])]})
    probs = np.array([[0.5, 0.5], [0.001, 0.999]])
    ex = exit_mask(probs, np.array([0.5, 0.5]), 3.0)
    assert list(ex) == [False, True]
    q = [np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]), np.ones((2, 2)) / 2]
    out = stage_two(s1, "val", [60, 20], 4, probs, q, ex, "learned")
    assert len(out[0]) == 7 and (np.setdiff1d(out[0], [10, 30, 50]) >= 41).all()
    assert list(out[1]) == [5, 15]                       # exited: pass-1 slices only
    out_u = stage_two(s1, "val", [60, 20], 4, probs, None, np.zeros(2, bool), "uniform")
    assert [len(o) for o in out_u] == [7, 6]
    y = np.array([[0, 1], [1, 0], [0, 0], [1, 1]], float)
    p1 = np.array([[0.01, 0.99], [0.99, 0.01], [0.5, 0.4], [0.9, 0.9]])
    (d, m), table = choose_gate(p1, np.array([0.5, 0.5]), p1, y, agree=0.99, deltas=(1.0, 3.0), max_uncertain=(0, 1),
                                min_exited=1)
    assert np.isfinite(d) and table[f"{d}/{m}"]["agreement"] >= 0.99 and table[f"{d}/{m}"]["exit_rate"] > 0
    assert list(exit_mask(p1, np.array([0.5, 0.5]), 1.0, 1)) == [True, True, False, True]   # row 3: both labels near 0.5


# ------------------------------------------------------------------ scout + V5
@pytest.mark.parametrize("context", ["conv", "transformer"])
def test_scout_shapes_loss_and_flops(context):
    from ct_model.selection.scout import ScoutNet, scout_flops, scout_loss

    net = ScoutNet(3, width=4, context=context, target_dim=16)
    x = torch.randint(0, 255, (11, 64, 64), dtype=torch.uint8)
    out = net(x, need_attention=True)
    assert out["rel"].shape == (11, 3) and out["emb"].shape == (11, 128) and out["proj"].shape == (11, 16)
    assert (out["attn"] is not None) == (context == "transformer")
    if context == "transformer":
        assert out["attn"].shape == (11, 11)
    t = torch.softmax(torch.randn(3, 11), 1)
    loss, parts = scout_loss(out, t, torch.randn(11, 16), 0.5)
    loss.backward()
    assert np.isfinite(float(loss)) and set(parts) == {"kl", "cos"}
    assert 0 < scout_flops(net, 20, 64, "cpu") < 119.3e9      # far below one encoder slice


def test_scout_local_kl_targets_the_peak_inside_each_stratum():
    from ct_model.selection.scout import local_kl, scout_loss

    n, c = 32, 2
    t = torch.full((c, n), 1e-3)
    t[:, 5] = t[:, 21] = 1.0                                   # one peak in each half
    t = t / t.sum(1, keepdim=True)
    right = torch.full((n, c), -5.0)
    right[5] = right[21] = 5.0
    wrong = torch.full((n, c), -5.0)
    wrong[9] = wrong[25] = 5.0                                  # same halves, wrong slice
    assert float(local_kl(right, t, (2,))) < 0.05 < float(local_kl(wrong, t, (2,)))
    out = {"rel": wrong.clone().requires_grad_(True), "proj": torch.zeros(n, 4)}
    base, parts0 = scout_loss(out, t, None, 0.0)
    with_local, parts = scout_loss(out, t, None, 0.0, local_weight=1.0, strata=(2, 4))
    assert set(parts0) == {"kl"} and set(parts) == {"kl", "local"}
    assert float(with_local) > float(base)
    with_local.backward()
    assert out["rel"].grad is not None


def test_relaxed_topk_is_a_soft_k_hot():
    from ct_model.selection.endtoend import relaxed_topk

    s = torch.tensor([5.0, 4.0, 0.0, -1.0, 3.0], requires_grad=True)
    m = relaxed_topk(s, 2, tau=0.1, noise=False)
    assert abs(float(m.sum()) - 2) < 1e-3 and set(torch.topk(m, 2).indices.tolist()) == {0, 1}
    m.sum().backward()
    assert s.grad is not None


def test_scout_cache_window_and_size():
    from ct_model.selection.scout_cache import to_scout

    hu = torch.full((2, 224, 224), -2000, dtype=torch.int16)
    hu[1] = 2000
    out = to_scout(hu, 64)
    assert out.shape == (2, 64, 64) and out.dtype == torch.uint8 and int(out[0].max()) == 0 and int(out[1].min()) == 255


# ------------------------------------------------------------------ heads trained on a selection file, end to end
def _call(monkeypatch, name, *args):
    spec = importlib.util.spec_from_file_location(f"model_script_{name}", REPO / "scripts" / "model" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, "argv", [f"{name}.py", *map(str, args)])
    return mod.main()


def test_heads_on_a_selection_file_train_and_evaluate(mil_project, monkeypatch, tmp_path):
    from ct_model.config import load_encoder_config  # noqa: F401  (fixture side effects only)

    exp = yaml.safe_load(Path(mil_project["exp"]).read_text())
    man = pd.read_csv(Path(exp["data_config"]).parent / "data" / "runs" / "ctrate" / "synth" / "manifest.csv")
    planted = mil_project["planted"]
    chosen, ns = {}, {}
    for r in man.itertuples():
        pid = r.patient_id
        idx = {0, r.n_slices - 1}
        for c in range(3):
            idx |= planted.get((pid, c), set())
        chosen[r.volume_id], ns[r.volume_id] = sorted(idx), r.n_slices
    sel = _sel(tmp_path, chosen, ns, "oracle.npz", {"selector": "planted", "k": 3})
    exp["data"]["train_slice_sampler"] = {"mode": "selected", "selection": str(sel), "jitter": 1}
    exp["data"]["eval_slice_sampler"] = {"mode": "selected", "selection": str(sel)}
    exp["name"] = "synth_selected"
    path = tmp_path / "synth_selected.yaml"
    path.write_text(yaml.safe_dump(exp))
    assert _call(monkeypatch, "train_mil", "--experiment", path) == 0
    (run,) = list((Path(exp["output_dir"]) / "synth_selected").glob("*/seed0"))
    assert json.loads((run / "val_metrics.json").read_text())["macro_auroc"] > 0.9
    assert _call(monkeypatch, "evaluate_mil", "--experiment-dir", run, "--no-clinical") == 0
    preds = pd.read_csv(next(run.glob("eval/*/predictions.csv")))
    assert len(preds) == (man.split == "test").sum()


# ------------------------------------------------------------------ warm start (re-fitting the selector on a new dataset)
def test_train_heads_continues_from_given_weights():
    from ct_model.selection.heads import forward_bags, train_heads
    from ct_model.training import metrics as M

    cfg = parse_experiment({"name": "warm", "aggregator": {"type": "abmil", "hidden_dim": 8},
                            "optim": {"max_epochs": 3, "warmup_epochs": 0, "batch_size": 8, "lr": 1e-2}})
    rng = np.random.default_rng(0)
    y = (np.arange(48)[:, None] // np.array([1, 2]) % 2).astype(np.float32)
    bags = [(rng.normal(size=(5, 6)) + np.r_[3 * y[i], np.zeros(4)]).astype(np.float32) for i in range(48)]
    y[:4, 1] = np.nan                                                    # unknown labels stay masked
    fit = lambda **k: train_heads(cfg, 2, ["a", "b"], lambda i, ep, r: bags[i], y, bags, y, bags, seed=0, device="cpu", **k)  # noqa: E731
    start = {k: v.clone() for k, v in fit(epochs=1).state_dict().items()}
    log = []
    same = fit(init=start, lr=1e-12, log=log.append)                     # no real step: the start weights must come back
    assert "epoch  0" in log[0] and len(log) == 4
    for k, v in same.state_dict().items():
        assert torch.allclose(v, start[k], atol=1e-6), k
    moved = fit(init=start)
    assert torch.equal(moved.feature_norm.state_dict()[next(iter(moved.feature_norm.state_dict()))],
                       same.feature_norm.state_dict()[next(iter(same.feature_norm.state_dict()))])     # FeatureNorm is never re-fitted
    auc = lambda m: M.summary(y, forward_bags(m, bags, "cpu")[0])["macro_auroc"]  # noqa: E731
    assert auc(moved) >= auc(same)                                       # the start weights count as epoch 0


def test_scout_warm_start_keeps_the_start_weights_when_training_does_not_help(tmp_path):
    from types import SimpleNamespace

    from ct_model.selection.scout import ScoutNet, load_scout, train_scout

    rng = np.random.default_rng(0)
    ids = ["v0", "v1", "v2"]
    vols = {v: rng.integers(0, 255, (9, 64, 64), dtype=np.uint8) for v in ids}
    bags = {v: rng.normal(size=(9, 1024)).astype(np.float32) for v in ids}
    start = ScoutNet(2, width=16, context="conv").eval()
    init = {k: v.clone() for k, v in start.state_dict().items()}
    with torch.no_grad():                                               # the target is the start scout's own output: KL 0
        att = {v: torch.softmax(start(torch.from_numpy(vols[v]))["rel"].T, 1).numpy() for v in ids}
    cache, teacher = SimpleNamespace(volume=vols.__getitem__), SimpleNamespace(attention=att.__getitem__)
    train_scout(cache, cache, teacher, teacher, ids, ids, bags.__getitem__, SimpleNamespace(mean=torch.zeros(1024), std=torch.ones(1024)), 2, tmp_path, "cpu",
                epochs=2, lr=1e-2, init=init)                            # nothing can beat the start weights
    got = load_scout(tmp_path / "scout.pt", "cpu").state_dict()
    assert torch.load(tmp_path / "scout.pt", weights_only=True)["epoch"] == 0
    assert all(torch.allclose(got[k], init[k]) for k in init if got[k].is_floating_point())
