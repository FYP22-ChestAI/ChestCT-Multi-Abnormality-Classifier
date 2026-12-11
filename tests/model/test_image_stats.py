"""Training-free slice features (phase 3): fixed image statistics of the 64 px thumbnails."""
import numpy as np
import pytest

from ct_model.selection import image_stats as IS
from ct_model.selection.scout_cache import HU_HI, HU_LO
from ct_model.selection.selectors import VolumeInputs, select


def _u8(hu):
    return np.round((np.clip(hu, HU_LO, HU_HI) - HU_LO) / (HU_HI - HU_LO) * 255).astype(np.uint8)


def _volume(n=40, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(n, 64, 64), dtype=np.uint8)


@pytest.mark.parametrize("kind", IS.FEATURES)
def test_features_shape_and_norm(kind):
    f = IS.features(_volume(), kind)
    assert f.shape == (40, IS.FEATURE_DIMS[kind])
    assert np.allclose(np.linalg.norm(f, axis=1), 1, atol=1e-5)


def test_stats_lung_area_and_entropy():
    s = np.full((2, 64, 64), _u8(np.float32(40)))          # soft tissue only
    s[1, :32] = _u8(np.float32(-800))                       # top half aerated lung
    st = IS.slice_stats(s)
    lung, ent = st[:, IS.STAT_NAMES.index("lung_area")], st[:, IS.STAT_NAMES.index("entropy")]
    assert lung[0] == 0 and lung[1] == pytest.approx(0.5)
    assert ent[0] == 0 and ent[1] == pytest.approx(1.0)     # two equal bins = 1 bit


def test_histogram_sums_to_one():
    h = IS._histogram(_volume(5), IS.HIST_BINS)
    assert h.shape == (5, IS.HIST_BINS) and np.allclose(h.sum(1), 1)


@pytest.mark.parametrize("sel", ["facility", "dpp", "divprune", "pagerank_topk", "pagerank_segment"])
def test_selectors_run_on_image_features(sel):
    e = IS.features(_volume(60), "all")
    idx = select(sel, VolumeInputs(n=60, emb=e), 8)
    assert len(idx) == 8 and len(set(idx.tolist())) == 8 and idx.min() >= 0 and idx.max() < 60


def test_selection_gflops_small_against_encoder():
    g = IS.selection_gflops(226, 16, "all", "facility")
    assert 0 < g < 119.3                                     # cheaper than encoding one slice
