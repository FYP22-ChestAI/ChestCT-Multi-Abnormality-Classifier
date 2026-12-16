"""RAD-ChestCT .npz loader: axis reversal into our (Z, Y, X) RAS+ convention."""
import numpy as np

from ct_preprocessing.loaders import detect_format, load_volume


def test_rad_npz_is_detected_and_every_axis_reversed(tmp_path):
    raw = np.arange(4 * 5 * 6, dtype=np.int16).reshape(4, 5, 6) - 60
    path = tmp_path / "val00001.npz"
    np.savez_compressed(path, ct=raw)

    assert detect_format(path) == "rad_npz"
    vol = load_volume(path)
    assert vol.hu.shape == raw.shape
    assert vol.spacing == (0.8, 0.8, 0.8)
    assert vol.orientation == "RAS+"
    # file: (sup->inf, ant->post, right->left); ours: (inf->sup, post->ant, left->right)
    assert vol.hu[0, 0, 0] == raw[-1, -1, -1]
    np.testing.assert_array_equal(vol.hu, raw[::-1, ::-1, ::-1].astype(np.float32))
    assert vol.meta["volume_id"] == "val00001"
    assert vol.meta["format"] == "rad_npz"
