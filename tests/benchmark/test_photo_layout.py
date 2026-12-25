"""matched_view: with every patch matched to itself in view r, the rebuilt picture is the photo rotated like view r."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("photo_layout", ROOT / "thesis/data/photo_layout.py")
lay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lay)


@pytest.mark.parametrize("view", [0, 1, 2, 3])
def test_identity_match_gives_the_rotated_photo(view):
    ref = np.random.default_rng(0).random((12, 12, 3)).astype(np.float32)
    best = np.arange(16).reshape(4, 4) + view * 16
    assert np.array_equal(lay.matched_view(ref, best), np.rot90(ref, view, axes=(0, 1)))


def test_rotation_direction_is_the_models():
    torch = pytest.importorskip("torch")
    a = np.arange(9).reshape(3, 3)
    for r in range(4):
        assert np.array_equal(np.rot90(a, r, axes=(0, 1)), torch.rot90(torch.as_tensor(a), r, dims=(0, 1)).numpy())


def test_overlay_keeps_the_photo_where_the_map_is_zero():
    rgb = np.full((4, 4, 3), 0.5, dtype=np.float32)
    out = lay.overlay(rgb, np.zeros((4, 4)), (0.8, 0.1, 0.1))
    assert np.allclose(out, 0.35 + 0.65 * 0.5)


def test_rarity_marks_the_share_of_normal_pixels():
    import sys

    sys.path.insert(0, str(ROOT / "thesis/data"))
    pytest.importorskip("sklearn")
    import make_photo_figures as mp

    normal = np.arange(10000, dtype=np.float32)  # share of normal pixels >= v is 1 - v / 10000
    got = mp.rarity(np.array([0.0, 9000.0, 9900.0, 9990.0, 20000.0], dtype=np.float32), normal)
    assert np.allclose(got, [0.0, 0.0, 0.5, 1.0, 1.0], atol=1e-6)
