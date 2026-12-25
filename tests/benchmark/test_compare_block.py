"""compare_block.py: the patch version of a mask and the mean of the worst 1% of patches."""

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("compare_block", ROOT / "benchmark/compare_block.py")
cb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cb)


def test_patch_mask_needs_more_than_half_of_a_patch():
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[:2, :2] = 1  # one whole patch of 2 x 2
    mask[2:4, :1] = 1  # exactly half of the patch below
    mask[4:6, :2] = [[1, 1], [1, 0]]  # three quarters
    want = np.zeros((4, 4), dtype=bool)
    want[0, 0] = want[2, 0] = True
    assert np.array_equal(cb.patch_mask(mask, 4), want)


def test_patch_mask_when_the_sizes_do_not_divide():
    assert cb.patch_mask(np.ones((256, 256)), 48).all() and not cb.patch_mask(np.zeros((256, 256)), 48).any()


def test_top_mean_is_the_mean_of_the_23_largest():
    x = np.random.default_rng(0).permutation(2304).reshape(1, 48, 48)
    assert cb.top_mean(x)[0] == np.arange(2304 - 23, 2304).mean()
