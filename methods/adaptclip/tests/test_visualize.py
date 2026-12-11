"""Example pictures (visualize.py): the hook keeps exactly what the engine scored; the grid has the right layout."""

from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from adaptclip_repro import visualize as vz


def fake_batch(n=3, size=32):
    gen = torch.Generator().manual_seed(0)
    mask = torch.zeros(n, 1, size, size)
    mask[1, 0, 8:16, 8:20] = 1.0
    items = {"img_path": [f"c/test/{i}.png" for i in range(n)], "cls_name": ["c"] * n,
             "anomaly": torch.tensor([0, 1, 1]), "img_mask": mask}
    settings = [SimpleNamespace(shots=0, seed=10), SimpleNamespace(shots=1, seed=10)]
    outputs = [(torch.rand(n, size, size, generator=gen), torch.rand(n, generator=gen)) for _ in settings]
    return items, outputs, settings


def test_hook_keeps_masks_maps_and_scores(tmp_path):
    items, outputs, settings = fake_batch()
    store = {}
    vz.capture_hook(store)(items, outputs, settings)
    vz.save_capture(store, tmp_path / "cap.npz")
    c = np.load(tmp_path / "cap.npz")
    assert list(c["settings"]) == ["0shot", "1shot"] and list(c["anomaly"]) == [0, 1, 1]
    assert c["masks"][1].sum() == 8 * 12 and c["masks"][0].sum() == 0
    np.testing.assert_allclose(c["maps_1shot"][2], outputs[1][0][2].numpy(), atol=1e-3)  # stored as float16
    np.testing.assert_allclose(c["scores_0shot"], outputs[0][1].numpy(), rtol=1e-6)


def test_compose_grid_layout_and_fixed_scale(tmp_path):
    items, outputs, settings = fake_batch()
    root = tmp_path / "data"
    for p in items["img_path"]:
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((40, 60, 3), 128, np.uint8)).save(root / p)
    caps = {}
    for name in ("authors", "ours"):
        store = {}
        vz.capture_hook(store)(items, outputs, settings)
        vz.save_capture(store, tmp_path / f"{name}.npz")
        caps[name] = tmp_path / f"{name}.npz"
    rows = vz.compose(root, caps, tmp_path / "grid.png", paths=["c/test/1.png", "c/test/0.png"])
    assert rows == ["c/test/1.png", "c/test/0.png"]
    grid = np.asarray(Image.open(tmp_path / "grid.png"))
    assert grid.shape == (vz.HEADER + 2 * vz.TILE, 6 * vz.TILE, 3)  # input, true defect, 2 checkpoints x 2 settings
    # fixed scale: a map of zeros is blue and a map of ones is red, whatever the rest of the image
    grey = np.full((4, 4, 3), 128, np.uint8)
    assert vz.heat(grey, np.zeros((4, 4)))[0, 0, 2] > vz.heat(grey, np.zeros((4, 4)))[0, 0, 0]
    assert vz.heat(grey, np.ones((4, 4)))[0, 0, 0] > vz.heat(grey, np.ones((4, 4)))[0, 0, 2]
