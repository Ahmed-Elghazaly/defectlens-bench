"""Phase 6 A1 (feature cache, patch 0005): training from cached encoder outputs sees exactly what live training sees.

Checked on the Mac with small fake images and a deterministic stand-in encoder (the real ViT-L runs on Kaggle,
where `feature_cache check` compares cached and live features):
- the cache loads images exactly as upstream Dataset does (queries and references, colour and grey);
- what FeatureCache returns equals the encoder's output for those images, in encode_image's structure;
- patch 0005 returns the reference actually drawn, and changes neither data order nor reference choices;
- the cached feature block of train.py gives the same tensors as the live block on a real DataLoader batch;
- wrong settings, unknown images and half-written caches are refused.
"""

import importlib.util
import json
import random
import sys

import numpy as np
import pytest
import torch
from einops import rearrange
from PIL import Image
from torch.utils.data import DataLoader

from adaptclip_repro import feature_cache as fc
from adaptclip_repro import runner

UPSTREAM_PACKAGES = ("adaptcliplib", "dataset", "tools", "metrics")
SIZE, LAYERS, DIM = 56, 4, 6  # small images; 4 layers like features_list 6/12/18/24
SETTINGS = {"model_name": "stub", "image_size": SIZE, "features_list": [6, 12, 18, 24], "dpam_layer": 20}


@pytest.fixture()
def up(patched_dir, monkeypatch):
    """Patched upstream `dataset` and `tools` modules (removed again after the test)."""
    for name in [m for m in sys.modules if m.split(".")[0] in UPSTREAM_PACKAGES]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "path", [str(patched_dir), *sys.path])
    import dataset  # noqa: PLC0415
    import tools  # noqa: PLC0415

    yield dataset, tools
    for name in [m for m in sys.modules if m.split(".")[0] in UPSTREAM_PACKAGES]:
        del sys.modules[name]


def unpatched_dataset_cls(upstream_dir):
    """upstream Dataset without patch 0005, loaded from the pinned file under its own module name."""
    spec = importlib.util.spec_from_file_location("unpatched_dataset", upstream_dir / "dataset" / "dataset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Dataset


def fake_root(tmp_path):
    """Two classes; test split 3 images each (one anomalous with a mask), train split 4 normals each; one grey."""
    root = tmp_path / "data"
    gen = np.random.default_rng(0)
    meta = {"test": {}, "train": {}}
    for c in ("a", "b"):
        meta["test"][c], meta["train"][c] = [], []
        for split, n in (("test", 3), ("train", 4)):
            for i in range(n):
                rel = f"{c}/{split}/{i:03d}.png"
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                pixels = gen.integers(0, 256, (48, 64, 3), dtype=np.uint8)
                img = Image.fromarray(pixels).convert("L") if (c, split, i) == ("a", "train", 1) else Image.fromarray(pixels)
                img.save(root / rel)
                anomalous = split == "test" and i == 2
                mask = ""
                if anomalous:
                    mask = f"{c}/mask/{i:03d}.png"
                    (root / mask).parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray((gen.random((48, 64)) > 0.7).astype(np.uint8) * 255).save(root / mask)
                meta[split][c].append({"img_path": rel, "mask_path": mask, "cls_name": c, "specie_name": "x",
                                       "anomaly": int(anomalous)})
    (root / "meta.json").write_text(json.dumps(meta))
    return root, meta


class StubEncoder:
    """Deterministic, batch-independent stand-in for model.encode_image (global [B, D], 4 x [B, 1+16, D])."""

    def __init__(self):
        self.proj = torch.randn(LAYERS, 3, DIM, generator=torch.Generator().manual_seed(0))

    def __call__(self, images):
        cells = images.unfold(2, 14, 14).unfold(3, 14, 14).mean(dim=(-1, -2)).flatten(2).transpose(1, 2)  # B,16,3
        layers = [torch.cat([(cells @ p).mean(1, keepdim=True), cells @ p], dim=1) for p in self.proj]
        return layers[-1][:, 0, :], layers


def build_cache(tmp_path, root, meta, transform):
    paths = fc.image_paths(meta)
    out = tmp_path / "cache"
    fc.write(out, paths, fc.encode_batches(paths, str(root), transform, StubEncoder(), "cpu", 8), SETTINGS)
    return out, paths


def test_image_paths_order_and_duplicates(tmp_path):
    root, meta = fake_root(tmp_path)
    paths = fc.image_paths(meta)
    assert paths[:3] == ["a/test/000.png", "a/test/001.png", "a/test/002.png"] and len(paths) == 14
    assert paths[6:10] == [f"a/train/{i:03d}.png" for i in range(4)]
    meta["train"]["a"].append(meta["test"]["a"][0])
    with pytest.raises(ValueError, match="twice"):
        fc.image_paths(meta)


def test_load_image_equals_upstream_query_and_reference_tensors(up, tmp_path):
    dataset, tools = up
    root, meta = fake_root(tmp_path)
    preprocess, target = tools.get_transform(image_size=SIZE)
    ds = dataset.Dataset(root=str(root), transform=preprocess, target_transform=target, dataset_name="mvtec",
                         k_shots=1, save_dir=str(tmp_path), mode="train", seed=10)
    random.seed(0)
    seen_grey = False
    for index in range(len(ds)):
        item = ds[index]
        assert torch.equal(fc.load_image(str(root), meta_path(item["img_path"], root), preprocess), item["img"])
        assert torch.equal(fc.load_image(str(root), item["prompt_path"], preprocess), item["prompt_img"][0])
        seen_grey |= item["prompt_path"] == "a/train/001.png"
    for _ in range(50):  # make sure the grey reference image was compared at least once
        item = ds[0]
        if item["prompt_path"] == "a/train/001.png":
            assert torch.equal(fc.load_image(str(root), item["prompt_path"], preprocess), item["prompt_img"][0])
            seen_grey = True
            break
    assert seen_grey


def meta_path(joined: str, root) -> str:
    return str(joined).removeprefix(str(root) + "/")


def test_cache_returns_the_encoder_output_in_encode_image_structure(up, tmp_path):
    _, tools = up
    root, meta = fake_root(tmp_path)
    preprocess, _ = tools.get_transform(image_size=SIZE)
    out, paths = build_cache(tmp_path, root, meta, preprocess)
    cache = fc.FeatureCache(out, str(root), **SETTINGS)
    assert len(cache) == len(paths)
    pick = [paths[5], paths[0], paths[13], paths[5]]  # unordered, repeated: as a shuffled batch can be
    live_g, live_layers = StubEncoder()(torch.stack([fc.load_image(str(root), p, preprocess) for p in pick]))
    for keys in (pick, [str(root / p) for p in pick]):  # prompt_path is relative, img_path is joined with the root
        g, layers = cache.get(keys, "cpu")
        assert g.dtype == torch.float32 and torch.equal(g, live_g)
        assert isinstance(layers, list) and len(layers) == LAYERS
        for c, x in zip(layers, live_layers):
            assert c.is_contiguous() and torch.equal(c, x)
    info = json.loads((out / "info.json").read_text())
    assert info["images"] == 14 and info["patch_shape"] == [14, LAYERS, 17, DIM] and info["format"] == fc.FORMAT


def test_training_feature_block_cached_equals_live(up, tmp_path):
    """train.py's no_grad block on one real DataLoader batch: live encoder vs patch 0005's cache branch."""
    dataset, tools = up
    root, meta = fake_root(tmp_path)
    preprocess, target = tools.get_transform(image_size=SIZE)
    out, _ = build_cache(tmp_path, root, meta, preprocess)
    cache = fc.FeatureCache(out, str(root), **SETTINGS)
    ds = dataset.Dataset(root=str(root), transform=preprocess, target_transform=target, dataset_name="mvtec",
                         k_shots=1, save_dir=str(tmp_path), mode="train", seed=10)
    torch.manual_seed(10)
    items = next(iter(DataLoader(ds, batch_size=4, shuffle=True, num_workers=2, multiprocessing_context="fork")))
    prompt_image = items["prompt_img"]
    b, s, c, h, w = prompt_image.shape
    encoder = StubEncoder()

    def finish(query, prompt):  # the unchanged lines after the encoder calls in train.py
        prompt_feats, prompt_patch_feats = prompt
        prompt_feats = prompt_feats.reshape(b, s, -1)
        for idx in range(LAYERS):
            prompt_patch_feats[idx] = rearrange(prompt_patch_feats[idx], "(b s) l d -> b s l d", b=b, s=s)
        return query, prompt_feats, prompt_patch_feats

    live = finish(encoder(items["img"]), encoder(prompt_image.reshape(-1, c, h, w)))
    cached = finish(cache.get(items["img_path"], "cpu"), cache.get(items["prompt_path"], "cpu"))
    assert torch.equal(live[0][0], cached[0][0]) and torch.equal(live[1], cached[1])
    assert all(torch.equal(x, y) for x, y in zip(live[0][1] + live[2], cached[0][1] + cached[2]))


def test_patch_0005_changes_no_order_and_no_reference_choice(up, upstream_dir, tmp_path):
    """Two epochs through DataLoader(shuffle, 2 fork workers): same queries, references and masks with and without."""
    dataset, tools = up
    root, _ = fake_root(tmp_path)
    preprocess, target = tools.get_transform(image_size=SIZE)
    runs = []
    for cls in (dataset.Dataset, unpatched_dataset_cls(upstream_dir)):
        torch.manual_seed(10)
        random.seed(10)
        np.random.seed(10)
        ds = cls(root=str(root), transform=preprocess, target_transform=target, dataset_name="mvtec", k_shots=1,
                 save_dir=str(tmp_path), mode="train", seed=10)
        loader = DataLoader(ds, batch_size=4, shuffle=True, num_workers=2, multiprocessing_context="fork")
        runs.append([(list(i["img_path"]), i["prompt_img"], i["img_mask"]) for _ in range(2) for i in loader])
    assert len(runs[0]) == len(runs[1]) == 4  # 6 queries, batches of 4, two epochs
    for (p0, r0, m0), (p1, r1, m1) in zip(*runs):
        assert p0 == p1 and torch.equal(r0, r1) and torch.equal(m0, m1)


def test_cache_refuses_other_settings_unknown_images_and_reuse(up, tmp_path):
    _, tools = up
    root, meta = fake_root(tmp_path)
    preprocess, _ = tools.get_transform(image_size=SIZE)
    out, paths = build_cache(tmp_path, root, meta, preprocess)
    with pytest.raises(ValueError, match="image_size"):
        fc.FeatureCache(out, str(root), **dict(SETTINGS, image_size=518))
    with pytest.raises(ValueError, match="features_list"):
        fc.FeatureCache(out, str(root), **dict(SETTINGS, features_list=[24]))
    with pytest.raises(KeyError, match="not in the feature cache"):
        fc.FeatureCache(out, str(root), **SETTINGS).get(["a/train/999.png"], "cpu")
    with pytest.raises(FileExistsError):
        fc.write(out, paths, iter([]), SETTINGS)


def test_write_refuses_a_short_encoder_output(tmp_path):
    g, layers = torch.zeros(2, DIM), [torch.zeros(2, 3, DIM)] * LAYERS
    with pytest.raises(RuntimeError, match="2 rows for 3 images"):
        fc.write(tmp_path / "c", ["x", "y", "z"], iter([(g, layers)]), SETTINGS)
    assert not (tmp_path / "c" / "info.json").exists()  # no info.json: FeatureCache cannot open a partial cache


def test_settings_match_what_train_py_passes():
    """train.py passes args.pretrained_model, args.image_size, args.features_list and DPAM_layer (20 for ViT-L)."""
    assert fc.settings_info() == {"model_name": "ViT-L/14@336px", "image_size": 518, "features_list": [6, 12, 18, 24],
                                  "dpam_layer": 20}


def test_runner_passes_the_cache_and_refuses_a_missing_one(tmp_path, capsys):
    cmd = runner.train_command("py", "mvtec", tmp_path, tmp_path / "s", 15, 0, tmp_path / "cache")
    assert cmd[-2:] == ["--feature_cache", str(tmp_path / "cache")]
    assert "--feature_cache" not in runner.train_command("py", "mvtec", tmp_path, tmp_path / "s", 15, 0)
    (tmp_path / "mvtec").mkdir()
    (tmp_path / "mvtec" / "meta.json").write_text("{}")
    args = ["train", "--dataset", "mvtec", "--upstream", str(tmp_path), "--data-root", str(tmp_path), "--out",
            str(tmp_path / "out"), "--dry-run", "--feature-cache", str(tmp_path / "nocache")]
    with pytest.raises(FileNotFoundError, match="info.json"):
        runner.main(args)
    (tmp_path / "nocache").mkdir()
    (tmp_path / "nocache" / "info.json").write_text("{}")
    runner.main(args)
    assert "--feature_cache" in capsys.readouterr().out
