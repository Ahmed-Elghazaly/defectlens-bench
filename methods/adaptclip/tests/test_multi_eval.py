"""Single-pass evaluator (S7): what the Mac can prove without CLIP.

1. Isolation: a setting's outputs are identical whether it is scored alone or together with other settings
   (real upstream VisualAdapter / PQAdapter / TextualAdapter scoring at tiny sizes, stub CLIP features).
2. Class-by-class evaluation over batches that straddle classes equals test.py's way (concatenate everything,
   then select each class) with the patched Evaluator.
3. The table and its 'Avg' row are built as in test.py.
The remaining claim (bit-identical to official test.py with the real model) is checked on the GPU in G2.
"""

import sys
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from adaptclip_repro import multi_eval
from adaptclip_repro.multi_eval import Setting

UPSTREAM_PACKAGES = ("adaptcliplib", "dataset", "tools", "metrics", "adaptclip_upstream_test")
IMG, PATCH, DIM = 56, 14, 16  # 4x4 patch grid: enough for PQA's top-10 pooling
LAYERS = 4


@pytest.fixture()
def up(patched_dir, monkeypatch):
    """Upstream modules from the patched copy, removed again after the test."""
    for name in [m for m in sys.modules if m.split(".")[0] in UPSTREAM_PACKAGES]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "path", list(sys.path))
    upstream_test = multi_eval.load_upstream(patched_dir)
    import adaptcliplib  # noqa: PLC0415
    from tools import Evaluator  # noqa: PLC0415

    yield SimpleNamespace(test=upstream_test, lib=adaptcliplib, Evaluator=Evaluator)
    for name in [m for m in sys.modules if m.split(".")[0] in UPSTREAM_PACKAGES]:
        del sys.modules[name]


class StubCLIP:
    """Deterministic stand-in for encode_image: features are a fixed random projection of the image."""

    def __init__(self):
        gen = torch.Generator().manual_seed(0)
        self.proj = torch.randn(LAYERS, 3, DIM, generator=gen)

    def encode_image(self, image, features_list, DPAM_layer=None):  # noqa: N803  (upstream's argument name)
        b = image.shape[0]
        cells = image.unfold(2, PATCH, PATCH).unfold(3, PATCH, PATCH).mean(dim=(-1, -2))  # B,3,4,4
        tokens = cells.flatten(2).transpose(1, 2)  # B,16,3
        patch_feats = []
        for layer in range(LAYERS):
            t = tokens @ self.proj[layer]
            patch_feats.append(torch.cat([t.mean(dim=1, keepdim=True), t], dim=1))  # class token first
        return patch_feats[-1][:, 0, :].reshape(b, DIM), patch_feats


def adapters(up):
    torch.manual_seed(1)
    va = up.lib.VisualAdapter(IMG, PATCH, input_dim=DIM, reduction=4).eval()
    pq = up.lib.PQAdapter(IMG, PATCH, context=True, input_dim=DIM, mid_dim=8, layers_num=LAYERS).eval()
    ta = SimpleNamespace(img_size=IMG)
    ta.compute_global_local_score = lambda *a: up.lib.TextualAdapter.compute_global_local_score(ta, *a)
    return va, ta, pq


def memory(model, classes, shots, seed):
    """Reference memory in build_prompt_memory's format: class -> S x D, class -> [layer] S x (1+P) x D."""
    gen = torch.Generator().manual_seed(seed)
    images, patches = {}, {}
    for c in classes:
        feats, layer_feats = model.encode_image(torch.rand(shots, 3, IMG, IMG, generator=gen), None)
        images[c], patches[c] = feats, layer_feats
    return images, patches


def batch(classes, gen, b=8):
    """One test batch in Dataset's item format."""
    labels = torch.tensor([i % 2 for i in range(b)])
    masks = torch.zeros(b, 1, IMG, IMG)
    masks[labels == 1, :, 10:30, 20:40] = 1.0
    return {"img": torch.rand(b, 3, IMG, IMG, generator=gen), "cls_name": classes, "anomaly": labels,
            "img_mask": masks, "img_path": [f"img{i}" for i in range(b)]}


def score(up, settings, items, model, va, ta, pq):
    text = torch.randn(2, DIM, generator=torch.Generator().manual_seed(5))
    return multi_eval.score_batch(items, model, va, ta, pq, text, text * 0.5, settings,
                                  up.test.prompt_association, up.lib.fusion_fun, "cpu", 20)


def make_settings(tmp_path, model, classes, pairs):
    out = []
    for k, seed in pairs:
        s = Setting(k, seed, tmp_path / f"{k}_{seed}")
        s.memory = memory(model, classes, k, seed) if k else None
        out.append(s)
    return out


def test_settings_do_not_influence_each_other(up, tmp_path):
    model, (va, ta, pq) = StubCLIP(), adapters(up)
    classes = ["a"] * 5 + ["b"] * 3
    pairs = [(0, 10), (1, 10), (2, 20), (4, 30)]
    items = batch(classes, torch.Generator().manual_seed(3))
    together = make_settings(tmp_path, model, ["a", "b"], pairs)
    _, _, joint = score(up, together, {**items, "img_mask": items["img_mask"].clone()}, model, va, ta, pq)
    for idx, pair in enumerate(pairs):
        alone = make_settings(tmp_path, model, ["a", "b"], [pair])
        _, _, single = score(up, alone, {**items, "img_mask": items["img_mask"].clone()}, model, va, ta, pq)
        assert torch.equal(single[0][0], joint[idx][0]) and torch.equal(single[0][1], joint[idx][1])
        assert alone[0].image_rows == together[idx].image_rows
    # the settings really differ, so the check above is not trivially true
    assert not torch.equal(joint[0][0], joint[1][0]) and not torch.equal(joint[1][0], joint[2][0])


def test_class_by_class_equals_collect_then_select(up, tmp_path):
    model, (va, ta, pq) = StubCLIP(), adapters(up)
    order = ["a"] * 11 + ["b"] * 6 + ["c"] * 7  # 24 images, batches of 8 straddle a/b and b/c
    counts = multi_eval.class_counts(order)
    settings = make_settings(tmp_path, model, ["a", "b", "c"], [(0, 10), (1, 20)])
    evaluator = up.Evaluator("cpu", metrics=multi_eval.EVAL_METRICS)
    gen = torch.Generator().manual_seed(7)
    gt_masks, gt_anomalys, done, everything = [], [], [], {id(s): ([], []) for s in settings}
    all_gt, all_lab = [], []
    for start in range(0, len(order), 8):
        items = batch(order[start:start + 8], gen)
        gt_mask, gt_anomaly, outputs = score(up, settings, items, model, va, ta, pq)
        all_gt.append(gt_mask)
        all_lab.append(gt_anomaly)
        for s, (pmap, pred) in zip(settings, outputs):
            everything[id(s)][0].append(pmap)
            everything[id(s)][1].append(pred)
        done += multi_eval.collect(items["cls_name"], gt_mask, gt_anomaly, outputs, settings, counts,
                                   gt_masks, gt_anomalys, evaluator)
    assert done == ["a", "b", "c"]
    reference = up.Evaluator("cpu", metrics=multi_eval.EVAL_METRICS)
    for s in settings:  # test.py: cat all batches, then Evaluator.run selects each class
        results = {"cls_names": np.array(order), "gt_masks": torch.cat(all_gt), "gt_anomalys": torch.cat(all_lab),
                   "pr_masks": torch.cat(everything[id(s)][0]), "pr_anomalys": torch.cat(everything[id(s)][1])}
        for cls in ["a", "b", "c"]:
            assert s.class_results[cls] == reference.run(results, cls)
        assert not s.pr_masks and not s.pr_anomalys  # nothing left behind after the last class


def test_class_counts_requires_contiguous_classes():
    assert multi_eval.class_counts(["a", "a", "b"]) == Counter({"a": 2, "b": 1})
    with pytest.raises(ValueError, match="two separate runs"):
        multi_eval.class_counts(["a", "b", "a"])


def test_official_table_avg_rules():
    res = {"a": {"I-AUROC": 0.9}, "b": {"I-AUROC": 0.7}}
    msg = multi_eval.official_table(["a", "b"], res, ["I-AUROC"])
    assert msg["Name"] == ["a", "b", "Avg"]
    assert msg["I-AUROC"] == pytest.approx([90.0, 70.0, 80.0])
    assert multi_eval.official_table(["a"], {"a": {"I-AUROC": 0.9}}, ["I-AUROC"])["Name"] == ["a"]  # no Avg


def test_parse_runs_and_unsupported(tmp_path):
    assert multi_eval.parse_runs(["0:10", "1:20"]) == [(0, 10), (1, 20)]
    with pytest.raises(ValueError, match="duplicate"):
        multi_eval.parse_runs(["1:10", "1:10"])
    with pytest.raises(NotImplementedError):
        multi_eval.run(tmp_path, "RealIAD", tmp_path, tmp_path, [(0, 10)], tmp_path)


def test_requires_patched_upstream(upstream_dir):
    with pytest.raises(RuntimeError, match="patch 0001"):
        multi_eval.load_upstream(upstream_dir)


def test_batch_memory_keeps_only_batch_classes_and_exact_values(up, tmp_path):
    model = StubCLIP()
    s = make_settings(tmp_path, model, ["a", "b", "c"], [(2, 10)])[0]
    img, patch = multi_eval.batch_memory(s, ["a", "a", "b"], "cpu")
    assert list(img) == ["a", "b"] and set(s.gpu_memory) == {"a", "b"}
    assert torch.equal(img["a"], s.memory[0]["a"]) and all(torch.equal(x, y) for x, y in zip(patch["b"], s.memory[1]["b"]))
    multi_eval.batch_memory(s, ["c"], "cpu")
    assert set(s.gpu_memory) == {"c"}  # classes of earlier batches are released


def test_finish_class_scores_on_the_mask_device_one_setting_at_a_time(tmp_path):
    # gpu5-v1 ran out of GPU memory on BTAD class 03 (441 images x 10 settings of 518x518 maps kept on the GPU).
    # Pixel maps now wait in host memory; each setting's maps go to the masks' device only while it is scored.
    seen = []

    class RecordingEvaluator:
        def run(self, results, cls):
            seen.append((results["pr_masks"].device.type, results["gt_masks"].device.type, results["pr_masks"].shape))
            return {"I-AUROC": 1.0}

    settings = [Setting(0, 10, tmp_path), Setting(1, 20, tmp_path)]
    for s in settings:
        s.pr_masks += [torch.zeros(1, 4, 4), torch.ones(1, 4, 4)]
        s.pr_anomalys += [torch.zeros(1), torch.ones(1)]
    gt = [torch.zeros(1, 4, 4, dtype=torch.int, device="meta")] * 2
    multi_eval.finish_class("a", gt, [torch.zeros(1, dtype=torch.int)] * 2, settings, RecordingEvaluator())
    assert seen == [("meta", "meta", (2, 4, 4))] * 2
    assert all(not s.pr_masks and s.class_results["a"] == {"I-AUROC": 1.0} for s in settings)


@pytest.mark.parametrize("official", [True, False])
def test_shared_metrics_and_maps_equal_whole_class_computation(up, tmp_path, official):
    """Phase 7: streamed shared metrics per class = fullmetrics on the class's concatenated tensors; maps written."""
    from adaptclip_repro import fullmetrics

    model, (va, ta, pq) = StubCLIP(), adapters(up)
    order = ["a"] * 11 + ["b"] * 6 + ["c"] * 7
    counts = multi_eval.class_counts(order)
    settings = make_settings(tmp_path / str(official), model, ["a", "b", "c"], [(0, 10), (1, 20)])
    for s in settings:
        s.levels = (True, True)
    settings[1].maps = fullmetrics.MapWriter(tmp_path / f"maps{official}", {"t": 1})
    evaluator = up.Evaluator("cpu", metrics=multi_eval.EVAL_METRICS) if official else None
    gen = torch.Generator().manual_seed(7)
    gt_masks, gt_anomalys, done = [], [], []
    kept = {id(s): ([], [], [], []) for s in settings}
    for start in range(0, len(order), 8):
        items = batch(order[start:start + 8], gen)
        ids = [f"img{start + i}" for i in range(len(items["cls_name"]))]
        gt_mask, gt_anomaly, outputs = score(up, settings, items, model, va, ta, pq)
        for s, (pmap, pred) in zip(settings, outputs):
            for lst, x in zip(kept[id(s)], (pmap, pred, gt_mask, gt_anomaly)):
                lst.append(x.clone())
        done += multi_eval.collect(items["cls_name"], gt_mask, gt_anomaly, outputs, settings, counts, gt_masks,
                                   gt_anomalys, evaluator, keep_pixels=official, image_ids=ids)
    assert done == ["a", "b", "c"]
    names = np.array(order)
    for s in settings:
        pm, pr, gm, ga = (torch.cat(x) for x in kept[id(s)])
        for cls in ["a", "b", "c"]:
            sel = torch.as_tensor(names == cls)
            want = fullmetrics.evaluate_class(pr[sel], ga[sel], [(pm[sel], gm[sel])])
            assert s.full_results[cls] == want
        assert not s.full and bool(s.class_results) == official
        assert not s.pr_masks
    files = sorted(p.name for p in (tmp_path / f"maps{official}").glob("*.npz"))
    assert files == ["a.npz", "b.npz", "c.npz"]
    b = fullmetrics.load_maps(tmp_path / f"maps{official}" / "b.npz")
    assert list(b["ids"]) == [f"img{i}" for i in range(11, 17)] and b["maps"].shape == (6, 256, 256)
    settings[0].save_dir.mkdir(parents=True, exist_ok=True)
    path = multi_eval.write_full(settings[0], "toy", ["a", "b", "c"])
    rows = path.read_text().splitlines()
    assert rows[0].startswith("Name,I-AUROC") and rows[-1].startswith("mean,") and len(rows) == 5


def test_collect_keeps_pixel_maps_in_host_memory(tmp_path):
    settings = [Setting(0, 10, tmp_path)]
    pixel_map = torch.arange(32.0).reshape(2, 4, 4)
    gt_masks, gt_anomalys = [], []
    multi_eval.collect(["a", "a"], torch.zeros(2, 4, 4, dtype=torch.int), torch.zeros(2, dtype=torch.int),
                       [(pixel_map, torch.zeros(2))], settings, Counter({"a": 3}), gt_masks, gt_anomalys, None)
    stored = settings[0].pr_masks
    assert [t.device.type for t in stored] == ["cpu", "cpu"]
    assert torch.equal(torch.cat(stored), pixel_map)  # exact copies, same order


def test_image_metrics_only_keep_a_corner_of_each_map(tmp_path):
    settings = [Setting(0, 10, tmp_path)]
    pixel_map = torch.arange(32.0).reshape(2, 4, 4)
    gt_masks = []
    multi_eval.collect(["a", "a"], torch.ones(2, 4, 4, dtype=torch.int), torch.zeros(2, dtype=torch.int),
                       [(pixel_map, torch.zeros(2))], settings, Counter({"a": 3}), gt_masks, [], None,
                       keep_pixels=False)
    assert [t.shape for t in gt_masks] == [(1, 1, 1)] * 2
    assert [t.shape for t in settings[0].pr_masks] == [(1, 1, 1)] * 2
    assert [t.item() for t in settings[0].pr_masks] == [0.0, 16.0]


def test_huge_class_is_scored_by_the_cpu_evaluator(tmp_path, monkeypatch):
    calls = []

    class Recording:
        def __init__(self, name):
            self.name = name

        def run(self, results, cls):
            calls.append((self.name, cls, results["gt_masks"].device.type, results["pr_masks"].device.type))
            return {}

    monkeypatch.setattr(multi_eval.protocol, "CPU_METRIC_PIXELS", 20)  # 2 images x 4x4 = 32 pixels > 20
    settings = [Setting(0, 10, tmp_path)]
    for cls, n in (("big", 2), ("small", 1)):
        settings[0].pr_masks += [torch.zeros(1, 4, 4)] * n
        settings[0].pr_anomalys += [torch.zeros(1)] * n
        multi_eval.finish_class(cls, [torch.zeros(1, 4, 4, dtype=torch.int)] * n, [torch.zeros(1, dtype=torch.int)] * n,
                                settings, Recording("device"), Recording("cpu"))
    assert calls == [("cpu", "big", "cpu", "cpu"), ("device", "small", "cpu", "cpu")]
    assert settings[0].cpu_classes == ["big"]
