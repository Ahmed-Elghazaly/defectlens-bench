"""Tests for W1's notebook (experiments/enhance/v1_goodphoto/w1/; registry EXP-V1d-rawhead).

What is checked: the code copied from the pack and the probe stays identical and the constants agree with them and with
V1; the head's pieces are exact on toy inputs (residual maps equal 1 - best cosine and pass gradients to the query, the
statistics, the zero-start head, the flags' feature counts); head_banks' first view is V1's own compare bank; a CPU
rehearsal with a tiny RADIO stand-in (blocks and prefix tokens) shows that training moves the head's weights far beyond
what V1's learning rate allows, that the saved state holds V1's parts and the head, that evaluation at k = 0 equals V1's
own score from the pack with the same weights, that with good photos W1's logit is the pack's V1 logit plus the head's,
that the head's first features equal the probe's 'any' and 'mid' signals, and that every output is complete; the Kaggle
copies are what make_kernel writes.
"""

from __future__ import annotations

import ast
import base64
import csv
import hashlib
import importlib.util
import json
import math
import re
import sys
from argparse import Namespace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/enhance/v1_goodphoto/w1"
W1, MAKE, KAGGLE = HERE / "w1.py", HERE / "make_kernel.py", HERE / "kaggle"
PACK = ROOT / "experiments/enhance/v1_goodphoto/pack/pack.py"
PROBE = ROOT / "experiments/enhance/v1_goodphoto/probe/probe.py"
V1_FILE = ROOT / "experiments/enhance/v1_goodphoto/train_eval/main.py"
PROBE_TESTS = ROOT / "tests/enhance/test_v1_probe.py"
PACK_TESTS = ROOT / "tests/enhance/test_v1_pack.py"
COPIED_PACK = ("sha256_of", "single", "extract_tar", "extract_zip", "prepare_mvtec", "prepare_btad", "image_files",
               "check_ids", "normal_train_dir", "load_v1", "patched_v1", "_link", "btad_view", "logit_parts",
               "score_one", "score_and_map", "read_rows", "merge_workers", "dataset_means")
COPIED_PROBE = ("radio_vit", "TapRecorder", "prep_tap", "encode_taps", "view_taps")
TINY_PLAN = {"draws": [42, 43], "k": [1, 2, 4]}


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


w1 = _load(W1, "v1d_w1")
mk = _load(MAKE, "v1d_make_kernel")
pk = _load(PACK, "v1d_pack_for_tests")
pr = _load(PROBE, "v1d_probe_for_tests")
torch_available = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchvision") is not None
needs_torch = pytest.mark.skipif(not torch_available, reason="torch/torchvision not installed")


def _defs(path: Path) -> dict[str, str]:
    src = path.read_text()
    return {n.name: ast.get_source_segment(src, n) for n in ast.parse(src).body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def _assigned(path: Path, name: str):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


# ------------------------------------------------------------------ copies, pins, constants
def test_copied_code_is_identical():
    ours, pack, probe = _defs(W1), _defs(PACK), _defs(PROBE)
    for name in COPIED_PACK:
        assert ours[name] == pack[name], name
    for name in COPIED_PROBE:
        assert ours[name] == probe[name], name


def test_constants_agree_with_pack_probe_and_v1():
    for name in ("DATASETS", "GPU_DATASETS", "DRAWS", "RIGHT", "NORMAL_DIRS", "IMAGE_EXT", "MVTEC_TAR_SHA256",
                 "BTAD_ZIP_SHA256", "V1_FILE_SHA256", "IMAGE_METRICS", "PIXEL_METRICS"):
        assert getattr(w1, name) == getattr(pk, name), name
    assert (w1.PIXEL_DRAW, w1.PIXEL_K) == (pk.PIXEL_DRAW, pk.PIXEL_K)
    assert w1.TAP_BLOCKS == pr.TAP_BLOCKS and w1.TOP_FRAC == pr.TOP_FRAC == _assigned(V1_FILE, "TOP_FRAC")
    assert w1.V1_FILE_SHA256 == hashlib.sha256(V1_FILE.read_bytes()).hexdigest()
    assert w1.V1_SOURCE_B64 is None and w1.MODE == "full" and w1.FLAG == "rawhead"
    assert w1.HEAD_LR * 200 >= 4.0 > _assigned(V1_FILE, "LR") * 200  # the head can reach O(1); V1's head could not


def test_registry_entry_matches_the_notebook():
    entry = (ROOT / "experiments/registry.yaml").read_text().split("- id: EXP-V1d-rawhead", 1)[1]
    assert "lr 2e-2" in entry and w1.HEAD_LR == 2e-2
    assert "rawhead = top-1% mean and max" in entry and "rawrel = also median and MAD" in entry
    assert "84.6 at k = 1, 87.2 at k = 4" in entry


def test_feature_counts_and_flags():
    assert w1.n_features("rawhead") == 6 and w1.n_features("rawrel") == 12
    with pytest.raises(ValueError):
        w1.n_features("both")


def test_setting_keys_and_summary():
    assert w1.setting(0, None) == "0|" and w1.setting(4, 42) == "4|42"
    rows = [{"dataset": ds, "class": c, "variant": "rawhead", "k": k, "seed": s, "I-AUROC": v}
            for ds in w1.DATASETS for c, base in (("a", 90.0), ("b", 94.0))
            for k, s, v in ((0, "", base), (1, "42", base + 1), (1, "43", base + 3))]
    out = w1.summarise(rows)
    assert out["means"]["mpdd"] == {"0": 92.0, "1": 94.0}
    assert out["four_datasets"] == {"0": 92.0, "1": 94.0}


# ------------------------------------------------------------------ the head's pieces (toy tensors)
@needs_torch
def test_residual_maps_are_one_minus_best_cosine_and_pass_gradients():
    import torch

    gen = torch.Generator().manual_seed(0)
    q = torch.nn.functional.normalize(torch.randn(9, 16, generator=gen), dim=-1).requires_grad_(True)
    bank = torch.nn.functional.normalize(torch.randn(20, 16, generator=gen), dim=-1)
    qm = w1.centre_norm(torch.randn(9, 16, generator=gen) * 3 + 5)
    bm = w1.centre_norm(torch.randn(20, 16, generator=gen) * 3 + 5)
    maps = w1.residual_maps(q, [qm], bank, [bm])
    want = 1 - (q @ bank.T).max(dim=1).values
    assert torch.allclose(maps[0], want) and torch.allclose(maps[1], 1 - (qm @ bm.T).max(dim=1).values)
    maps[0].sum().backward()
    assert q.grad is not None and float(q.grad.abs().sum()) > 0
    same = w1.residual_maps(bank[:3], [], bank, [])[0]
    assert float(same.abs().max()) < 1e-6  # a token that is in the bank has residual 0


@needs_torch
def test_centre_norm_matches_prep_tap():
    import torch

    t = torch.randn(2, 5, 8) * 3 + 7
    assert torch.allclose(w1.centre_norm(t).half(), w1.prep_tap(t))


@needs_torch
def test_head_stats_exact_and_head_starts_at_zero():
    import torch

    v1 = w1.load_v1(V1_FILE, "v1_for_w1_stats")
    m = torch.arange(100, dtype=torch.float32) / 100  # top 1% of 100 values = the largest
    f = w1.head_stats(v1, [m, 2 * m, 3 * m], "rawhead")
    assert torch.allclose(f, torch.tensor([0.99, 0.99, 1.98, 1.98, 2.97, 2.97]))
    g = w1.head_stats(v1, [m, 2 * m, 3 * m], "rawrel")
    med = float(m.median())  # 0.49 (torch's lower median)
    assert g.shape == (12,) and abs(float(g[2]) - med) < 1e-6 and abs(float(g[3]) - float((m - med).abs().median())) < 1e-6
    head = w1.make_head(6)
    assert float(head(f[None]).detach().abs().sum()) == 0.0 and head[1].bias is None
    assert w1.head_weight(head).shape == (1, 6)


@needs_torch
def test_standardize_uses_running_statistics_not_the_batch():
    import torch

    head = w1.make_head(3)
    std = head[0]
    x = torch.tensor([[1.0, 10.0, 0.1], [3.0, 30.0, 0.3], [5.0, 50.0, 0.5]])
    std.update(x[:1])  # one photo with a good photo in a micro-batch must work
    assert torch.allclose(std(x[:1]), torch.zeros(1, 3))  # count 1: centred only
    std.update(x[1:])
    assert torch.allclose(std.mean.float(), torch.tensor([3.0, 30.0, 0.3]))
    z = std(x)
    assert torch.allclose(z.mean(0), torch.zeros(3), atol=1e-6) and torch.allclose(z.std(0), torch.ones(3), atol=1e-6)
    assert torch.allclose(std(x[1:2]), torch.zeros(1, 3), atol=1e-6)  # the same input gives the same output (no batch stats)


# ------------------------------------------------------------------ CPU rehearsal (tiny RADIO stand-in with blocks)
def _tiny_w1(build):
    """The probe tests' tiny builder plus a zero-start head: the 6-tuple eval_w1 expects."""
    def build6(spec):
        model, decoder, predictor, compare, tf = build(spec)
        return model, decoder, predictor, compare, w1.make_head(w1.n_features("rawhead")), tf
    return build6


@pytest.fixture(scope="module")
def rehearsal(tmp_path_factory):
    """W1 trained 2 steps (rawhead) on V1's tiny training data with the tiny builder; then evaluated on the pack's two
    rehearsal classes, and the same weights scored by the pack (V1's base) and the probe."""
    if not torch_available:
        pytest.skip("torch/torchvision not installed")
    tpr = _load(PROBE_TESTS, "v1d_probe_tests")
    h, build = tpr._tiny()
    if not (h.UPSTREAM.exists() and h.FULLMETRICS.exists()):
        pytest.skip("AnomalyVFM upstream tree or the shared evaluator is not on this machine")
    tp = _load(PACK_TESTS, "v1d_pack_tests")
    tmp = tmp_path_factory.mktemp("w1")
    saved = w1.TAP_BLOCKS
    w1.TAP_BLOCKS = (1, 2)  # the stand-in has 4 blocks
    try:
        args = h._train_args(tmp / "t", tmp / "t" / "out")
        args.flag = "rawhead"
        trained = w1.train_w1(args, w1.patched_v1(V1_FILE, "v1_w1_train"), builder=build)
        weights = tmp / "t" / "out" / "w1_trainable.pt"
        roots, zmaps, classes = tp._pack_data(tmp / "e", h)
        common = {"spec": dict(h.SPEC), "cpu": True, "tree": None, "fm": str(h.FULLMETRICS), "weights": str(weights),
                  "roots": json.dumps(roots), "zmaps": json.dumps(zmaps), "classes": json.dumps(classes)}
        v1 = w1.patched_v1(V1_FILE, "v1_w1_eval")
        result = w1.eval_w1(Namespace(out=str(tmp / "w1"), plan=dict(TINY_PLAN), flag="rawhead", **common), v1,
                            builder=_tiny_w1(build))
        pk_plan = {"draws": [42, 43], "k_base": [1, 2, 4], "k_rot": [1], "k_big": [1], "k_zt": [1]}
        pk.pack_worker(Namespace(out=str(tmp / "pack"), big={"image_size": 48, "grid": 6, "map": 12}, plan=pk_plan,
                                 **common), pk.patched_v1(V1_FILE, "v1_w1_pack"), builder=build)
        saved_p = (pr.TAP_BLOCKS, pr.SIGNALS)
        pr.TAP_BLOCKS = (1, 2)
        pr.SIGNALS = ("v1", "any", "pos", "pos_max", "sum", "mid2_any", "mid2_pos", "mid3_any", "mid3_pos")
        try:
            pr.probe_worker(Namespace(out=str(tmp / "probe"), plan={"draws": [42, 43], "k": [1, 4], "shift": 1,
                                                                    "win": 1}, **common), v1, builder=build)
        finally:
            pr.TAP_BLOCKS, pr.SIGNALS = saved_p
    finally:
        w1.TAP_BLOCKS = saved
    return {"tmp": tmp, "trained": trained, "weights": weights, "result": result, "h": h, "build": build}


@needs_torch
def test_training_moves_the_head_beyond_v1s_bound(rehearsal):
    import torch

    state = torch.load(rehearsal["weights"], map_location="cpu")
    assert set(state) == {"model", "decoder", "predictor", "compare", "head"}
    assert set(state["head"]) == {"0.count", "0.mean", "0.m2", "1.weight"} and float(state["head"]["0.count"]) > 0
    hw = state["head"]["1.weight"].flatten()
    steps = rehearsal["trained"]["steps"]
    assert hw.shape == (6,) and float(hw.abs().max()) > steps * 1e-4 * 5  # V1's lr could move it at most steps x 1e-4
    log = w1.read_rows(rehearsal["tmp"] / "t" / "out" / "train_log.csv")
    assert len(log) == steps and all(math.isfinite(float(r["loss"])) for r in log) and "head_w" in log[0]


@needs_torch
def test_k0_equals_v1s_score_and_photos_add_exactly_the_head(rehearsal):
    np = pytest.importorskip("numpy")
    tmp = rehearsal["tmp"]
    for name in ("mpdd__bracket.npz", "btad__01.npz"):
        ours, theirs = np.load(tmp / "w1" / "scores" / name), np.load(tmp / "pack" / "scores" / name)
        assert list(ours["ids"]) == list(theirs["ids"])
        cols = {str(s): j for j, s in enumerate(theirs["settings"])}
        keys = [str(s) for s in ours["settings"]]
        assert keys == ["0|", "1|42", "2|42", "4|42", "1|43", "2|43", "4|43"]
        for j, key in enumerate(keys):
            v1_prob = theirs["scores"][:, cols[f"base|{key}"]].astype(np.float64)
            v1_logit = np.log(v1_prob / (1 - v1_prob))
            parts = ours["parts"][:, j, :].astype(np.float64)
            assert np.allclose(parts[:, 0] + parts[:, 1], v1_logit, atol=1e-4), key  # V1's own logit, from the pack
            if key == "0|":
                assert np.allclose(ours["prob"][:, j], v1_prob, atol=1e-6) and np.all(parts[:, 2] == 0)
            else:
                logit = np.log(ours["prob"][:, j] / (1 - ours["prob"][:, j]))
                assert np.allclose(logit, v1_logit + parts[:, 2], atol=1e-4), key
                assert np.any(parts[:, 2] != 0)


@needs_torch
def test_head_features_equal_the_probes_signals(rehearsal):
    np = pytest.importorskip("numpy")
    tmp = rehearsal["tmp"]
    for name in ("mpdd__bracket.npz", "btad__01.npz"):
        ours, probe = np.load(tmp / "w1" / "scores" / name), np.load(tmp / "probe" / "signals" / name)
        okeys, pkeys = [str(s) for s in ours["settings"]], [str(s) for s in probe["settings"]]
        names = [str(s) for s in probe["signals"]]
        for key in pkeys:
            f, p = ours["feats"][:, okeys.index(key), :], probe["values"][:, pkeys.index(key), :]
            for ours_col, probe_name in ((0, "any"), (2, "mid2_any"), (4, "mid3_any")):
                assert np.allclose(f[:, ours_col], p[:, names.index(probe_name)], atol=2e-3), (key, probe_name)


@needs_torch
def test_outputs_are_complete(rehearsal):
    tmp = rehearsal["tmp"]
    assert rehearsal["result"] == {"image_rows": 14, "pixel_rows": 6, "classes": 2}
    rows = w1.read_rows(tmp / "w1" / "metrics_image.csv")
    assert {r["variant"] for r in rows} == {"rawhead"} and {r["k"] for r in rows} == {"0", "1", "2", "4"}
    pix = w1.read_rows(tmp / "w1" / "metrics_pixel.csv")
    assert {(r["k"], r["seed"]) for r in pix} == {("0", ""), ("1", "42"), ("4", "42")}
    assert len(w1.read_rows(tmp / "w1" / "timing.csv")) == 2


# ------------------------------------------------------------------ make_kernel
def test_render_embeds_v1_and_sets_flag_and_mode_only():
    text = mk.render("rawrel", "smoke")
    b64 = re.search(r'^V1_SOURCE_B64 = "([A-Za-z0-9+/=]+)"', text, re.MULTILINE).group(1)
    assert base64.b64decode(b64) == V1_FILE.read_bytes()
    changed = [(a, b) for a, b in zip(W1.read_text().splitlines(), text.splitlines()) if a != b]
    assert len(changed) == 3
    assert any(b.startswith('MODE = "smoke"') for _, b in changed) and any(b.startswith('FLAG = "rawrel"') for _, b in changed)
    with pytest.raises(ValueError):
        mk.render("rawhead", "tiny")
    with pytest.raises(ValueError):
        mk.render("both", "full")


def test_committed_kaggle_copies_are_what_make_kernel_writes():
    for name, (flag, mode, train) in mk.NOTEBOOKS.items():
        assert (KAGGLE / name / "main.py").read_text() == mk.render(flag, mode, train), name
        assert json.loads((KAGGLE / name / "kernel-metadata.json").read_text()) == mk.metadata(name), name


def test_metadata_sources_cover_training_and_evaluation():
    meta = mk.metadata("rawhead")
    assert meta["id"] == "nanonanite/defectlens-v1d-rawhead" and meta["enable_gpu"] == "true"
    assert {"nanonanite/anomalyvfm-repro-weights", "nanonanite/anomalyvfm-repro-sample", "nanonanite/defectlens-v1-twins",
            "nanonanite/anomalyvfm-repro-gpu8", "nanonanite/adaptclip-repro-data",
            "nanonanite/adaptclip-repro-data2"} == set(meta["kernel_sources"])


def test_owner_copies_change_only_the_notebook_id(tmp_path, monkeypatch):
    monkeypatch.setattr(mk, "OUT", tmp_path)
    mk.main(["friend"])
    for name, (flag, mode, train) in mk.NOTEBOOKS.items():
        meta = json.loads((tmp_path / "friend" / name / "kernel-metadata.json").read_text())
        assert meta["id"] == f"friend/defectlens-v1d-{name}"
        own = "kernel_sources", "dataset_sources"  # W1b reads V1's weights from a source of its own account
        skip = ("id",) + (own if mk.NOTEBOOKS[name][2] in mk.READS_V1 else ())
        assert {k: v for k, v in meta.items() if k not in skip} == {k: v for k, v in mk.metadata(name).items()
                                                                  if k not in skip}
        assert meta["kernel_sources"][0].startswith("nanonanite/")  # still nanonanite's data, shared with the account
        assert (tmp_path / "friend" / name / "main.py").read_text() == mk.render(flag, mode, train)
    assert not (tmp_path / "smoke").exists()  # nanonanite's own copies are untouched


# ------------------------------------------------------------------ W1b (EXP-V1e-w1b): head trained on frozen V1
@pytest.fixture(scope="module")
def rehearsal_b(rehearsal):
    """W1b trained 2 steps on the frozen V1 parts of the W1 rehearsal's weights, then evaluated on the same classes."""
    import torch

    tmp, h = rehearsal["tmp"], rehearsal["h"]
    v1_state = {k: v for k, v in torch.load(rehearsal["weights"], map_location="cpu").items() if k != "head"}
    torch.save(v1_state, tmp / "v1_only.pt")
    build = rehearsal["build"]  # the same stand-in, so V1's trainable tensors match the saved state
    tp = _load(PACK_TESTS, "v1d_pack_tests_b")
    saved = w1.TAP_BLOCKS
    w1.TAP_BLOCKS = (1, 2)
    try:
        args = h._train_args(tmp / "tb", tmp / "tb" / "out")
        args.flag, args.v1_weights = "rawhead", str(tmp / "v1_only.pt")
        trained = w1.train_w1b(args, w1.patched_v1(V1_FILE, "v1_w1b_train"), builder=build)
        weights = tmp / "tb" / "out" / "w1_trainable.pt"
        roots, zmaps, classes = tp._pack_data(tmp / "e", h)
        common = {"spec": dict(h.SPEC), "cpu": True, "tree": None, "fm": str(h.FULLMETRICS), "weights": str(weights),
                  "roots": json.dumps(roots), "zmaps": json.dumps(zmaps), "classes": json.dumps(classes)}
        w1.eval_w1(Namespace(out=str(tmp / "w1b"), plan=dict(TINY_PLAN), flag="rawhead", **common),
                   w1.patched_v1(V1_FILE, "v1_w1b_eval"), builder=_tiny_w1(build))
    finally:
        w1.TAP_BLOCKS = saved
    return {"tmp": tmp, "trained": trained, "weights": weights, "v1_state": v1_state}


@needs_torch
def test_w1b_keeps_v1_frozen_and_moves_the_head(rehearsal_b):
    import torch

    state = torch.load(rehearsal_b["weights"], map_location="cpu")
    for part, tensors in rehearsal_b["v1_state"].items():  # every V1 tensor comes back bit for bit
        for k, v in tensors.items():
            assert torch.equal(state[part][k], v), f"{part}.{k} changed"
    hw = state["head"]["1.weight"].flatten()
    steps = rehearsal_b["trained"]["steps"]
    assert hw.shape == (6,) and float(hw.abs().max()) > steps * 1e-4 * 5
    log = w1.read_rows(rehearsal_b["tmp"] / "tb" / "out" / "train_log.csv")
    assert len(log) == steps and all(math.isfinite(float(r["loss"])) and float(r["l_mask"]) == 0.0 for r in log)


@needs_torch
def test_w1b_k0_is_v1_and_photos_add_exactly_the_head(rehearsal_b):
    np = pytest.importorskip("numpy")
    tmp = rehearsal_b["tmp"]
    for name in ("mpdd__bracket.npz", "btad__01.npz"):
        ours, theirs = np.load(tmp / "w1b" / "scores" / name), np.load(tmp / "pack" / "scores" / name)
        assert list(ours["ids"]) == list(theirs["ids"])
        cols = {str(s): j for j, s in enumerate(theirs["settings"])}
        for j, key in enumerate(str(s) for s in ours["settings"]):
            v1_prob = theirs["scores"][:, cols[f"base|{key}"]].astype(np.float64)
            v1_logit = np.log(v1_prob / (1 - v1_prob))
            parts = ours["parts"][:, j, :].astype(np.float64)
            assert np.allclose(parts[:, 0] + parts[:, 1], v1_logit, atol=1e-4), key  # frozen V1 = the pack's V1
            if key == "0|":
                assert np.allclose(ours["prob"][:, j], v1_prob, atol=1e-6) and np.all(parts[:, 2] == 0)
            else:
                logit = np.log(ours["prob"][:, j] / (1 - ours["prob"][:, j]))
                assert np.allclose(logit, v1_logit + parts[:, 2], atol=1e-4), key


def test_w1b_notebooks_read_v1s_weights_and_change_only_train():
    meta = mk.metadata("w1b")
    assert "nanonanite/defectlens-v1-goodphoto" in meta["kernel_sources"]
    assert "nanonanite/defectlens-v1-goodphoto" not in mk.metadata("rawhead")["kernel_sources"]
    friend = mk.metadata("w1b-smoke", "friend")
    assert "friend/defectlens-v1-weights" in friend["dataset_sources"] and friend["id"] == "friend/defectlens-v1d-w1b-smoke"
    text = mk.render("rawhead", "full", "frozen_v1")
    changed = [b for a, b in zip(W1.read_text().splitlines(), text.splitlines()) if a != b]
    assert len(changed) == 2 and any(b.startswith('TRAIN = "frozen_v1"') for b in changed)
    assert w1.TRAIN == "joint" and len(w1.V1_WEIGHTS_SHA256) == 64
    with pytest.raises(ValueError):
        mk.render("rawhead", "full", "frozen")


# ------------------------------------------------------------------ EXP-V1f-cal: good-photo calibration statistics
def test_calib_augment_identity_size_and_seed():
    import random

    from PIL import Image

    img = Image.new("RGB", (40, 30), (120, 60, 30))
    for x in range(10, 20):
        img.putpixel((x, 12), (250, 250, 250))
    assert w1.calib_augment(img, random.Random(0), rot=0.0, crop=1.0, bright=1.0, contrast=1.0) is img
    a = w1.calib_augment(img, random.Random(5))
    b = w1.calib_augment(img, random.Random(5))
    c = w1.calib_augment(img, random.Random(6))
    assert a.size == img.size and a.mode == "RGB"
    assert list(a.getdata()) == list(b.getdata())  # same seed, same copy
    assert list(a.getdata()) != list(c.getdata()) and list(a.getdata()) != list(img.getdata())
    assert 1.0 / (math.cos(math.radians(w1.CAL_ROT)) + math.sin(math.radians(w1.CAL_ROT))) >= w1.CAL_CROP


def test_feature_names_match_the_analysis_script():
    an = _load(HERE / "analyse.py", "v1d_analyse_for_names")
    for flag in w1.FLAGS:
        assert w1.feature_names(flag) == an.feature_names(flag)
        assert len(w1.feature_names(flag)) == w1.n_features(flag)


@pytest.fixture(scope="module")
def rehearsal_cal(rehearsal_b, rehearsal):
    """EXP-V1f-cal's worker on the rehearsal's two classes with V1's frozen tiny weights, plus calib_class on one class
    with an identity 'augmentation'."""
    tmp, h, build = rehearsal["tmp"], rehearsal["h"], rehearsal["build"]
    tp = _load(PACK_TESTS, "v1d_pack_tests_cal")
    saved = (w1.TAP_BLOCKS, w1.calib_augment)
    w1.TAP_BLOCKS = (1, 2)
    try:
        roots, _, classes = tp._pack_data(tmp / "e", h)
        args = Namespace(out=str(tmp / "cal"), spec=dict(h.SPEC), plan=dict(TINY_PLAN), flag="rawhead", cpu=True,
                         tree=None, v1_weights=str(tmp / "v1_only.pt"), roots=json.dumps(roots),
                         classes=json.dumps(classes))
        v1 = w1.patched_v1(V1_FILE, "v1_cal")
        result = w1.calib_w1(args, v1, builder=build)
        rows = w1.read_rows(tmp / "cal" / "calib.csv")
        import torch

        model, decoder, predictor, compare, tf = build(dict(h.SPEC))
        v1.load_trainable(torch.load(tmp / "v1_only.pt", map_location="cpu"), model, decoder, predictor, compare)
        for m in (model, decoder, predictor, compare):
            m.eval()
        recorder = w1.TapRecorder(model, w1.TAP_BLOCKS)
        ds, cls = next((d, c[0]) for d, c in classes.items() if c)
        w1.calib_augment = lambda img, rng: img  # identity copies: every 'aug' row must equal its 'self' row
        ident = w1.calib_class(v1, model, tf, recorder, Path(roots[ds]) / cls / "train" / "good", dict(TINY_PLAN),
                               torch.device("cpu"), "rawhead", f"{ds}/{cls}")
        names = w1.feature_names("rawhead")  # the stand-in's tapped blocks, not RADIO's
    finally:
        w1.TAP_BLOCKS, w1.calib_augment = saved
    return {"result": result, "rows": rows, "classes": classes, "ident": ident, "names": names}


@needs_torch
def test_calib_rows_are_complete(rehearsal_cal):
    rows, classes = rehearsal_cal["rows"], rehearsal_cal["classes"]
    per_draw = sum(k + (k if k >= 2 else 0) + k * w1.CAL_AUGS for k in TINY_PLAN["k"])  # self + loo + aug
    n_classes = sum(len(c) for c in classes.values())
    assert per_draw == 41 and len(rows) == n_classes * len(TINY_PLAN["draws"]) * per_draw
    assert rehearsal_cal["result"] == {"rows": len(rows), "classes": n_classes}
    names = rehearsal_cal["names"]
    for r in rows:
        assert r["kind"] in w1.CAL_KINDS and all(math.isfinite(float(r[n])) for n in names)
        assert not (r["kind"] == "loo" and int(r["k"]) < 2)


@needs_torch
def test_calib_self_rows_are_zero_and_loo_never_grows_with_k(rehearsal_cal):
    names = rehearsal_cal["names"]
    rows = rehearsal_cal["rows"]
    assert max(abs(float(r[n])) for r in rows if r["kind"] == "self" for n in names) <= 0.01  # registry stop rule
    loo = {(r["dataset"], r["class"], r["draw"], int(r["k"]), int(r["j"])): r for r in rows if r["kind"] == "loo"}
    checked = 0
    for (ds, cls, draw, k, j), r in loo.items():
        if k == 2:  # photo j's nearest other photo among 3 others can only be at least as close as among 1
            r4 = loo[(ds, cls, draw, 4, j)]
            for n in names:
                assert float(r4[n]) <= float(r[n]) + 1e-6, (ds, cls, draw, j, n)
            checked += 1
    assert checked == 2 * len(TINY_PLAN["draws"]) * sum(len(c) for c in rehearsal_cal["classes"].values())
    top = {kind: max(float(r[n]) for r in rows if r["kind"] == kind for n in names) for kind in ("self", "aug")}
    assert top["aug"] > 10 * max(top["self"], 1e-5)  # rotated, cropped, relit copies move the tokens; self does not


@needs_torch
def test_calib_identity_copies_reproduce_the_self_rows(rehearsal_cal):
    ident = rehearsal_cal["ident"]
    self_rows = {(r["draw"], r["k"], r["j"]): r for r in ident if r["kind"] == "self"}
    augs = [r for r in ident if r["kind"] == "aug"]
    assert len(augs) == len(TINY_PLAN["draws"]) * w1.CAL_AUGS * sum(TINY_PLAN["k"])
    for r in augs:
        s = self_rows[(r["draw"], r["k"], r["j"])]
        for n in rehearsal_cal["names"]:
            assert r[n] == pytest.approx(s[n], abs=1e-6), (r["draw"], r["k"], r["j"], n)


def test_cal_notebooks_read_v1s_weights_and_change_only_train_and_mode():
    assert "nanonanite/defectlens-v1-goodphoto" in mk.metadata("cal")["kernel_sources"]
    friend = mk.metadata("cal-smoke", "friend")
    assert "friend/defectlens-v1-weights" in friend["dataset_sources"]
    assert friend["id"] == "friend/defectlens-v1d-cal-smoke"
    text = mk.render("rawhead", "full", "calib")
    changed = [b for a, b in zip(W1.read_text().splitlines(), text.splitlines()) if a != b]
    assert len(changed) == 2 and any(b.startswith('TRAIN = "calib"') for b in changed)
    smoke = mk.render("rawhead", "smoke", "calib")
    assert sum(a != b for a, b in zip(W1.read_text().splitlines(), smoke.splitlines())) == 3


# ------------------------------------------------------------------ EXP-V1g-scorers: the bake-off pass
@pytest.fixture(scope="module")
def rehearsal_sc(rehearsal_b, rehearsal):
    """The scorer worker on the rehearsal's classes with V1's frozen tiny weights (the stand-in has 4 blocks: b18 ->
    block 2 = W1's 'block3' tap, mid -> blocks 0-1; 3 rotations instead of 30 for speed)."""
    tmp, h, build = rehearsal["tmp"], rehearsal["h"], rehearsal["build"]
    tp = _load(PACK_TESTS, "v1d_pack_tests_sc")
    saved = (w1.SC_MID, w1.SC_B18, w1.SC_ROT, w1.SC_B12)
    w1.SC_MID, w1.SC_B18, w1.SC_ROT, w1.SC_B12 = (0, 1), 2, 3, 1
    try:
        roots, zmaps, classes = tp._pack_data(tmp / "e", h)
        args = Namespace(out=str(tmp / "sc"), spec=dict(h.SPEC), plan=dict(TINY_PLAN), cpu=True, tree=None,
                         fm=str(h.FULLMETRICS), v1_weights=str(tmp / "v1_only.pt"), roots=json.dumps(roots),
                         zmaps=json.dumps(zmaps), classes=json.dumps(classes))
        result = w1.scorers_w1(args, w1.patched_v1(V1_FILE, "v1_sc"), builder=build)
    finally:
        w1.SC_MID, w1.SC_B18, w1.SC_ROT, w1.SC_B12 = saved
    return {"tmp": tmp, "result": result, "classes": classes}


@needs_torch
def test_scorers_outputs_are_complete_and_finite(rehearsal_sc):
    np = pytest.importorskip("numpy")
    files = sorted((rehearsal_sc["tmp"] / "sc" / "scores").glob("*.npz"))
    assert len(files) == sum(len(c) for c in rehearsal_sc["classes"].values()) == rehearsal_sc["result"]["classes"]
    for f in files:
        z = np.load(f)
        assert list(z["combos"]) == w1.sc_combos()
        assert list(z["settings"]) == [w1.setting(k, d) for d in TINY_PLAN["draws"] for k in TINY_PLAN["k"]]
        assert z["scores"].shape == (len(z["ids"]), 6, 24, 2) and np.isfinite(z["scores"]).all()
        combos = list(z["combos"])
        for name in ("pca", "lpca"):
            assert (z["scores"][:, :, [c for c, n in enumerate(combos) if n.startswith(name)], :] >= 0).all()
        assert (z["scores"][..., 1] >= z["scores"][..., 0] - 1e-6).all()  # max >= top-1% mean


@needs_torch
def test_scorers_knn_reproduces_w1bs_saved_features(rehearsal_sc):
    np = pytest.importorskip("numpy")
    tmp = rehearsal_sc["tmp"]
    checked = 0
    for f in sorted((tmp / "sc" / "scores").glob("*.npz")):
        ours, theirs = np.load(f), np.load(tmp / "w1b" / "scores" / f.name)
        assert list(ours["ids"]) == list(theirs["ids"])
        cols = {str(s): j for j, s in enumerate(theirs["settings"])}
        combos = list(ours["combos"])
        for j, key in enumerate(str(s) for s in ours["settings"]):
            feats = theirs["feats"][:, cols[key], :]  # [final top1, max, block2 top1, max, block3 top1, max]
            for combo, top1, mx in (("knn/final/v4", 0, 1), ("knn/b18/v4", 4, 5)):
                c = combos.index(combo)
                assert np.allclose(ours["scores"][:, j, c, 0], feats[:, top1], atol=1e-5), (f.name, key, combo)
                assert np.allclose(ours["scores"][:, j, c, 1], feats[:, mx], atol=1e-5), (f.name, key, combo)
                checked += 1
    assert checked == 2 * 6 * len(list((tmp / "sc" / "scores").glob("*.npz")))


def test_sc_notebooks_read_v1s_weights_and_change_only_train_and_mode():
    assert "nanonanite/defectlens-v1-goodphoto" in mk.metadata("sc")["kernel_sources"]
    assert mk.metadata("sc-smoke", "friend")["id"] == "friend/defectlens-v1d-sc-smoke"
    text = mk.render("rawhead", "full", "scorers")
    changed = [b for a, b in zip(W1.read_text().splitlines(), text.splitlines()) if a != b]
    assert len(changed) == 2 and any(b.startswith('TRAIN = "scorers"') for b in changed)


# ------------------------------------------------------------------ EXP-V1j-zt-addon: the transductive track
@pytest.fixture(scope="module")
def rehearsal_zt(rehearsal_b, rehearsal):
    """The zt worker on the rehearsal's classes (a zt_refs.csv ranking each class's test photos in reverse id order),
    plus zt_class on 5 training photos for an exact check (stand-in blocks: b12 -> 1, b18 -> 2, mid -> 0-1; k <= 4)."""
    np = pytest.importorskip("numpy")
    import torch

    tmp, h, build = rehearsal["tmp"], rehearsal["h"], rehearsal["build"]
    tp = _load(PACK_TESTS, "v1d_pack_tests_zt")
    saved = (w1.SC_MID, w1.SC_B18, w1.SC_B12, w1.ZT_K, w1.ZT_CHUNK)
    w1.SC_MID, w1.SC_B18, w1.SC_B12, w1.ZT_K = (0, 1), 2, 1, (1, 2, 4)
    try:
        roots, zmaps, classes = tp._pack_data(tmp / "e", h)
        rows = []
        for ds, cl in classes.items():
            for cls in cl:
                ids = [str(i) for i in np.load(tmp / "w1b" / "scores" / f"{ds}__{cls}.npz")["ids"]][::-1][:5]
                rows += [{"dataset": ds, "class": cls, "rank": r, "id": i, "label": 0, "score_k0": 0.0}
                         for r, i in enumerate(ids)]
        with open(tmp / "zt_refs.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        v1 = w1.patched_v1(V1_FILE, "v1_zt")
        args = Namespace(out=str(tmp / "zt"), spec=dict(h.SPEC), cpu=True, tree=None, fm=str(h.FULLMETRICS),
                         v1_weights=str(tmp / "v1_only.pt"), zt_refs=str(tmp / "zt_refs.csv"),
                         roots=json.dumps(roots), zmaps=json.dumps(zmaps), classes=json.dumps(classes))
        result = w1.zt_w1(args, v1, builder=build)
        model, decoder, predictor, compare, tf = build(dict(h.SPEC))
        v1.load_trainable(torch.load(tmp / "v1_only.pt", map_location="cpu"), model, decoder, predictor, compare)
        for m in (model, decoder, predictor, compare):
            m.eval()
        recorder = w1.TapRecorder(model, w1.sc_taps())
        ds, cls = next((d, c[0]) for d, c in classes.items() if c)
        photos = sorted(w1.image_files(Path(roots[ds]) / cls / "train" / "good"))[:5]
        keys, feats = w1.zt_class(v1, model, tf, recorder, photos, [0, 1, 2, 3, 4], torch.device("cpu"))
        enc = {j: w1.sc_encode(v1, model, tf, recorder, [photos[j]], torch.device("cpu")) for j in (0, 1)}
        views1 = [w1.sc_encode(v1, model, tf, recorder, [photos[1]], torch.device("cpu"), rot90=a // 90)
                  for a in w1.RIGHT]
        q = w1.sc_unit(enc[0]["final"][0], "final").float()
        bank = w1.sc_unit(torch.cat([v["final"][0] for v in views1]), "final").float()
        direct = float((1.0 - (q @ bank.T).max(dim=1).values).max())
        many = photos * 4  # 20 photos: three chunks of 8 vs one chunk of 64
        w1.ZT_CHUNK = 8
        _, chunked = w1.zt_class(v1, model, tf, recorder, many, [0, 1, 2, 3, 4], torch.device("cpu"))
        w1.ZT_CHUNK = 64
        _, whole = w1.zt_class(v1, model, tf, recorder, many, [0, 1, 2, 3, 4], torch.device("cpu"))
    finally:
        w1.SC_MID, w1.SC_B18, w1.SC_B12, w1.ZT_K, w1.ZT_CHUNK = saved
    return {"tmp": tmp, "result": result, "classes": classes, "keys": keys, "feats": feats, "direct": direct,
            "chunked": chunked, "whole": whole}


@needs_torch
def test_zt_outputs_are_complete_and_never_grow_with_k(rehearsal_zt):
    np = pytest.importorskip("numpy")
    files = sorted((rehearsal_zt["tmp"] / "zt" / "scores").glob("*.npz"))
    assert len(files) == sum(len(c) for c in rehearsal_zt["classes"].values()) == rehearsal_zt["result"]["classes"]
    for f in files:
        z = np.load(f)
        assert list(z["settings"]) == ["zt|1|", "zt|2|", "zt|4|"] and list(z["feat_names"]) == w1.zt_names()
        assert z["feats"].shape == (len(z["ids"]), 3, 8) and np.isfinite(z["feats"]).all()
        assert (np.diff(z["feats"], axis=1) <= 1e-6).all()  # nested references: the minimum can only fall


@needs_torch
def test_zt_never_uses_the_photo_itself(rehearsal_zt):
    assert rehearsal_zt["keys"] == ["zt|1|", "zt|2|", "zt|4|"]
    final_max = w1.zt_names().index("final_max")
    # photo 0 is the most normal one: at k = 1 its reference must be photo 1, not itself
    assert float(rehearsal_zt["feats"][0, 0, final_max]) == pytest.approx(rehearsal_zt["direct"], abs=1e-6)


def test_zt_notebooks_read_the_pack_and_v1s_weights():
    meta = mk.metadata("zt", "friend")
    assert "nanonanite/defectlens-v1c-pack" in meta["kernel_sources"]
    assert "friend/defectlens-v1-weights" in meta["dataset_sources"] and meta["id"] == "friend/defectlens-v1d-zt"
    assert "nanonanite/defectlens-v1c-pack" not in mk.metadata("sc")["kernel_sources"]
    text = mk.render("rawhead", "full", "zt")
    changed = [b for a, b in zip(W1.read_text().splitlines(), text.splitlines()) if a != b]
    assert len(changed) == 2 and any(b.startswith('TRAIN = "zt"') for b in changed)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_pinned_one_picks_the_merged_file_among_per_gpu_copies(tmp_path):
    # regression (zt smoke v3, 2026-12-10): the pack run's output holds v1c/zt_refs.csv plus partial w0/ and w1/ copies
    merged = _write(tmp_path / "v1c/zt_refs.csv", "dataset,class,rank,id\nall\n")
    _write(tmp_path / "v1c/w0/zt_refs.csv", "dataset,class,rank,id\nvisa+mpdd\n")
    _write(tmp_path / "v1c/w1/zt_refs.csv", "dataset,class,rank,id\nmvtec+btad\n")
    found = list(tmp_path.rglob("zt_refs.csv"))
    assert len(found) == 3
    assert w1.pinned_one(found, w1.sha256_of(merged), "refs") == merged


def test_pinned_one_refuses_when_no_copy_matches(tmp_path):
    a = _write(tmp_path / "a/zt_refs.csv", "x\n")
    b = _write(tmp_path / "b/zt_refs.csv", "y\n")
    with pytest.raises(RuntimeError, match="pinned SHA-256"):
        w1.pinned_one([a, b], hashlib.sha256(b"z\n").hexdigest(), "refs")


def test_pinned_one_refuses_an_empty_list():
    with pytest.raises(RuntimeError, match="no refs"):
        w1.pinned_one([], "0" * 64, "refs")


def test_pinned_one_is_deterministic_for_identical_copies(tmp_path):
    b = _write(tmp_path / "b/zt_refs.csv", "same\n")
    a = _write(tmp_path / "a/zt_refs.csv", "same\n")
    sha = w1.sha256_of(a)
    assert w1.pinned_one([b, a], sha, "refs") == a == w1.pinned_one([a, b], sha, "refs")


def test_the_real_pack_output_yields_the_pinned_refs():
    # the pinned hash must match exactly one of the downloaded pack run's three copies (skipped where outputs are absent)
    pack = ROOT / "outputs/enhance/v1c/full-v2/v1c"
    if not (pack / "zt_refs.csv").exists():
        pytest.skip("pack run outputs not downloaded")
    found = list(pack.rglob("zt_refs.csv"))
    assert len(found) == 3
    assert w1.pinned_one(found, w1.ZT_REFS_SHA256, "refs") == pack / "zt_refs.csv"


def test_zt_orchestrator_selects_refs_by_hash_not_by_count():
    src = W1.read_text()
    assert 'pinned_one(list(inp.rglob("zt_refs.csv")), ZT_REFS_SHA256' in src
    assert 'single([p for p in inp.rglob("zt_refs.csv")]' not in src


@needs_torch
def test_zt_chunks_change_nothing(rehearsal_zt):
    # regression (zt full run v1, 2026-12-10): BTAD 03 encoded at once ran out of host RAM; chunks must be bit-identical
    np = pytest.importorskip("numpy")
    chunked, whole = rehearsal_zt["chunked"], rehearsal_zt["whole"]
    assert chunked.shape == whole.shape == (20, 3, 8) and np.isfinite(whole).all()
    assert np.array_equal(chunked, whole)
    assert np.array_equal(whole[:5], rehearsal_zt["feats"])  # the first 5 photos are the 5-photo class itself


def test_zt_chunk_must_keep_sc_encodes_batches(monkeypatch):
    monkeypatch.setattr(w1, "ZT_CHUNK", 12)
    with pytest.raises(ValueError, match="multiple of"):
        w1.zt_class(None, None, None, None, [], list(range(9)), None)


def test_zt_chunk_is_a_multiple_of_eight_and_small():
    assert w1.ZT_CHUNK % 8 == 0 and 8 <= w1.ZT_CHUNK <= 128
