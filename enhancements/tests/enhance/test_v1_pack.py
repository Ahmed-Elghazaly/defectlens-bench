"""Tests for V1's test-time pack notebook (experiments/enhance/v1_goodphoto/pack/; registry EXP-V1c-pack).

What is checked: the code copied from the V1b confirmation stays identical; the constants agree with V1 and V1b; the
new pieces do what their docstrings say (resized transform, rotation, bank views, zt's choice of good photos, setting
keys, averages, summaries, the parity gate, merging); and CPU rehearsals with a tiny RADIO stand-in show that the
pack's base rows are V1's own evaluation rows exactly, that zt never uses a photo as its own good photo, that rot12
with only the right angles and s1024 at V1's own size give base's numbers, and that every output file is complete.
"""

from __future__ import annotations

import ast
import base64
import csv
import hashlib
import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "experiments/enhance/v1_goodphoto/pack/pack.py"
MAKE = ROOT / "experiments/enhance/v1_goodphoto/pack/make_kernel.py"
KAGGLE = ROOT / "experiments/enhance/v1_goodphoto/pack/kaggle"
CONFIRM = ROOT / "experiments/enhance/v1_goodphoto/confirm/confirm.py"
V1_FILE = ROOT / "experiments/enhance/v1_goodphoto/train_eval/main.py"
V1_HELPERS = ROOT / "tests/enhance/test_v1_train_eval.py"
V1_ROWS = ROOT / "outputs/enhance/v1/full-v3/v1/metrics_image.csv"
COPIED = ("sha256_of", "single", "extract_tar", "extract_zip", "prepare_mvtec", "prepare_btad", "image_files",
          "check_ids", "normal_train_dir", "load_v1", "patched_v1", "_link", "btad_view")
TINY_BIG = {"image_size": 48, "grid": 6, "map": 12}  # TinyRadio: patch 8, so 48 px -> 6 x 6 tokens
TINY_PLAN = {"draws": [42, 43], "k_base": [1, 2, 4, 8], "k_rot": [1, 2], "k_big": [1, 2], "k_zt": [1, 2, 4, 8]}


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pk = _load(PACK, "v1c_pack")
mk = _load(MAKE, "v1c_make_kernel")
cf = _load(CONFIRM, "v1c_confirm")


def _functions(path: Path) -> dict[str, str]:
    src = path.read_text()
    return {n.name: ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}


# ------------------------------------------------------------------ copies, pins, constants
def test_copied_confirm_functions_are_identical():
    ours, theirs = _functions(PACK), _functions(CONFIRM)
    for name in COPIED:
        assert ours[name] == theirs[name], name


def test_constants_agree_with_v1_and_v1b():
    v1 = pk.load_v1(V1_FILE, "v1_for_pack_constants")
    for name in ("MVTEC_TAR_SHA256", "BTAD_ZIP_SHA256", "V1_FILE_SHA256", "V1_RUN", "NORMAL_DIRS", "IMAGE_EXT"):
        assert getattr(pk, name) == getattr(cf, name), name
    assert pk.IMAGE_EXT == v1.IMAGE_EXT
    assert tuple(pk.DRAWS) == tuple(v1.DRAW_SEEDS)
    assert pk.RIGHT == tuple(90 * r for r in v1.TEST_ROT90)  # base's views are V1's views, in V1's order
    assert pk.PIXEL_DRAW == v1.PIXEL_SEED and pk.PIXEL_K == tuple(v1.PIXEL_K)
    assert {k for k in v1.K_LIST if k > 0} <= set(pk.K_BASE) and max(pk.K_ROT) <= max(pk.K_BASE)
    assert set(pk.RIGHT) <= set(pk.ROT_ANGLES) and len(pk.ROT_ANGLES) == 12
    assert pk.BIG["grid"] * 16 == pk.BIG["image_size"] and pk.BIG["map"] == 2 * pk.BIG["grid"]  # RADIO patch 16
    assert v1.SPEC["map"] == 2 * v1.SPEC["grid"]  # the same map/grid ratio as V1
    assert sorted(ds for share in pk.GPU_DATASETS.values() for ds in share) == sorted(pk.DATASETS)
    assert pk.PLAN == {"draws": list(pk.DRAWS), "k_base": list(pk.K_BASE), "k_rot": list(pk.K_ROT),
                       "k_big": list(pk.K_BIG), "k_zt": list(pk.K_ZT)}


@pytest.mark.skipif(not V1_ROWS.exists(), reason="V1 run v3 outputs are git-ignored and not on this machine")
def test_v1_rows_pin_is_run_v3_and_has_every_dev_row():
    assert hashlib.sha256(V1_ROWS.read_bytes()).hexdigest() == pk.V1_ROWS_SHA256
    rows = pk.read_rows(V1_ROWS)
    assert len(rows) == 18 * 16  # 6 MPDD + 12 VisA classes x (k = 0 once + k = 1, 2, 4 x 5 draws)
    assert {r["dataset"] for r in rows} == {"mpdd", "visa"} and {r["seed"] for r in rows if r["k"] == "0"} == {""}


# ------------------------------------------------------------------ small pieces
def test_resized_transform_changes_only_the_size_v1_and_v2():
    import torchvision.transforms as T1
    import torchvision.transforms.v2 as T2
    from PIL import Image

    img = Image.new("RGB", (60, 40))
    for T in (T1, T2):
        tf = T.Compose([T.Resize((32, 32)), T.ToTensor()])
        big = pk.resized_transform(tf, 48)
        assert tuple(big(img).shape) == (3, 48, 48) and tuple(tf(img).shape) == (3, 32, 32)
        assert [type(t) for t in big.transforms] == [type(t) for t in tf.transforms]
    with pytest.raises(RuntimeError, match="one Resize"):
        pk.resized_transform(T1.Compose([T1.ToTensor()]), 48)
    with pytest.raises(RuntimeError, match="one Resize"):
        pk.resized_transform(T1.Compose([T1.Resize(8), T1.Resize(16), T1.ToTensor()]), 48)


def test_rotate_photo_keeps_size_and_blackens_corners():
    import numpy as np
    from PIL import Image

    img = Image.fromarray(np.full((40, 60, 3), 200, dtype=np.uint8))
    same = np.asarray(pk.rotate_photo(img, 0))
    assert same.shape == (40, 60, 3) and (same == 200).all()
    turned = np.asarray(pk.rotate_photo(img, 30))
    assert turned.shape == (40, 60, 3)
    assert (turned[0, 0] == 0).all() and (turned[20, 30] == 200).all()  # black corner, unchanged centre


def test_zt_refs_excludes_the_photo_itself():
    order = [3, 1, 0, 2]
    assert pk.zt_refs(order, 1, 2) == [3, 0]  # photo 1 is among the most normal: the next one replaces it
    assert pk.zt_refs(order, 2, 2) == [3, 1]  # photo 2 is not: the first two
    assert pk.zt_refs(order, 3, 1) == [1]
    assert pk.zt_refs(order, 0, 10) == [3, 1, 2]  # never more than the other photos


def test_setting_keys_order_and_row_heads():
    keys = [pk.setting("zt", 1, None), pk.setting("base", 1, 43), pk.setting("pack", 2, 42),
            pk.setting("base", 0, None), pk.setting("s1024", 1, 42), pk.setting("base", 1, 42)]
    assert keys[0] == "zt|1|" and keys[1] == "base|1|43"
    assert sorted(keys, key=pk.order_key) == ["base|0|", "base|1|42", "base|1|43", "s1024|1|42", "pack|2|42", "zt|1|"]
    assert pk.row_head("visa", "candle", "base|0|") == {"dataset": "visa", "class": "candle", "variant": "base",
                                                         "k": 0, "seed": ""}
    assert pk.row_head("visa", "candle", "rot12|4|45")["seed"] == "45"


def test_combo_keys_and_scores_are_exact_means():
    import numpy as np

    scores = {"base|0|": np.array([0.2, 0.4]), "s1024|0|": np.array([0.6, 0.0]), "base|1|42": np.array([0.1, 0.3]),
              "s1024|1|42": np.array([0.5, 0.5]), "rot12|1|42": np.array([0.9, 0.7]), "rot12|2|42": np.array([1.0, 1.0])}
    assert pk.combo_keys(scores) == ["size2|0|", "size2|1|42", "pack|1|42"]  # rot12|2|42 has no s1024 partner
    pk.add_combo_scores(scores)
    assert np.allclose(scores["size2|0|"], [0.4, 0.2]) and np.allclose(scores["size2|1|42"], [0.3, 0.4])
    assert np.allclose(scores["pack|1|42"], [0.7, 0.6]) and "pack|2|42" not in scores


def _helpers():
    return _load(V1_HELPERS, "v1_test_helpers_for_pack")


def _fm(h):
    return _load(h.FULLMETRICS, "fullmetrics_for_pack")


def test_map_256_averages_the_two_sizes():
    import torch

    h = _helpers()
    if not h.FULLMETRICS.exists():
        pytest.skip("the owner's shared evaluator is not on this machine")
    fm = _fm(h)
    maps = {"base|1|42": [torch.full((1, 8, 8), 0.2), torch.full((1, 8, 8), 0.4)],
            "s1024|1|42": [torch.full((1, 12, 12), 0.6), torch.full((1, 12, 12), 0.8)]}
    combo = pk.map_256(fm, maps, "size2|1|42")
    assert tuple(combo.shape) == (2, 256, 256) and combo.dtype == torch.float32
    assert torch.allclose(combo[0], torch.full((256, 256), 0.4), atol=1e-3)
    assert torch.allclose(combo[1], torch.full((256, 256), 0.6), atol=1e-3)
    assert torch.equal(pk.map_256(fm, maps, "base|1|42"), fm.to_map_size(torch.cat(maps["base|1|42"])).float())


def _row(ds, cls, variant, k, seed, auroc):
    return {"dataset": ds, "class": cls, "variant": variant, "k": str(k), "seed": seed, "I-AUROC": str(auroc)}


def test_dataset_means_and_summary_exact():
    rows = [_row("mpdd", "a", "base", 1, "42", 80), _row("mpdd", "b", "base", 1, "42", 90),  # draw 42: 85
            _row("mpdd", "a", "base", 1, "43", 70), _row("mpdd", "b", "base", 1, "43", 80),  # draw 43: 75
            _row("visa", "c", "base", 1, "42", 60), _row("visa", "c", "base", 1, "43", 70),
            _row("mpdd", "a", "zt", 2, "", 50), _row("mpdd", "b", "zt", 2, "", 70)]
    means = pk.dataset_means(rows)
    assert means[("mpdd", "base", 1)] == 80 and means[("visa", "base", 1)] == 65 and means[("mpdd", "zt", 2)] == 60
    summary = pk.summarise_pack(rows)
    assert summary["means"]["mpdd"]["base"]["1"] == 80
    assert summary["dev_mpdd_visa"] == {"base|1": 72.5}  # zt|2 is missing on VisA, so it has no dev mean
    assert summary["all_four"] == {}  # no setting on all four datasets


def test_parity_with_v1_exact_tolerance_and_no_overlap():
    v1_rows = [{"dataset": "visa", "class": "candle", "k": "0", "seed": "", "I-AUROC": "90.0"},
               {"dataset": "visa", "class": "candle", "k": "1", "seed": "42", "I-AUROC": "91.0"},
               {"dataset": "mpdd", "class": "tubes", "k": "1", "seed": "42", "I-AUROC": "70.0"}]
    ours = [{"dataset": "visa", "class": "candle", "variant": "base", "k": 0, "seed": "", "I-AUROC": 90.0},
            {"dataset": "visa", "class": "candle", "variant": "base", "k": 1, "seed": "42", "I-AUROC": 91.04},
            {"dataset": "visa", "class": "candle", "variant": "rot12", "k": 1, "seed": "42", "I-AUROC": 99.0}]
    par = pk.parity_with_v1(ours, v1_rows)
    assert par["n"] == 2 and abs(par["max_abs"] - 0.04) < 1e-9 and par["ok"] is True
    assert par["worst"] == "visa/candle/1/42"
    ours[1]["I-AUROC"] = 91.06
    assert pk.parity_with_v1(ours, v1_rows)["ok"] is False
    empty = pk.parity_with_v1([], v1_rows)
    assert empty["n"] == 0 and empty["ok"] is False and empty["max_abs"] != empty["max_abs"]  # NaN: nothing compared


def test_merge_workers_concatenates_and_writes(tmp_path):
    v1 = pk.load_v1(V1_FILE, "v1_for_merge")
    for w, n in (("w0", 2), ("w1", 3)):
        (tmp_path / w).mkdir()
        v1.write_rows(tmp_path / w / "timing.csv", [{"dataset": w, "class": str(i)} for i in range(n)])
    rows = pk.merge_workers(tmp_path, "timing.csv", v1.write_rows)
    assert [r["dataset"] for r in rows] == ["w0"] * 2 + ["w1"] * 3
    assert pk.read_rows(tmp_path / "timing.csv") == rows


def test_worker_parses_defaults_and_uses_patched_v1(monkeypatch):
    seen = {}

    def fake(args, v1, builder=None):
        seen.update(args=args, v1=v1)
        return {"ok": 1}

    monkeypatch.setenv("V1C_V1_MAIN", str(V1_FILE))
    monkeypatch.setattr(pk, "pack_worker", fake)
    pk.worker(["--role", "pack", "--out", "o", "--fm", "f", "--weights", "w", "--roots", "{}", "--zmaps", "{}",
               "--classes", "{}"])
    args, v1 = seen["args"], seen["v1"]
    assert json.loads(args.spec) == v1.SPEC and json.loads(args.big) == pk.BIG and json.loads(args.plan) == pk.PLAN
    assert v1.check_ids is pk.check_ids and args.cpu is False


# ------------------------------------------------------------------ the Kaggle copy
def test_render_embeds_v1_and_sets_mode_only():
    template = PACK.read_text().splitlines()
    for mode in ("smoke", "full"):
        lines = mk.render(mode).splitlines()
        assert len(lines) == len(template)
        changed = [i for i, (a, b) in enumerate(zip(template, lines, strict=True)) if a != b]
        assert len(changed) == (2 if mode == "smoke" else 1)
        b64_line = next(line for line in lines if line.startswith("V1_SOURCE_B64 = "))
        assert base64.b64decode(b64_line.split('"')[1]) == V1_FILE.read_bytes()
    with pytest.raises(ValueError):
        mk.render("fast")


def test_rendered_copy_decodes_to_the_pinned_file(tmp_path):
    copy = tmp_path / "main.py"
    copy.write_text(mk.render("smoke"))
    mod = _load(copy, "v1c_rendered")
    assert hashlib.sha256(base64.b64decode(mod.V1_SOURCE_B64)).hexdigest() == mod.V1_FILE_SHA256
    assert mod.MODE == "smoke"


@pytest.mark.skipif(not (KAGGLE / "main.py").exists(), reason="Kaggle copy not generated yet")
def test_committed_kaggle_copy_is_what_make_kernel_writes():
    text = (KAGGLE / "main.py").read_text()
    mode = "smoke" if 'MODE = "smoke"' in text else "full"
    assert text == mk.render(mode)
    assert json.loads((KAGGLE / "kernel-metadata.json").read_text()) == mk.METADATA


def test_metadata_sources_cover_every_input_the_notebook_reads():
    assert mk.METADATA["id"] == "nanonanite/defectlens-v1c-pack" and mk.METADATA["enable_internet"] == "true"
    assert set(mk.METADATA["kernel_sources"]) == {
        f"nanonanite/{pk.V1_RUN['kernel']}", "nanonanite/anomalyvfm-repro-weights", "nanonanite/anomalyvfm-repro-gpu8",
        "nanonanite/adaptclip-repro-data", "nanonanite/adaptclip-repro-data2"}
    assert mk.METADATA["dataset_sources"] == ["nanonanite/anomalyvfm-repro-code"]
    v1_meta = json.loads((V1_FILE.parent / "kernel-metadata.json").read_text())
    assert mk.METADATA["machine_shape"] == v1_meta["machine_shape"]  # 2 x T4, the GPU V1 was measured on


# ------------------------------------------------------------------ CPU rehearsals with V1's real code
torch_available = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchvision") is not None
needs_torch = pytest.mark.skipif(not torch_available, reason="torch/torchvision not installed")


def _maps_file(folder: Path, cls: str, ids, labels, masks, rng):
    import numpy as np

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{cls}.npz"
    masks = np.stack(masks)
    np.savez(path, ids=np.array(ids, dtype=str), labels=np.array(labels, dtype=np.uint8),
             scores=rng.uniform(0.3, 0.7, len(ids)).astype(np.float32),
             maps=rng.uniform(0, 1, masks.shape).astype(np.float16), masks=np.packbits(masks, axis=-1))
    (folder / "MAPS_MANIFEST.json").write_text(json.dumps({"classes": {cls: {
        "file": path.name, "n": len(ids), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}}))


def _pack_data(tmp_path: Path, h):
    """An MPDD-layout class (bracket: train/good, test/good + hole, .png) and a BTAD-layout class (01: train/ok,
    test/ok + ko, .bmp, read through btad_view as on Kaggle): 9 good training photos, 5 + 5 test photos each."""
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(11)
    spec = {"mpdd": ("bracket", "good", ("good", "hole"), ".png"), "btad": ("01", "ok", ("ok", "ko"), ".bmp")}
    roots, zmaps = {}, {}
    for ds, (cls, normal, subs, ext) in spec.items():
        base = tmp_path / ds / ("BTech_Dataset_transformed" if ds == "btad" else "MPDD")
        for i in range(9):
            p = base / cls / "train" / normal / f"{i:03d}{ext}"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(h._photo(rng, False)[0]).save(p)
        ids, labels, masks = [], [], []
        for sub in subs:
            y = int(sub != normal)
            for i in range(5):
                img, mask = h._photo(rng, y == 1)
                p = base / cls / "test" / sub / f"{i:03d}{ext}"
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(img).save(p)
                ids.append(f"/{cls}/test/{sub}/{i:03d}{ext}")
                labels.append(y)
                masks.append(np.kron(mask, np.ones((4, 4), dtype=bool)))
        _maps_file(tmp_path / "p7" / ds, cls, ids, labels, masks, rng)
        zmaps[ds] = str(tmp_path / "p7" / ds)
        roots[ds] = str(pk.btad_view(base, tmp_path / "btad_view") if ds == "btad" else base)
    return roots, zmaps, {"mpdd": ["bracket"], "btad": ["01"]}


def _seeded(h):
    """tiny_builder with a fixed torch seed: TinyRadio's frozen patch embedding is random and not saved with V1's
    trainable weights (RADIO's comes from its checkpoint), so two evaluations must build the same one."""
    import torch

    def build(spec):
        torch.manual_seed(0)
        return h.tiny_builder(spec)

    return build


@pytest.fixture(scope="module")
def rehearsal(tmp_path_factory):
    """Tiny V1 trained once with V1's train_worker, the two classes above, V1's own evaluation of them (k = 0, 1, 2,
    4; draws 42, 43) and the pack's evaluation (TINY_PLAN)."""
    if not torch_available:
        pytest.skip("torch/torchvision not installed")
    h = _helpers()
    if not (h.UPSTREAM.exists() and h.FULLMETRICS.exists()):
        pytest.skip("AnomalyVFM upstream tree or the shared evaluator is not on this machine")
    tmp = tmp_path_factory.mktemp("pack")
    h.v1.train_worker(h._train_args(tmp / "t", tmp / "t" / "out"), builder=h.tiny_builder)
    weights = tmp / "t" / "out" / "v1_trainable.pt"
    roots, zmaps, classes = _pack_data(tmp / "e", h)
    v1 = pk.patched_v1(V1_FILE, "v1_pack_rehearsal")
    common = {"spec": dict(h.SPEC), "cpu": True, "tree": None, "fm": str(h.FULLMETRICS), "weights": str(weights),
              "roots": json.dumps(roots), "zmaps": json.dumps(zmaps), "classes": json.dumps(classes)}
    v1.eval_worker(Namespace(out=str(tmp / "v1"), seeds=json.dumps([42, 43]), k_list=json.dumps([0, 1, 2, 4]),
                             **common), builder=_seeded(h))
    result = pk.pack_worker(Namespace(out=str(tmp / "pack"), big=dict(TINY_BIG), plan=dict(TINY_PLAN), **common), v1,
                            builder=_seeded(h))
    return {"h": h, "tmp": tmp, "v1": v1, "weights": weights, "roots": roots, "zmaps": zmaps, "classes": classes,
            "result": result}


@needs_torch
def test_rehearsal_base_rows_are_v1s_own_rows_exactly(rehearsal):
    tmp = rehearsal["tmp"]
    v1_rows, ours = pk.read_rows(tmp / "v1" / "metrics_image.csv"), pk.read_rows(tmp / "pack" / "metrics_image.csv")
    base = {(r["dataset"], r["class"], r["k"], r["seed"]): r for r in ours if r["variant"] == "base"}
    assert len(v1_rows) == 2 * (1 + 3 * 2)
    for r in v1_rows:
        mine = base[(r["dataset"], r["class"], r["k"], r["seed"])]
        for m in pk.IMAGE_METRICS:
            assert float(mine[m]) == float(r[m]), (r["dataset"], r["class"], r["k"], r["seed"], m)
    par = pk.parity_with_v1(ours, v1_rows)
    assert par["ok"] and par["n"] == len(v1_rows) and par["max_abs"] == 0.0
    v1_pix = pk.read_rows(tmp / "v1" / "metrics_pixel.csv")
    our_pix = {(r["dataset"], r["class"], r["k"], r["seed"]): r for r in pk.read_rows(tmp / "pack" / "metrics_pixel.csv")
               if r["variant"] == "base"}
    assert len(v1_pix) == 2 * 3
    for r in v1_pix:
        mine = our_pix[(r["dataset"], r["class"], r["k"], r["seed"])]
        for m in pk.PIXEL_METRICS:
            assert float(mine[m]) == float(r[m]), (r["class"], r["k"], m)


@needs_torch
def test_rehearsal_outputs_are_complete(rehearsal):
    import numpy as np

    tmp = rehearsal["tmp"]
    rows = pk.read_rows(tmp / "pack" / "metrics_image.csv")
    per_class = {}
    for r in rows:
        per_class.setdefault((r["dataset"], r["class"]), []).append((r["variant"], r["k"], r["seed"]))
    want = ([("base", "0", "")] + [("base", str(k), str(d)) for d in (42, 43) for k in (1, 2, 4, 8)]
            + [("rot12", str(k), str(d)) for d in (42, 43) for k in (1, 2)]
            + [("s1024", "0", "")] + [("s1024", str(k), str(d)) for d in (42, 43) for k in (1, 2)]
            + [("size2", "0", "")] + [("size2", str(k), str(d)) for d in (42, 43) for k in (1, 2)]
            + [("pack", str(k), str(d)) for d in (42, 43) for k in (1, 2)]
            + [("zt", str(k), "") for k in (1, 2, 4, 8)])
    assert set(per_class) == {("mpdd", "bracket"), ("btad", "01")}
    for got in per_class.values():
        assert sorted(got) == sorted(want) and len(got) == len(want) == 31
    assert all(0 <= float(r["I-AUROC"]) <= 100 for r in rows)
    pix = pk.read_rows(tmp / "pack" / "metrics_pixel.csv")
    pix_settings = sorted({(r["variant"], r["k"], r["seed"]) for r in pix})
    assert pix_settings == sorted([("base", "0", ""), ("base", "1", "42"), ("base", "4", "42"), ("rot12", "1", "42"),
                                   ("s1024", "0", ""), ("s1024", "1", "42"), ("size2", "0", ""),
                                   ("size2", "1", "42"), ("pack", "1", "42"), ("zt", "1", ""), ("zt", "4", "")])
    assert len(pix) == 2 * len(pix_settings)
    for ds, cls in (("mpdd", "bracket"), ("btad", "01")):
        z = np.load(tmp / "pack" / "scores" / f"{ds}__{cls}.npz")
        assert z["scores"].shape == (10, 31) and not np.isnan(z["scores"]).any()
        assert list(z["settings"]) == sorted(z["settings"], key=pk.order_key) and len(z["ids"]) == 10
        settings = list(z["settings"])
        size2, base0, big0 = (z["scores"][:, settings.index(s)] for s in ("size2|0|", "base|0|", "s1024|0|"))
        assert np.allclose(size2, (base0 + big0) / 2, atol=1e-6)
    zt = pk.read_rows(tmp / "pack" / "zt_refs.csv")
    assert len(zt) == 2 * 9 and [r["rank"] for r in zt[:9]] == [str(i) for i in range(9)]
    scores = [float(r["score_k0"]) for r in zt[:9]]
    assert scores == sorted(scores)  # most normal first
    timing = pk.read_rows(tmp / "pack" / "timing.csv")
    assert [(r["dataset"], r["class"], r["n_test"]) for r in timing] == [("mpdd", "bracket", "10"), ("btad", "01", "10")]
    assert rehearsal["result"] == {"image_rows": 62, "pixel_rows": 22, "classes": 2}


def _class_inputs(rehearsal, ds="mpdd", cls="bracket"):
    """Model parts with V1's trained weights and one class's test photos, for calling class_settings directly."""
    import numpy as np
    import torch

    h, v1 = rehearsal["h"], rehearsal["v1"]
    model, decoder, predictor, compare, tf = _seeded(h)(dict(h.SPEC))
    v1.load_trainable(torch.load(rehearsal["weights"], map_location="cpu"), model, decoder, predictor, compare)
    for m in (model, decoder, predictor, compare):
        m.eval()
    fm = _load(h.FULLMETRICS, "fullmetrics_for_class_inputs")
    folder = Path(rehearsal["zmaps"][ds])
    z = fm.load_maps(folder / json.loads((folder / "MAPS_MANIFEST.json").read_text())["classes"][cls]["file"])
    root = Path(rehearsal["roots"][ds])
    paths = v1.check_ids(root, cls, z["ids"], z["labels"])
    parts = (model, decoder, predictor, compare, tf, pk.resized_transform(tf, TINY_BIG["image_size"]))
    return v1, parts, paths, root / cls / "train" / "good", np.asarray(z["labels"])


@needs_torch
def test_zt_never_uses_the_photo_itself(rehearsal):
    import torch

    v1, parts, paths, train_dir, _ = _class_inputs(rehearsal)
    h = rehearsal["h"]
    spec, big = dict(h.SPEC), dict(h.SPEC, **TINY_BIG)
    plan = dict(TINY_PLAN, draws=[42])
    scores, feats, _, top = pk.class_settings(v1, parts, paths, train_dir, spec, big, torch.device("cpu"), plan)
    model, _, predictor, compare, tf, _ = parts
    summ, toks = v1.encode(model, tf, paths, torch.device("cpu"))
    g, d = spec["grid"], spec["feat"]
    for i in (top[0], top[1], top[-1]):  # inside the k = 1 set, inside k = 2, and outside both
        chosen = pk.zt_refs([int(j) for j in scores["base|0|"].argsort(kind="stable")], i, 1)
        assert i not in chosen
        bank = torch.cat([pk.encode_view(v1, model, tf, paths[chosen[0]], a, torch.device("cpu")) for a in pk.RIGHT])
        want, parts_i = pk.score_one(v1, compare, predictor, summ[i:i + 1], toks[i].T.reshape(1, d, g, g), bank,
                                     torch.device("cpu"))
        assert scores["zt|1|"][i] == want and list(feats["zt|1|"][i]) == pytest.approx(parts_i)


@needs_torch
def test_rot12_with_only_right_angles_and_s1024_at_v1_size_give_base(rehearsal, monkeypatch):
    import numpy as np
    import torch

    v1, parts, paths, train_dir, _ = _class_inputs(rehearsal, "btad", "01")
    h = rehearsal["h"]
    spec = dict(h.SPEC)
    monkeypatch.setattr(pk, "ROT_ANGLES", pk.RIGHT)  # rot12's bank must then be base's bank of the same photos
    monkeypatch.setattr(pk, "CHUNK", 3)  # several 1024 px chunks, the last one short
    same = (parts[0], parts[1], parts[2], parts[3], parts[4], pk.resized_transform(parts[4], spec["image_size"]))
    big = dict(spec)  # s1024 at V1's own size: the same numbers as base, through the chunked path
    plan = dict(TINY_PLAN, draws=[42, 43])
    scores, _, maps, _ = pk.class_settings(v1, same, paths, train_dir, spec, big, torch.device("cpu"), plan)
    for d in (42, 43):
        for k in (1, 2):
            assert np.array_equal(scores[f"rot12|{k}|{d}"], scores[f"base|{k}|{d}"]), (k, d)
            assert np.allclose(scores[f"s1024|{k}|{d}"], scores[f"base|{k}|{d}"], atol=1e-6), (k, d)
    assert np.allclose(scores["s1024|0|"], scores["base|0|"], atol=1e-6)
    assert torch.allclose(torch.cat(maps["s1024|1|42"]), torch.cat(maps["base|1|42"]), atol=1e-5)


@needs_torch
def test_rot12_views_add_rotated_photos(rehearsal):
    """With the real 12 angles the rot12 bank holds more views, so its scores differ from base's; its k = 1 score
    equals a score computed from the 12 views built by hand."""
    import torch

    v1, parts, paths, train_dir, _ = _class_inputs(rehearsal)
    h = rehearsal["h"]
    spec, big = dict(h.SPEC), dict(h.SPEC, **TINY_BIG)
    plan = dict(TINY_PLAN, draws=[42])
    scores, _, _, _ = pk.class_settings(v1, parts, paths, train_dir, spec, big, torch.device("cpu"), plan)
    model, _, predictor, compare, tf, _ = parts
    photo = v1.pick_references(train_dir, 42, 1)[0]
    bank = torch.cat([pk.encode_view(v1, model, tf, photo, a, torch.device("cpu")) for a in pk.ROT_ANGLES])
    summ, toks = v1.encode(model, tf, paths, torch.device("cpu"))
    g, d = spec["grid"], spec["feat"]
    for i in range(len(paths)):
        want, _ = pk.score_one(v1, compare, predictor, summ[i:i + 1], toks[i].T.reshape(1, d, g, g), bank,
                               torch.device("cpu"))
        assert scores["rot12|1|42"][i] == want
    assert (scores["rot12|1|42"] != scores["base|1|42"]).any()


@needs_torch
def test_class_settings_refuses_rot12_larger_than_base(rehearsal):
    import torch

    v1, parts, paths, train_dir, _ = _class_inputs(rehearsal)
    h = rehearsal["h"]
    with pytest.raises(ValueError, match="rot12 reuses"):
        pk.class_settings(v1, parts, paths, train_dir, dict(h.SPEC), dict(h.SPEC, **TINY_BIG), torch.device("cpu"),
                          dict(TINY_PLAN, k_base=[1], k_rot=[2]))


@needs_torch
def test_summary_and_parity_on_the_rehearsal_rows(rehearsal):
    rows = pk.read_rows(rehearsal["tmp"] / "pack" / "metrics_image.csv")
    summary = pk.summarise_pack(rows)
    assert set(summary["means"]) == {"mpdd", "btad"}
    assert set(summary["means"]["mpdd"]) == set(pk.VARIANTS)
    assert summary["dev_mpdd_visa"] == {} and summary["all_four"] == {}  # VisA, MVTec AD absent in the rehearsal
    with open(rehearsal["tmp"] / "v1" / "metrics_image.csv", newline="") as f:
        assert pk.parity_with_v1(rows, list(csv.DictReader(f)))["ok"]


# ------------------------------------------------------------------ the Mac-side decision (analyse.py)
ANALYSE = ROOT / "experiments/enhance/v1_goodphoto/pack/analyse.py"
an = _load(ANALYSE, "v1c_analyse")


def _toy_rows(shift: dict) -> list[dict]:
    """Two classes per dataset, base at 80 / 90 per class for every k and draw, plus shift[(variant, k, ds)] added to
    base for the other variants; draws 42, 43 for k >= 1 (zt and k = 0 have none)."""
    rows = []
    for ds in pk.DATASETS:
        for cls, level in (("a", 80.0), ("b", 90.0)):
            for variant, k, seeds in (("base", 0, [""]), ("base", 1, ["42", "43"]), ("base", 4, ["42", "43"]),
                                      ("rot12", 1, ["42", "43"]), ("rot12", 4, ["42", "43"]),
                                      ("size2", 1, ["42", "43"]), ("size2", 4, ["42", "43"]),
                                      ("zt", 1, [""]), ("zt", 4, [""])):
                for seed in seeds:
                    value = level + shift.get((variant, k, ds), 0.0)
                    rows.append(_row(ds, cls, variant, k, seed, value))
    return rows


def test_analyse_rule_joins_rot12_only_and_picks_zt_k():
    shift = {}
    for ds in pk.DATASETS:
        shift[("rot12", 1, ds)] = shift[("rot12", 4, ds)] = 1.0 if ds in an.DEV else -0.4  # helps dev, small loss
        shift[("size2", 1, ds)] = 0.5
        shift[("size2", 4, ds)] = -0.1 if ds in an.DEV else 0.3  # fails k = 4 on dev
        shift[("zt", 1, ds)] = 0.3
        shift[("zt", 4, ds)] = 0.8 if ds in an.DEV else -0.2
    out = an.judge(_toy_rows(shift), pk.DATASETS)
    rot = out["components"]["rot12"]
    assert rot["joins_pack"] is True and rot["by_k"]["1"]["dev"] == pytest.approx(1.0)
    assert rot["by_k"]["4"]["per_dataset"]["btad"] == pytest.approx(-0.4)
    lo, hi = rot["by_k"]["1"]["dev_ci95"]
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)  # every class moved by exactly 1.0
    assert out["components"]["size2"]["joins_pack"] is False and out["pack"] == "rot12"
    assert out["zt"]["chosen_k"] == 4 and out["zt"]["enters_zt_track"] is True
    assert out["zt"]["by_k"]["4"]["dev"] == pytest.approx(0.8)
    assert out["means"]["visa/base/1"] == pytest.approx(85.0)


def test_analyse_rule_refuses_a_dataset_drop_and_small_zt_gains():
    shift = {}
    for ds in pk.DATASETS:
        for k in (1, 4):
            shift[("rot12", k, ds)] = 2.0 if ds != "btad" else -0.6  # one dataset drops more than 0.5
            shift[("size2", k, ds)] = 0.2
        shift[("zt", 1, ds)] = 0.4  # below the 0.5 bar
        shift[("zt", 4, ds)] = 0.4
    out = an.judge(_toy_rows(shift), pk.DATASETS)
    assert out["components"]["rot12"]["joins_pack"] is False
    assert out["components"]["size2"]["joins_pack"] is True and out["pack"] == "size2"
    assert out["zt"]["chosen_k"] == 1  # tie on the dev mean: the smaller k
    assert out["zt"]["enters_zt_track"] is False


def test_analyse_class_table_refuses_partial_draws():
    rows = [_row("mpdd", "a", "base", 1, "42", 80), _row("mpdd", "a", "base", 1, "43", 82),
            _row("mpdd", "b", "base", 1, "42", 90)]
    with pytest.raises(ValueError, match="different numbers of draws"):
        an.class_table(rows)


def test_analyse_zt_contamination_counts_defective_picks():
    zt = [{"dataset": "visa", "class": c, "rank": str(r), "label": str(y)}
          for c, labels in (("a", [0, 0, 1, 0]), ("b", [0, 1, 1, 0])) for r, y in enumerate(labels)]
    out = an.zt_contamination(zt, ks=(1, 2, 4))
    assert out == {"visa": {"1": 0.0, "2": 0.25, "4": 0.375}}


def test_analyse_main_writes_json(tmp_path):
    v1 = pk.load_v1(V1_FILE, "v1_for_analyse")
    rows = _toy_rows({})
    v1.write_rows(tmp_path / "rows.csv", rows)
    an.main([str(tmp_path / "rows.csv"), "--out", str(tmp_path / "d.json")])
    out = json.loads((tmp_path / "d.json").read_text())
    assert out["datasets"] == list(pk.DATASETS) and out["pack"] == "base"  # no component helps


@needs_torch
def test_logit_parts_rebuild_v1s_score_and_order_the_z_stats(rehearsal):
    """The saved parts reproduce V1's probability (sigmoid(p + extra)); without a good photo extra and z are 0; with
    one, max z >= top 1% mean >= top 5% mean (true for any map: larger sets of the largest values have smaller means)."""
    import numpy as np

    tmp = rehearsal["tmp"]
    for ds, cls in (("mpdd", "bracket"), ("btad", "01")):
        z = np.load(tmp / "pack" / "scores" / f"{ds}__{cls}.npz")
        names, fs = list(z["feat_names"]), list(z["feat_settings"])
        assert names == list(pk.FEATS) and z["feats"].shape == (10, len(fs), len(pk.FEATS))
        assert not np.isnan(z["feats"]).any() and set(fs) <= set(z["settings"])
        assert not any(s.split("|")[0] in pk.COMBOS for s in fs)  # averages have no single logit
        settings = list(z["settings"])
        for j, s in enumerate(fs):
            f = z["feats"][:, j, :].astype(np.float64)
            prob = 1 / (1 + np.exp(-(f[:, 0] + f[:, 1])))
            assert np.allclose(prob, z["scores"][:, settings.index(s)], atol=1e-5), s
            if s.split("|")[1] == "0":
                assert (f[:, 1:] == 0).all(), s
            else:
                assert (f[:, 3] >= f[:, 2] - 1e-5).all() and (f[:, 2] >= f[:, 4] - 1e-5).all(), s


def test_analyse_auroc_matches_sklearn_with_ties():
    import numpy as np
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(3)
    for _ in range(5):
        s = rng.integers(0, 6, 40).astype(float)  # many ties
        y = rng.integers(0, 2, 40)
        y[:2] = [0, 1]
        assert an.auroc(s, y) == pytest.approx(100 * roc_auc_score(y, s))
    assert an.auroc([0.1, 0.9], [0, 1]) == 100.0 and an.auroc([0.9, 0.1], [0, 1]) == 0.0


def _npz(path: Path, ds_rows: dict, labels) -> Path:
    """A pack scores file with given logit parts: ds_rows {setting: (p, extra, z_max) per photo}."""
    import numpy as np

    settings = list(ds_rows)
    feats = np.zeros((len(labels), len(settings), len(pk.FEATS)), dtype=np.float32)
    for j, s in enumerate(settings):
        for i, (p, extra, zmax) in enumerate(ds_rows[s]):
            feats[i, j] = [p, extra, 0.0, zmax, 0.0]
    np.savez(path, ids=np.array([str(i) for i in range(len(labels))]), labels=np.array(labels, dtype=np.uint8),
             settings=np.array(settings), scores=np.zeros((len(labels), len(settings)), dtype=np.float32),
             feat_settings=np.array(settings), feat_names=np.array(pk.FEATS), feats=feats)
    return path


def test_analyse_reweight_picks_the_lambda_that_lets_the_photo_count(tmp_path):
    """p alone ranks the defect last; extra ranks it first. lam = 1 keeps p's order (AUROC 0), large lam follows the
    photo evidence (AUROC 100); the smallest such lam is chosen on MPDD + VisA and applied to MVTec AD."""
    labels = [0, 0, 1]
    photos = [(0.5, 0.0, 1.0), (0.25, 0.0, 1.0), (0.0, 0.125, 9.0)]  # exact in float32; defect: lowest p, top extra
    files = []
    for ds in ("mpdd", "visa", "mvtec_ad"):
        rows = {f"base|{k}|42": photos for k in (1, 4)}
        rows["base|0|"] = [(p, 0.0, 0.0) for p, _, _ in photos]  # k = 0 is skipped (no photo evidence)
        files.append(_npz(tmp_path / f"{ds}__c.npz", rows, labels))
    out = an.reweight(files, lambdas=(1, 2, 4, 8, 16))
    assert out["means"]["mpdd/base/1/1"] == 0.0 and out["means"]["mpdd/base/1/8"] == 100.0
    assert out["means"]["visa/base/4/z_max"] == 100.0
    assert out["means"]["mpdd/base/1/2"] == 25.0  # 2 x 0.125 ties 0.25, loses to 0.5
    assert out["means"]["mpdd/base/1/4"] == 75.0  # 4 x 0.125 ties 0.5, beats 0.25
    assert out["chosen_lambda"] == 8  # 8 and 16 both reach 100: the smaller one
    assert out["at_chosen"]["mvtec_ad/base/1"] == {"v1": 0.0, "chosen": 100.0}
    assert not any("/0/" in key for key in out["means"])
