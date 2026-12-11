"""Tests for V1's held-out confirmation notebook (experiments/enhance/v1_goodphoto/confirm/).

What is checked: the T0b code and pins copied into confirm.py stay identical to T0b's; V1's notebook file is used byte
for byte (pinned SHA-256) with only check_ids swapped; the BTAD view gives V1 the layout it reads without changing ids;
V1's k = 1 photo equals T0b's photo on the same draw; the Kaggle copy is exactly what make_kernel.py writes; and a CPU
rehearsal runs V1's real evaluation worker (tiny RADIO stand-in, the owner's shared evaluator) on MVTec AD- and
BTAD-layout data, then the verdict script on its output.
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
CONFIRM = ROOT / "experiments/enhance/v1_goodphoto/confirm/confirm.py"
MAKE = ROOT / "experiments/enhance/v1_goodphoto/confirm/make_kernel.py"
KAGGLE = ROOT / "experiments/enhance/v1_goodphoto/confirm/kaggle"
V1_FILE = ROOT / "experiments/enhance/v1_goodphoto/train_eval/main.py"
T0B_FILE = ROOT / "experiments/enhance/t0b_gated/main.py"
VERDICT = ROOT / "experiments/enhance/v1_goodphoto/verdict.py"
V1_HELPERS = ROOT / "tests/enhance/test_v1_train_eval.py"
T0B_REFS = ROOT / "outputs/enhance/t0b/full-v3/t0b/references.csv"
V1_STATUS = ROOT / "outputs/enhance/v1/full-v3/v1/STATUS.json"
COPIED = ("sha256_of", "single", "extract_tar", "extract_zip", "prepare_mvtec", "prepare_btad", "image_files",
          "check_ids", "normal_train_dir")


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cf = _load(CONFIRM, "v1b_confirm")
mk = _load(MAKE, "v1b_make_kernel")
t0b = _load(T0B_FILE, "t0b_for_v1b")


def _functions(path: Path) -> dict[str, str]:
    src = path.read_text()
    return {n.name: ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}


# ------------------------------------------------------------------ copies and pins
def test_copied_t0b_functions_are_identical():
    ours, theirs = _functions(CONFIRM), _functions(T0B_FILE)
    for name in COPIED:
        assert ours[name] == theirs[name], name


def test_constants_equal_t0b_and_v1():
    for name in ("MVTEC_TAR_SHA256", "BTAD_ZIP_SHA256", "NORMAL_DIRS", "IMAGE_EXT"):
        assert getattr(cf, name) == getattr(t0b, name), name
    v1 = cf.load_v1(V1_FILE, "v1_for_constants")
    assert cf.IMAGE_EXT == v1.IMAGE_EXT  # V1's image_files must see the same files as T0b's (BTAD is .bmp)
    assert max(v1.K_LIST) == 4 and tuple(v1.DRAW_SEEDS) == tuple(t0b.SEEDS)


def test_v1_file_pin_is_the_committed_file():
    assert hashlib.sha256(V1_FILE.read_bytes()).hexdigest() == cf.V1_FILE_SHA256


@pytest.mark.skipif(not V1_STATUS.exists(), reason="V1 run v3 outputs are git-ignored and not on this machine")
def test_v1_run_identity_pin_is_run_v3():
    status = json.loads(V1_STATUS.read_text())
    assert status["ok"] is True and status["mode"] == "full"
    assert status["started_utc"] == cf.V1_RUN["started_utc"]


@pytest.mark.skipif(not T0B_REFS.exists(), reason="T0b run v3 outputs are git-ignored and not on this machine")
def test_t0b_references_pin_and_shape():
    assert hashlib.sha256(T0B_REFS.read_bytes()).hexdigest() == cf.T0B_REFS_SHA256
    with open(T0B_REFS, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 90  # 15 MVTec AD + 3 BTAD classes x 5 draws
    assert {r["dataset"] for r in rows} == set(cf.DATASETS)
    assert all(r["references"] and "/" not in r["references"] for r in rows)  # one file name per draw (k = 1)


def test_load_v1_refuses_a_changed_file(tmp_path):
    changed = tmp_path / "main.py"
    changed.write_bytes(V1_FILE.read_bytes() + b"\n")
    with pytest.raises(RuntimeError, match="not V1's notebook file"):
        cf.load_v1(changed, "v1_changed")


def test_patched_v1_swaps_only_check_ids():
    plain = cf.load_v1(V1_FILE, "v1_plain")
    patched = cf.patched_v1(V1_FILE, "v1_patched")
    assert patched.check_ids is cf.check_ids
    assert patched.eval_worker.__globals__["check_ids"] is cf.check_ids  # what eval_worker will call
    assert plain.check_ids is not cf.check_ids
    for name in ("eval_worker", "pick_references", "encode", "load_trainable", "summarise", "parity_verdict"):
        assert getattr(patched, name).__code__.co_code == getattr(plain, name).__code__.co_code, name


# ------------------------------------------------------------------ BTAD view and pairing
def _bmp(path: Path, value: int) -> None:
    import numpy as np
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((16, 16, 3), value, dtype=np.uint8)).save(path)


def _fake_btad(root: Path, classes=("01", "02"), n_train: int = 7) -> Path:
    """BTech_Dataset_transformed/<cls>/{train/ok, test/ok, test/ko} with .bmp photos, as BTAD ships them."""
    base = root / "BTech_Dataset_transformed"
    for cls in classes:
        for i in range(n_train):
            _bmp(base / cls / "train" / "ok" / f"{i:04d}.bmp", 100 + i)
        for i in range(3):
            _bmp(base / cls / "test" / "ok" / f"{i:04d}.bmp", 90)
            _bmp(base / cls / "test" / "ko" / f"{i:04d}.bmp", 20)
    return base


def test_btad_view_layout_keeps_ids(tmp_path):
    real = _fake_btad(tmp_path / "x")
    view = cf.btad_view(real, tmp_path / "view")
    for cls in ("01", "02"):
        assert [p.name for p in cf.image_files(view / cls / "train" / "good")] == \
               [p.name for p in cf.image_files(real / cls / "train" / "ok")]
    ids = [f"/01/test/{d}/{i:04d}.bmp" for d in ("ko", "ok") for i in range(3)]
    labels = [1] * 3 + [0] * 3
    paths = cf.check_ids(view, "01", ids, labels)
    assert all(p.exists() for p in paths) and paths[0].as_posix().endswith("01/test/ko/0000.bmp")
    v1 = cf.load_v1(V1_FILE, "v1_for_view")
    with pytest.raises(RuntimeError, match="label"):  # V1's own check reads ok/ as a defect: the swap is needed
        v1.check_ids(view, "01", ids, labels)


def test_btad_view_is_idempotent_and_refuses_a_foreign_link(tmp_path):
    real = _fake_btad(tmp_path / "x", classes=("01",))
    view = cf.btad_view(real, tmp_path / "view")
    assert cf.btad_view(real, tmp_path / "view") == view
    other = _fake_btad(tmp_path / "y", classes=("01",))
    with pytest.raises(RuntimeError, match="already points"):
        cf.btad_view(other, tmp_path / "view")


def test_v1_k1_photo_equals_t0b_photo_on_every_draw(tmp_path):
    real = _fake_btad(tmp_path / "x", n_train=11)
    view = cf.btad_view(real, tmp_path / "view")
    v1 = cf.load_v1(V1_FILE, "v1_for_pick")
    for cls in ("01", "02"):
        for seed in t0b.SEEDS:
            ours = v1.pick_references(view / cls / "train" / "good", seed, max(v1.K_LIST))[0].name
            theirs = t0b.pick_references(t0b.normal_train_dir(real, cls), seed)[0].name
            assert ours == theirs, (cls, seed)


def _refs_csv(path: Path, real: Path, classes, seeds, wrong: bool = False) -> Path:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "class", "seed", "views", "references"])
        w.writeheader()
        for cls in classes:
            for seed in seeds:
                name = t0b.pick_references(t0b.normal_train_dir(real, cls), seed)[0].name
                w.writerow({"dataset": "btad", "class": cls, "seed": seed, "views": 31,
                            "references": "nope.bmp" if wrong else name})
    return path


def test_check_references_passes_on_t0b_picks_and_counts(tmp_path):
    real = _fake_btad(tmp_path / "x", n_train=9)
    view = cf.btad_view(real, tmp_path / "view")
    v1 = cf.load_v1(V1_FILE, "v1_for_refs")
    refs = _refs_csv(tmp_path / "refs.csv", real, ("01", "02"), t0b.SEEDS)
    assert cf.check_references(refs, {"btad": str(view)}, v1.pick_references, 4) == 10


def test_check_references_refuses_mismatch_missing_root_and_empty(tmp_path):
    real = _fake_btad(tmp_path / "x")
    view = cf.btad_view(real, tmp_path / "view")
    v1 = cf.load_v1(V1_FILE, "v1_for_refs2")
    bad = _refs_csv(tmp_path / "bad.csv", real, ("01",), (42,), wrong=True)
    with pytest.raises(RuntimeError, match="T0b used nope.bmp"):
        cf.check_references(bad, {"btad": str(view)}, v1.pick_references, 4)
    good = _refs_csv(tmp_path / "good.csv", real, ("01",), (42,))
    with pytest.raises(RuntimeError, match="no data root"):
        cf.check_references(good, {"mvtec_ad": str(view)}, v1.pick_references, 4)
    empty = tmp_path / "empty.csv"
    empty.write_text("dataset,class,seed,views,references\n")
    with pytest.raises(RuntimeError, match="no draws"):
        cf.check_references(empty, {"btad": str(view)}, v1.pick_references, 4)


# ------------------------------------------------------------------ the Kaggle copy
def test_render_embeds_v1_and_sets_mode_only():
    template = CONFIRM.read_text().splitlines()
    for mode in ("smoke", "full"):
        lines = mk.render(mode).splitlines()
        assert len(lines) == len(template)
        changed = [i for i, (a, b) in enumerate(zip(template, lines, strict=True)) if a != b]
        assert len(changed) == (2 if mode == "smoke" else 1)
        b64_line = next(line for line in lines if line.startswith("V1_SOURCE_B64 = "))
        assert base64.b64decode(b64_line.split('"')[1]) == V1_FILE.read_bytes()
        assert f'MODE = "{mode}"' in lines[next(i for i, a in enumerate(template) if a.startswith("MODE = "))]
    with pytest.raises(ValueError):
        mk.render("fast")


def test_rendered_copy_decodes_to_the_pinned_file(tmp_path):
    copy = tmp_path / "main.py"
    copy.write_text(mk.render("smoke"))
    mod = _load(copy, "v1b_rendered")
    v1_bytes = base64.b64decode(mod.V1_SOURCE_B64)
    assert hashlib.sha256(v1_bytes).hexdigest() == mod.V1_FILE_SHA256
    assert mod.MODE == "smoke"


@pytest.mark.skipif(not (KAGGLE / "main.py").exists(), reason="Kaggle copy not generated yet")
def test_committed_kaggle_copy_is_what_make_kernel_writes():
    text = (KAGGLE / "main.py").read_text()
    mode = "smoke" if 'MODE = "smoke"' in text else "full"
    assert text == mk.render(mode)
    assert json.loads((KAGGLE / "kernel-metadata.json").read_text()) == mk.METADATA


def test_metadata_sources_cover_every_input_the_notebook_reads():
    sources = set(mk.METADATA["kernel_sources"])
    assert f"nanonanite/{cf.V1_RUN['kernel']}" in sources and f"nanonanite/{cf.T0B_KERNEL}" in sources
    assert {"nanonanite/anomalyvfm-repro-weights", "nanonanite/anomalyvfm-repro-gpu8",
            "nanonanite/adaptclip-repro-data", "nanonanite/adaptclip-repro-data2"} <= sources
    assert mk.METADATA["dataset_sources"] == ["nanonanite/anomalyvfm-repro-code"]
    v1_meta = json.loads((V1_FILE.parent / "kernel-metadata.json").read_text())
    assert mk.METADATA["machine_shape"] == v1_meta["machine_shape"]  # same GPU type as V1, same arithmetic


# ------------------------------------------------------------------ CPU rehearsal of the real evaluation
torch_available = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchvision") is not None


def _helpers():
    return _load(V1_HELPERS, "v1_test_helpers")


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


def _held_out_data(tmp_path, h):
    """MVTec AD layout (bottle: train/good, test/good + broken, .png) and BTAD layout (01: train/ok, test/ok + ko,
    .bmp) with P7-format maps; BTAD goes through btad_view as on Kaggle."""
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(7)
    spec = {"mvtec_ad": ("bottle", "good", ("good", "broken"), ".png"), "btad": ("01", "ok", ("ok", "ko"), ".bmp")}
    roots, zmaps = {}, {}
    for ds, (cls, normal, subs, ext) in spec.items():
        base = tmp_path / ds / ("BTech_Dataset_transformed" if ds == "btad" else "mvtec")
        for i in range(4):
            p = base / cls / "train" / normal / f"{i:03d}{ext}"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(h._photo(rng, False)[0]).save(p)
        ids, labels, masks = [], [], []
        for sub in subs:
            y = int(sub != normal)
            for i in range(4):
                img, mask = h._photo(rng, y == 1)
                p = base / cls / "test" / sub / f"{i:03d}{ext}"
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(img).save(p)
                ids.append(f"/{cls}/test/{sub}/{i:03d}{ext}")
                labels.append(y)
                masks.append(np.kron(mask, np.ones((4, 4), dtype=bool)))
        _maps_file(tmp_path / "p7" / ds, cls, ids, labels, masks, rng)
        zmaps[ds] = str(tmp_path / "p7" / ds)
        roots[ds] = str(cf.btad_view(base, tmp_path / "btad_view") if ds == "btad" else base)
    return roots, zmaps, {"mvtec_ad": ["bottle"], "btad": ["01"]}


@pytest.mark.skipif(not torch_available, reason="torch/torchvision not installed")
def test_cpu_rehearsal_v1_weights_on_mvtec_and_btad_layouts(tmp_path):
    h = _helpers()
    if not (h.UPSTREAM.exists() and h.FULLMETRICS.exists()):
        pytest.skip("AnomalyVFM upstream tree or the shared evaluator is not on this machine")
    h.v1.train_worker(h._train_args(tmp_path / "t", tmp_path / "t" / "out"), builder=h.tiny_builder)
    roots, zmaps, classes = _held_out_data(tmp_path / "e", h)
    v1 = cf.patched_v1(V1_FILE, "v1_rehearsal")
    args = Namespace(spec=dict(h.SPEC), out=str(tmp_path / "eval"), cpu=True, tree=None, fm=str(h.FULLMETRICS),
                     weights=str(tmp_path / "t" / "out" / "v1_trainable.pt"), roots=json.dumps(roots),
                     zmaps=json.dumps(zmaps), classes=json.dumps(classes), seeds=json.dumps([42, 43]),
                     k_list=json.dumps([0, 1, 2, 4]))
    res = v1.eval_worker(args, builder=h.tiny_builder)
    assert res["image_rows"] == 2 * (1 + 3 * 2) and res["pixel_rows"] == 2 * 3
    with open(tmp_path / "eval" / "metrics_image.csv", newline="") as f:
        v1_rows = list(csv.DictReader(f))
    assert {r["dataset"] for r in v1_rows} == {"mvtec_ad", "btad"}
    # The verdict script on this output, with T0b-format rows for the same classes and draws.
    t0b_rows = [{"dataset": ds, "class": c, "seed": str(s), "variant": v, "I-AUROC": str(a)}
                for ds, (c,) in classes.items() for s in (42, 43)
                for v, a in (("Z", 60.0), ("R_pca", 70.0), ("G1", 65.0))]
    vd = _load(VERDICT, "v1b_verdict")
    out = vd.verdict(v1_rows, t0b_rows)
    assert set(out["datasets"]) == {"mvtec_ad", "btad"}
    assert out["datasets"]["btad"]["better_name"] == "R_pca" and "vs_G1" in out["datasets"]["btad"]
    assert isinstance(out["pass"], bool)


@pytest.mark.skipif(not torch_available, reason="torch/torchvision not installed")
def test_cpu_rehearsal_parity_path_reads_the_btad_view(tmp_path):
    h = _helpers()
    if not (h.UPSTREAM.exists() and h.FULLMETRICS.exists()):
        pytest.skip("AnomalyVFM upstream tree or the shared evaluator is not on this machine")
    from safetensors.torch import save_file

    roots, zmaps, _ = _held_out_data(tmp_path / "e", h)
    model, dec, pred, _, _ = h.tiny_builder(h.SPEC)
    tensors = {f"model.{k}": v for k, v in model.state_dict().items()}
    tensors.update({f"decoder.{k}": v for k, v in dec.state_dict().items()})
    tensors.update({f"predictor.{k}": v for k, v in pred.state_dict().items()})
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(tmp_path / "released.safetensors"))
    v1 = cf.patched_v1(V1_FILE, "v1_rehearsal_parity")
    args = Namespace(spec=dict(h.SPEC), out=str(tmp_path / "par"), cpu=True, tree=None, fm=str(h.FULLMETRICS),
                     weights=str(tmp_path / "released.safetensors"), roots=json.dumps(roots), zmaps=json.dumps(zmaps),
                     classes=json.dumps(cf.PARITY_CLASSES), seeds=json.dumps([42]), k_list=json.dumps([0]))
    v1.eval_worker(args, builder=h.tiny_builder)
    par = json.loads((tmp_path / "par" / "parity.json").read_text())
    assert [(p["dataset"], p["class"]) for p in par] == [("mvtec_ad", "bottle"), ("btad", "01")]
