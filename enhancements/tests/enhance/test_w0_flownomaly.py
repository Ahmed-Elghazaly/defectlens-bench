"""Tests for W0's notebook (experiments/enhance/w0_flownomaly/; registry EXP-W0-flownomaly).

What is checked: the code copied from the pack stays identical; BTAD is copied into the MVTec layout exactly (PNG
files, binary <stem>_mask.png masks, a map back to our ids, a missing mask stops); the support photos are V1's own
(pick_references) and the replacement for Flownomaly's generate_supports returns exactly them and refuses anything else;
flow_role, run against a stand-in of Flownomaly's modules, replaces generate_supports before training, reads the maps in
the order inference wrote them, scores them with Flownomaly's own function at PIL's (width, height) and writes complete
outputs with our ids; smoke roots hold only the chosen classes; the Kaggle copy is what make_kernel writes.
"""

from __future__ import annotations

import ast
import base64
import importlib.util
import json
import re
import sys
import types
from argparse import Namespace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/enhance/w0_flownomaly"
W0, MAKE, KAGGLE = HERE / "w0.py", HERE / "make_kernel.py", HERE / "kaggle"
PACK = ROOT / "experiments/enhance/v1_goodphoto/pack/pack.py"
V1_FILE = ROOT / "experiments/enhance/v1_goodphoto/train_eval/main.py"
COPIED = ("sha256_of", "single", "extract_tar", "extract_zip", "prepare_mvtec", "prepare_btad", "image_files",
          "normal_train_dir", "load_v1", "read_rows")


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


w0 = _load(W0, "w0_flownomaly")
mk = _load(MAKE, "w0_make_kernel")
pk = _load(PACK, "w0_pack_for_tests")


def _defs(path: Path) -> dict[str, str]:
    src = path.read_text()
    return {n.name: ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}


def test_copied_functions_are_identical_and_pins_agree():
    ours, pack = _defs(W0), _defs(PACK)
    for name in COPIED:
        assert ours[name] == pack[name], name
    for name in ("DATASETS", "GPU_DATASETS", "NORMAL_DIRS", "IMAGE_EXT", "MVTEC_TAR_SHA256", "BTAD_ZIP_SHA256",
                 "V1_FILE_SHA256"):
        assert getattr(w0, name) == getattr(pk, name), name
    assert w0.SEEDS == (42, 43, 44) and set(w0.SEEDS) <= set(pk.DRAWS) and w0.SHOT == 1
    assert w0.FLOW_DATASET == {"mvtec_ad": "mvtec", "mpdd": "mvtec", "btad": "mvtec", "visa": "visa"}
    assert re.fullmatch(r"[0-9a-f]{40}", w0.FLOW_COMMIT) and w0.V1_SOURCE_B64 is None and w0.MODE == "full"


def test_registry_entry_exists():
    entry = (ROOT / "experiments/registry.yaml").read_text().split("- id: EXP-W0-flownomaly", 1)[1]
    assert w0.FLOW_COMMIT in entry and "V1's good photos" in entry


def _btad(tmp: Path, mask_ext: str = ".png", drop_mask: bool = False) -> Path:
    np = pytest.importorskip("numpy")
    Image = pytest.importorskip("PIL.Image")
    src = tmp / "BTech_Dataset_transformed"
    rng = np.random.default_rng(0)
    for sub in ("train/ok", "test/ok", "test/ko", "ground_truth/ko"):
        (src / "01" / sub).mkdir(parents=True, exist_ok=True)
    for i in range(3):
        Image.fromarray(rng.integers(0, 255, (8, 12, 3), dtype=np.uint8)).save(src / "01" / "train" / "ok" / f"{i:04d}.bmp")
    Image.fromarray(rng.integers(0, 255, (8, 12, 3), dtype=np.uint8)).save(src / "01" / "test" / "ok" / "0000.bmp")
    Image.fromarray(rng.integers(0, 255, (8, 12, 3), dtype=np.uint8)).save(src / "01" / "test" / "ko" / "0007.bmp")
    if not drop_mask:
        m = np.zeros((8, 12), dtype=np.uint8)
        m[2:4, 3:6] = 7  # any non-zero value is a defect pixel
        Image.fromarray(m).save(src / "01" / "ground_truth" / "ko" / f"0007{mask_ext}")
    return src


def test_btad_to_mvtec_layout_masks_and_ids(tmp_path):
    np = pytest.importorskip("numpy")
    Image = pytest.importorskip("PIL.Image")
    keys = w0.btad_to_mvtec(_btad(tmp_path, ".bmp"), tmp_path / "out")
    out = tmp_path / "out" / "01"
    assert sorted(p.name for p in (out / "train" / "good").iterdir()) == ["0000.png", "0001.png", "0002.png"]
    assert keys == {"01/test/good/0000.png": "/01/test/ok/0000.bmp", "01/test/ko/0007.png": "/01/test/ko/0007.bmp"}
    mask = np.asarray(Image.open(out / "ground_truth" / "ko" / "0007_mask.png"))
    assert set(np.unique(mask)) == {0, 255} and int((mask == 255).sum()) == 6
    with pytest.raises(RuntimeError, match="mask"):
        w0.btad_to_mvtec(_btad(tmp_path / "b", drop_mask=True), tmp_path / "out2")


def test_support_stems_are_v1s_good_photos(tmp_path):
    v1 = w0.load_v1(V1_FILE, "v1_for_w0")
    src = _btad(tmp_path)
    picks = w0.support_stems(v1, src, ["01"], [42, 43], 2)
    for seed in (42, 43):
        want = [p.stem for p in v1.pick_references(src / "01" / "train" / "ok", seed, 2)]
        assert picks[str(seed)]["01"] == want


def _sample(category, anomaly_type, stem, path="x.png"):
    return types.SimpleNamespace(category=category, anomaly_type=anomaly_type, stem=stem, image_path=path,
                                 image_key=f"{category}/test/{anomaly_type}/{stem}.png", view_index=None)


def test_our_supports_returns_exactly_v1s_photos():
    gen = w0.our_supports({"42": {"a": ["s2", "s0"]}}, 1)
    train = {"a": [_sample("a", "good", f"s{i}") for i in range(3)]}
    assert [s.stem for s in gen("mvtec", train, 1, 42)["a"]] == ["s2"]
    with pytest.raises(RuntimeError, match="shots"):
        gen("mvtec", train, 2, 42)
    with pytest.raises(RuntimeError, match="not among"):
        w0.our_supports({"42": {"a": ["zz"]}}, 1)("mvtec", train, 1, 42)


def test_our_id_and_subset_root(tmp_path):
    s = _sample("bottle", "broken", "000")
    assert w0.our_id(s, None) == "/bottle/test/broken/000.png"
    assert w0.our_id(s, {"bottle/test/broken/000.png": "/bottle/test/ko/000.bmp"}) == "/bottle/test/ko/000.bmp"
    root = tmp_path / "visa"
    for c in ("candle", "pcb1"):
        (root / "1cls" / c / "test").mkdir(parents=True)
    sub = w0.subset_root(root, ["pcb1"], tmp_path / "s", "visa")
    assert [p.name for p in sub.iterdir()] == ["pcb1"] and (sub / "pcb1").resolve() == (root / "1cls" / "pcb1").resolve()


def _fake_flownomaly(tmp: Path, calls: dict) -> Path:
    """A stand-in package: workflow (generate_supports, train/infer recording what they saw, _anomaly_groups,
    result_directory), data.index_dataset, evaluation.top_one_percent_score (records the sizes it gets)."""
    pkg = tmp / "fake" / "flownomaly"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "data.py").write_text('''
import types
from pathlib import Path
def index_dataset(dataset, root, split):
    out = {}
    for cat in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        out[cat.name] = [types.SimpleNamespace(category=cat.name, anomaly_type=t.name, stem=f.stem, image_path=str(f),
                         image_key=f"{cat.name}/{split}/{t.name}/{f.name}", view_index=None)
                         for t in sorted((cat / split).iterdir()) for f in sorted(t.iterdir())]
    return out
''')
    (pkg / "protocol.py").write_text('''
from dataclasses import dataclass
@dataclass(frozen=True)
class PublishedProtocol:
    inference_batch_size: int = 128
PROTOCOL = PublishedProtocol()
''')
    for name in ("calibration", "detector"):
        (pkg / f"{name}.py").write_text("from .protocol import PROTOCOL\n")
    (pkg / "evaluation.py").write_text('''
from .protocol import PROTOCOL
SIZES = []
def top_one_percent_score(raw_map, target_size):
    SIZES.append(tuple(target_size))
    return float(raw_map.max())
''')
    (pkg / "workflow.py").write_text('''
import json
from pathlib import Path
import h5py
import numpy as np
from .data import index_dataset
from .protocol import PROTOCOL
CALLS = {}
def generate_supports(dataset, indexed_train, shot, seed):
    raise AssertionError("Flownomaly's own support draw must not run")
def result_directory(output_root, dataset, shot):
    return Path(output_root) / dataset / f"{shot}-image-shot"
def _anomaly_groups(samples):
    return [sorted([s for s in samples if s.anomaly_type == t], key=lambda s: s.stem)
            for t in sorted({s.anomaly_type for s in samples})]
def train_main_results(dataset, root, out, shot, seeds, workers, **kw):
    train = index_dataset(dataset, root, "train")
    CALLS["supports"] = {seed: {c: [s.stem for s in v] for c, v in generate_supports(dataset, train, shot, seed).items()}
                         for seed in seeds}
def infer_main_results(dataset, root, out, shot, seeds, workers, **kw):
    CALLS["batch"] = PROTOCOL.inference_batch_size  # read at call time, as Flownomaly's own code does
    CALLS["out"] = out
    test = index_dataset(dataset, root, "test")
    d = result_directory(out, dataset, shot) / "anomaly_maps"
    d.mkdir(parents=True)
    for seed in seeds:
        with h5py.File(d / f"seed={seed}.h5", "w") as f:
            for cat, samples in test.items():
                order = [s for g in _anomaly_groups(samples) for s in g]
                f.create_dataset(cat, data=np.stack([np.full((4, 4), seed + i, np.float32) for i in range(len(order))]))
''')
    return tmp / "fake"


def test_flow_role_against_a_stand_in(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("h5py")
    Image = pytest.importorskip("PIL.Image")
    root = tmp_path / "data"
    for split, t, names in (("train", "good", ["a", "b", "c"]), ("test", "good", ["g1", "g0"]), ("test", "crack", ["d0"])):
        (root / "bottle" / split / t).mkdir(parents=True, exist_ok=True)
        for n in names:
            Image.fromarray(np.zeros((6, 10, 3), np.uint8)).save(root / "bottle" / split / t / f"{n}.png")
    fake = _fake_flownomaly(tmp_path, {})
    monkeypatch.syspath_prepend(str(fake))
    for name in [m for m in sys.modules if m.startswith("flownomaly")]:
        monkeypatch.delitem(sys.modules, name)
    plan = {"dataset": "mvtec_ad", "flow_dataset": "mvtec", "root": str(root), "shot": 1, "seeds": [42, 43],
            "supports": {"42": {"bottle": ["c"]}, "43": {"bottle": ["a"]}}, "id_map": None}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    result = w0.flow_role(Namespace(plan=str(tmp_path / "plan.json"), out=str(tmp_path / "out")))
    import flownomaly.evaluation as ev
    import flownomaly.workflow as wf

    assert wf.CALLS["supports"] == {42: {"bottle": ["c"]}, 43: {"bottle": ["a"]}}
    assert wf.CALLS["batch"] == w0.INFER_BATCH == 8  # the T4 batch reached Flownomaly's own inference code
    assert Path(wf.CALLS["out"]) == tmp_path / "out" / "flow" / "mvtec_ad"  # one folder per dataset
    z = np.load(tmp_path / "out" / "scores" / "mvtec_ad__bottle.npz")
    assert list(z["ids"]) == ["/bottle/test/crack/d0.png", "/bottle/test/good/g0.png", "/bottle/test/good/g1.png"]
    assert list(z["labels"]) == [1, 0, 0] and list(z["seeds"]) == [42, 43]
    assert np.allclose(z["scores"], [[42, 43, 44], [43, 44, 45]]) and z["maps"].shape == (2, 3, 4, 4)
    assert set(ev.SIZES) == {(10, 6)}  # PIL's (width, height), as Flownomaly's own evaluation passes it
    assert result["classes"] == {"bottle": 3}


def test_render_embeds_v1_and_sets_mode_only():
    text = mk.render("smoke")
    b64 = re.search(r'^V1_SOURCE_B64 = "([A-Za-z0-9+/=]+)"', text, re.MULTILINE).group(1)
    assert base64.b64decode(b64) == V1_FILE.read_bytes()
    changed = [(a, b) for a, b in zip(W0.read_text().splitlines(), text.splitlines()) if a != b]
    assert len(changed) == 2 and changed[0][1].startswith('MODE = "smoke"')


def test_committed_kaggle_copy_is_what_make_kernel_writes():
    copy = (KAGGLE / "main.py").read_text()
    mode = re.search(r'^MODE = "(\w+)"', copy, re.MULTILINE).group(1)
    assert copy == mk.render(mode)
    meta = json.loads((KAGGLE / "kernel-metadata.json").read_text())
    assert meta == mk.METADATA and meta["id"] == "nanonanite/defectlens-w0-flownomaly"
    assert set(meta["kernel_sources"]) == {"nanonanite/adaptclip-repro-data", "nanonanite/adaptclip-repro-data2"}


def test_full_render_sets_one_seed_per_notebook():
    assert w0.RUN_SEEDS == w0.SEEDS  # the repository copy runs every seed
    for seed in (42, 43, 44):
        text = mk.render("full", seed)
        changed = [(a, b) for a, b in zip(W0.read_text().splitlines(), text.splitlines()) if a != b]
        assert len(changed) == 2  # V1's file and RUN_SEEDS; MODE stays "full"
        line = next(b for _, b in changed if b.startswith("RUN_SEEDS"))
        assert ast.literal_eval(line.split("=", 1)[1].split("#")[0].strip()) == (seed,)
    with pytest.raises(ValueError):
        mk.render("smoke", 42)
    with pytest.raises(ValueError):
        mk.render("full", 45)


def test_committed_seed_copies_are_what_make_kernel_writes():
    for seed in (42, 43, 44):
        folder = KAGGLE / f"s{seed}"
        assert (folder / "main.py").read_text() == mk.render("full", seed)
        meta = json.loads((folder / "kernel-metadata.json").read_text())
        assert meta["id"] == f"nanonanite/defectlens-w0-flownomaly-s{seed}"
        assert {k: v for k, v in meta.items() if k not in ("id", "title")} == {
            k: v for k, v in mk.METADATA.items() if k not in ("id", "title")}


def test_owner_copies_change_only_the_notebook_id(tmp_path, monkeypatch):
    monkeypatch.setattr(mk, "OUT", tmp_path)
    mk.main(["full", "friend"])
    for seed in (42, 43, 44):
        meta = json.loads((tmp_path / "friend" / f"s{seed}" / "kernel-metadata.json").read_text())
        assert meta["id"] == f"friend/defectlens-w0-flownomaly-s{seed}"
        assert meta["kernel_sources"] == mk.METADATA["kernel_sources"]  # still nanonanite's data, shared first
        assert (tmp_path / "friend" / f"s{seed}" / "main.py").read_text() == mk.render("full", seed)
    assert not (tmp_path / "s42").exists()
