"""Patches 0006/0007/0010: test.py's metrics are unchanged; per-image scores, timing, the HF loader and the shared
10-metric evaluator with its map files work (S4 f, Phase 7)."""

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from sklearn.metrics import roc_auc_score

from anomalyvfm_repro.upstream import TREES, patch_files, prepare

pytestmark = pytest.mark.slow  # real training/evaluation runs on CPU
TREE = TREES["AnomalyVFM"]
HELPERS = Path(__file__).parent / "helpers"
DRIVER = HELPERS / "run_test_cpu.py"
MVTEC = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill", "screw",
         "tile", "toothbrush", "transistor", "wood", "zipper"]  # datasets/dataset.py: test() runs all 15


@pytest.fixture(scope="module")
def trees(tmp_path_factory, anomalyvfm_dir):
    root = tmp_path_factory.mktemp("trees")
    official, patched = root / "official", root / "patched"
    prepare(anomalyvfm_dir, official, TREE.manifest, [])
    prepare(anomalyvfm_dir, patched, TREE.manifest, patch_files(TREE.patch_dir))
    return official, patched


@pytest.fixture(scope="module")
def work(tmp_path_factory) -> Path:
    """cwd for the runs; ./data/mvtec holds 2 good + 2 defective 32x32 images per class (relative paths, so the
    temp folder's own name, which contains 'test', never reaches the loader's str.replace; K§3.3 pitfall)."""
    work = tmp_path_factory.mktemp("work")
    rng = np.random.default_rng(0)
    for c, cls in enumerate(MVTEC):
        base = work / "data" / "mvtec" / cls
        for sub in ("test/good", "test/broken", "ground_truth/broken"):
            (base / sub).mkdir(parents=True)
        for i in range(2):
            for sub in ("good", "broken"):
                img = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
                Image.fromarray(img).save(base / "test" / sub / f"{i:03d}.png")
            mask = np.zeros((32, 32), np.uint8)
            mask[2 + c % 5:14, 3:10 + i * 8] = 255
            Image.fromarray(mask).save(base / "ground_truth" / "broken" / f"{i:03d}_mask.png")
    return work


@pytest.fixture(scope="module")
def checkpoints(work, trees) -> dict:
    """One tiny trained-looking checkpoint in both formats: test.py's .pkl and the HF safetensors layout."""
    sys.path.insert(0, str(HELPERS))
    from tiny_backbone import TinyBackbone

    spec = importlib.util.spec_from_file_location("vfm_decoder", trees[1] / "decoder.py")
    dec = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dec)
    torch.manual_seed(3)
    model = TinyBackbone(32)
    model.add_peft()
    decoder, predictor = dec.SimpleDecoder(128, 1, 1), dec.SimplePredictor(3 * 128)
    parts = {"model": model.state_dict(), "decoder": decoder.state_dict(), "predictor": predictor.state_dict()}
    pkl, st = work / "tiny.pkl", work / "tiny.safetensors"
    torch.save({f"{k}_state_dict": v for k, v in parts.items()}, pkl)
    save_file({f"{k}.{n}": t.contiguous() for k, sd in parts.items() for n, t in sd.items()}, st)
    return {"pkl": pkl, "safetensors": st}


def run(tree: Path, work: Path, out: str, model_path: Path, *extra: str) -> Path:
    cmd = [sys.executable, "-W", "ignore", str(DRIVER), str(tree), "-d", "mvtec_ad", "-m", "radio",
           "--image-size", "32", "-p", str(model_path), "-o", str(work / out), *extra]
    subprocess.run(cmd, cwd=work, check=True, capture_output=True, text=True)
    return work / out


@pytest.fixture(scope="module")
def runs(trees, work, checkpoints):
    official, patched = trees
    return {
        "official": run(official, work, "out_official", checkpoints["pkl"]),
        "extras": run(patched, work, "out_extras", checkpoints["pkl"], "--image-scores", str(work / "scores.csv"),
                      "--timing-json", str(work / "timing.json")),
        "hf": run(patched, work, "out_hf", checkpoints["safetensors"]),
        "full": run(patched, work, "out_full", checkpoints["pkl"], "--full-metrics", str(work / "full.csv"),
                    "--maps-dir", str(work / "maps")),
    }


@pytest.mark.parametrize("name", ["results.csv", "results_dataset.csv"])
def test_metrics_files_are_byte_identical(runs, name):
    official = (runs["official"] / name).read_bytes()
    assert len(official.splitlines()) > 1
    assert (runs["extras"] / name).read_bytes() == official  # 0006 outputs on: same numbers
    assert (runs["hf"] / name).read_bytes() == official  # 0007 safetensors = .pkl; no 0006 flag = default path
    assert (runs["full"] / name).read_bytes() == official  # 0010 on: same numbers


def test_per_class_rows_and_full_precision(runs):
    with open(runs["official"] / "results.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["Category"] for r in rows] == MVTEC
    assert any(len(r["AUROC-PIXEL"]) > 12 for r in rows)  # pandas writes every digit (K§2.1)


def test_image_scores_are_the_values_the_metrics_used(runs, work):
    with open(work / "scores.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 15 * 4
    assert all((r["label"] == "0") == ("/good/" in r["path"]) for r in rows)
    with open(runs["official"] / "results.csv", newline="") as f:
        metrics = {r["Category"]: float(r["AUROC-IMG"]) for r in csv.DictReader(f)}
    for cls in MVTEC:
        mine = [r for r in rows if r["category"] == cls and r["dataset"] == "mvtec_ad"]
        y = [int(r["label"]) for r in mine]
        s = [float(r["score"]) for r in mine]
        assert roc_auc_score(y, s) == metrics[cls]  # recomputed from the CSV: exactly the logged value


def test_timing_json(work):
    info = json.loads((work / "timing.json").read_text())
    assert info["device"] == "cpu" and info["torch"].startswith("2.10.0")
    assert [c["category"] for c in info["categories"]] == MVTEC
    assert all(c["n_images"] == 4 and c["seconds"] > 0 and c["peak_mem_bytes"] is None for c in info["categories"])
    assert info["total_seconds"] == pytest.approx(sum(c["seconds"] for c in info["categories"]))


# ---- unit tests of repro_test.py (imported from the patched tree) ----

@pytest.fixture(scope="module")
def rt(trees):
    spec = importlib.util.spec_from_file_location("repro_test_mod", trees[1] / "repro_test.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hf_loader_splits_the_three_parts(rt, tmp_path):
    p = tmp_path / "m.safetensors"
    save_file({"model.net.a": torch.ones(2), "decoder.final.weight": torch.zeros(1), "predictor.lin.bias": torch.ones(1)},
              p)
    got = rt.load_hf_safetensors(str(p))
    assert {k: sorted(v) for k, v in got.items()} == {
        "model_state_dict": ["net.a"], "decoder_state_dict": ["final.weight"], "predictor_state_dict": ["lin.bias"]}


@pytest.mark.parametrize("tensors,message", [
    ({"model.a": torch.ones(1), "decoder.b": torch.ones(1), "predictor.c": torch.ones(1), "extra.d": torch.ones(1)},
     "unexpected tensor name"),
    ({"model.a": torch.ones(1), "decoder.b": torch.ones(1)}, "no tensors for"),
])
def test_hf_loader_refuses_other_layouts(rt, tmp_path, tensors, message):
    p = tmp_path / "m.safetensors"
    save_file(tensors, p)
    with pytest.raises(ValueError, match=message):
        rt.load_hf_safetensors(str(p))


def test_image_score_log_checks_lengths(rt, tmp_path):
    log = rt.ImageScoreLog(tmp_path / "s.csv")
    with pytest.raises(ValueError):
        log.write("d", "c", ["a", "b"], [0], [0.5, 0.25])
    log.write("d", "c", ["a"], np.array([1.0], np.float32), np.array([0.1], np.float32))
    log.close()
    rows = (tmp_path / "s.csv").read_text().splitlines()
    assert rows == ["dataset,category,path,label,score", f"d,c,a,1,{float(np.float32(0.1))!r}"]


# ---- patch 0010: shared evaluator and maps ----

def test_full_metrics_reproduce_test_py_exact_metrics(runs, work):
    with open(runs["official"] / "results.csv", newline="") as f:
        official = {r["Category"]: r for r in csv.DictReader(f)}
    with open(work / "full.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["category"] for r in rows] == MVTEC + ["Average"] and {r["dataset"] for r in rows} == {"mvtec_ad"}
    for r in rows[:-1]:
        o = official[r["category"]]
        # sklearn's exact image metrics and pixel F1 are the same definitions as fullmetrics'
        for mine, theirs in (("I-AUROC", "AUROC-IMG"), ("I-AP", "AP-IMG"), ("I-F1max", "F1-IMG")):
            assert float(r[mine]) == pytest.approx(float(o[theirs]), abs=1e-12), (r["category"], mine)
        # the tiny CPU model's maps are nearly constant float32 values; fullmetrics' 24-bit keys tie scores closer
        # than ~3e-5 (relative), which moves F1 by about one pixel of ~60 here. GPU maps are float16 (exact keys);
        # the parity gate checks F1-PIXEL on the real runs.
        assert float(r["P-F1max"]) == pytest.approx(float(o["F1-PIXEL"]), abs=5e-3)
        for m in ("P-AUROC", "P-AP", "AUPRO@30", "AUPRO@5", "I-TPR@1%FPR", "I-TPR@5%FPR"):
            assert 0.0 <= float(r[m]) <= 1.0
    mean = rows[-1]
    assert float(mean["I-AUROC"]) == pytest.approx(np.mean([float(r["I-AUROC"]) for r in rows[:-1]]))


def test_maps_written_per_category(runs, work):
    sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
    from anomalyvfm_repro import fullmetrics

    root = work / "maps" / "mvtec_ad"
    man = json.loads((root / "MAPS_MANIFEST.json").read_text())
    assert sorted(man["classes"]) == sorted(MVTEC) and man["info"]["native_map_size"] == 16  # 32 px input here
    with open(work / "scores.csv", newline="") as f:  # 0006's per-image scores of the same model and data
        scores = {r["path"]: float(r["score"]) for r in csv.DictReader(f) if r["category"] == "bottle"}
    d = fullmetrics.load_maps(root / "bottle.npz")
    assert d["maps"].shape == (4, 256, 256) and d["masks"].shape == (4, 256, 256)
    assert d["labels"].tolist() == [int("/good/" not in i) for i in d["ids"]]
    assert all(np.float32(scores[i]) == s for i, s in zip(d["ids"], d["scores"]))
    assert man["classes"]["bottle"]["sha256"] == fullmetrics.sha256_of(root / "bottle.npz")
