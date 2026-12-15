"""Tests of the gap-filling runners (benchmark/kaggle/gap): the Liver CT loader added to AnomalyVFM's tree, the
AdaptCLIP directions and meta.json files, and the check that AdaptCLIP's own sampler picks the standard draws."""

from __future__ import annotations

import csv
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GAP = ROOT / "benchmark" / "kaggle" / "gap"
sys.path[:0] = [str(ROOT / "benchmark"), str(ROOT / "methods" / "adaptclip" / "src")]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


avl = _load(GAP / "anomalyvfm_liver" / "main.py", "gap_avfm_liver")
acg = _load(GAP / "adaptclip_gap" / "main.py", "gap_adaptclip")


def test_liver_loader_is_registered_once_after_tn3k(tmp_path):
    tree = tmp_path / "tree"
    shutil.copytree(ROOT / "methods/anomalyvfm/third_party/AnomalyVFM/datasets", tree / "datasets")
    avl.register_liver(tree)
    text = (tree / "datasets" / "dataset.py").read_text()
    assert text.count("from datasets.liver_ct import LiverCTTestDataset") == 1
    assert text.count('"liver_ct", f"{DATASET_ROOT}/Liver_AD/hist_DIY"') == 1
    assert text.index(avl.ENTRY_ANCHOR) < text.index(avl.ENTRY)  # right after TN3K, inside DATASET_RESOURCES
    assert "class LiverCTTestDataset" in (tree / "datasets" / "liver_ct.py").read_text()


def test_liver_loader_refuses_a_changed_registry(tmp_path):
    (tmp_path / "datasets").mkdir()
    (tmp_path / "datasets" / "dataset.py").write_text("DATASET_RESOURCES = []\n")
    with pytest.raises(RuntimeError, match="anchor"):
        avl.register_liver(tmp_path)


def test_anomalyvfm_liver_variants_equal_the_p7_names():
    p7 = _load(ROOT / "benchmark/kaggle/rescore_p7/main.py", "gap_rescore")
    assert avl.VARIANTS == p7.AVFM_VARIANTS


def test_adaptclip_gap_directions_register_mvtec_trained_and_shared_metrics_only():
    from adaptclip_repro import protocol

    ns = dict(vars(protocol), DIRECTIONS=dict(protocol.DIRECTIONS))  # a copy: the installed module stays unchanged
    exec(compile(acg.PROTOCOL_ADDITION, "protocol.py", "exec"), ns)
    assert {d: (ns["DIRECTIONS"][d].train, ns["DIRECTIONS"][d].test) for d in ("mvtec2liver_ct", "mvtec2ksdd_whole")} \
        == {"mvtec2liver_ct": ("mvtec", "liver_ct"), "mvtec2ksdd_whole": ("mvtec", "ksdd_whole")}
    assert {"liver_ct", "ksdd_whole"} <= set(ns["NEW_DATASETS"])  # no official Evaluator: shared metrics only
    assert set(protocol.DIRECTIONS) & {"mvtec2liver_ct"} == set()  # the installed module itself is untouched


def test_adaptclip_gap_plan_covers_every_setting_once():
    runs = [(d, r) for jobs in acg.PLAN.values() for d, _, map_runs in jobs for r in map_runs]
    assert sorted(r for d, r in runs if d == "mvtec2liver_ct") == sorted(["0:10", *acg.FEW_SHOT_RUNS])
    assert [r for d, r in runs if d == "mvtec2ksdd_whole"] == ["0:10"]
    groups = [(d, k) for jobs in acg.PLAN.values() for d, gs, _ in jobs for g in gs for k in g]
    assert len(groups) == len(set(groups))  # no shot count of a direction runs twice


def test_liver_meta_lists_sorted_training_images_and_masks(tmp_path):
    hist = tmp_path / "Liver_AD" / "hist_DIY"
    for rel in ("train/good/b.png", "train/good/a.png", "test/good/img/1.png", "test/ungood/img/2.png"):
        (hist / rel).parent.mkdir(parents=True, exist_ok=True)
        (hist / rel).write_bytes(b"x")
    prep = {"roots": {"liver_ct": str(hist)},
            "tests": {"liver_ct": {"liver_ct": [["test/good/img/1.png", ""], ["test/ungood/img/2.png", ""]]}}}
    assert acg.liver_meta(tmp_path / "root", prep) == ["a.png", "b.png"]
    meta = json.loads((tmp_path / "root" / "meta.json").read_text())
    assert [i["img_path"] for i in meta["train"]["liver_ct"]] == ["train/good/a.png", "train/good/b.png"]
    assert [(i["mask_path"], i["anomaly"]) for i in meta["test"]["liver_ct"]] == [
        ("test/good/label/1.png", 0), ("test/ungood/label/2.png", 1)]
    assert (tmp_path / "root" / "train").resolve() == (hist / "train").resolve()


def test_check_draws_accepts_adaptclips_picks_and_refuses_others(tmp_path):
    import make_draws

    names = [f"{i:04d}.png" for i in range(50)]
    rows = make_draws.liver_rows(names)
    data = tmp_path / "data"
    data.mkdir()
    with open(data / "draws.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    run = tmp_path / "run" / "x"
    run.mkdir(parents=True)
    for k in (1, 2, 4):
        for seed in (10, 20, 30):  # what AdaptCLIP's PromptDataset writes: the meta.json img_path of each pick
            picks = make_draws.adaptclip_sampler(sorted(names), k, seed)
            (run / f"liver_ct_{seed}seed_{k}shot_test_prompts.txt").write_text(
                "".join(f"train/good/{n}\n" for n in picks))
    assert acg.check_draws(tmp_path / "run", data) == 9
    (run / "liver_ct_20seed_2shot_test_prompts.txt").write_text("train/good/0000.png\ntrain/good/0001.png\n")
    with pytest.raises(RuntimeError, match="2-shot seed 20"):
        acg.check_draws(tmp_path / "run", data)


def test_ksdd_meta_ignores_recorded_manifest_copies(tmp_path, monkeypatch):
    """Code bundles carry recorded copies of DATA2_MANIFEST.json (gap preflight v1 found two); only the one next to
    the archive is the data2 output."""
    import hashlib
    import zipfile

    from PIL import Image

    data2, copy = tmp_path / "input" / "data2", tmp_path / "input" / "bundle" / "P4-data"
    (data2 / "ksdd").mkdir(parents=True)
    copy.mkdir(parents=True)
    zp = data2 / "ksdd" / "KolektorSDD.zip"
    img, lab = tmp_path / "p.jpg", tmp_path / "p.bmp"
    Image.new("L", (8, 16)).save(img)
    Image.new("L", (8, 16)).save(lab)
    with zipfile.ZipFile(zp, "w") as z:
        z.write(img, "KolektorSDD/kos01/Part0.jpg")
        z.write(lab, "KolektorSDD/kos01/Part0_label.bmp")
    entry = {"files": {"ksdd_download": {"sha256": hashlib.sha256(zp.read_bytes()).hexdigest()}}}
    for d in (data2, copy):
        (d / "DATA2_MANIFEST.json").write_text(json.dumps(entry))
    data = tmp_path / "data"
    (data / "testsets").mkdir(parents=True)
    (data / "testsets" / "ksdd.csv").write_text("class,id,label\nksdd,kos01_Part0.jpg,0\n")
    monkeypatch.setattr(acg, "INPUT", tmp_path / "input")
    monkeypatch.setattr(acg, "TMP", tmp_path / "tmp")
    assert acg.ksdd_meta(tmp_path / "root", data) == 1


def _load(rel: str, name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gap_run_configure_sets_constants_and_refuses_unknown_names():
    import types

    gr = _load("benchmark/kaggle/gap/gap_run.py", "gap_run_t")
    runner = types.SimpleNamespace(ONLY=None, BATCH=True)
    gr.configure(runner, "x", {"btad"}, {"BATCH": False})
    assert sorted(runner.ONLY) == ["btad"]
    assert runner.BATCH is False
    with pytest.raises(AttributeError, match="no constant BATCHH"):
        gr.configure(runner, "x", {"btad"}, {"BATCHH": False})


def test_subspacead_flags_reach_the_workers():
    # the GPU workers are fresh processes: every constant a gap run may set must travel in SUBSPACEAD_FLAGS
    ss = _load("benchmark/kaggle/subspacead/main.py", "ss_flags_t")
    assert set(ss.flags()) == {"BATCH", "KEEP_ALL_SCORES", "KEEP_SEED", "REFS", "KEY"}
    src = (ROOT / "benchmark/kaggle/subspacead/main.py").read_text()
    entry = src[src.index('if __name__ == "__main__":'):]
    assert "SUBSPACEAD_FLAGS=json.dumps(flags())" in src
    for k in ss.flags():
        assert f'given["{k}"]' in entry


def test_subspacead_scores_job_covers_the_few_shot_sets_with_valid_settings():
    import ast

    from defectlens_bench.eval.protocol import FEW_SHOT_DATASETS

    tree = ast.parse((ROOT / "benchmark/kaggle/gap/subspacead_scores/main.py").read_text())
    consts = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
              if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("SETS", "SETTINGS")}
    assert consts["SETS"] == set(FEW_SHOT_DATASETS)
    ss = _load("benchmark/kaggle/subspacead/main.py", "ss_scores_t")
    assert set(consts["SETTINGS"]) <= set(ss.flags())
    assert consts["SETTINGS"]["KEEP_SEED"] not in ("10", "20", "30")  # no maps kept: seed 10's are in v3


def test_subspacead_own_draws_file_is_current():
    od = _load("benchmark/subspacead_own_draws.py", "own_draws_t")
    assert json.loads((ROOT / "benchmark/subspacead_own_draws.json").read_text()) == json.loads(
        json.dumps(od.collect()))


def test_subspacead_own_refs_use_its_references_and_rotation_key(tmp_path):
    ss = _load("benchmark/kaggle/subspacead/main.py", "ss_own_t")
    root = tmp_path / "mvtec"
    for rel in ("bottle/train/good/001.png", "bottle/train/good/007.png"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b"x")
    own = {"mvtec": {"bottle": {"sub_ds": "mvtec", "settings": {
        "1_0": {"shots": ["bottle/train/good/007.png"], "rank": 900},
        "2_0": {"shots": ["bottle/train/good/007.png", "bottle/train/good/001.png"], "rank": 950}}}}}
    jobs = [{"ds": "mvtec", "c": "bottle", "refs": {"1_10": ["x"]}}, {"ds": "mvtec", "c": "cable", "refs": {}}]
    out = ss.own_refs(jobs, own, {"mvtec": str(root)})
    assert len(out) == 1  # classes SubspaceAD did not run are dropped
    j = out[0]
    assert sorted(j["refs"]) == ["1_0", "2_0"]
    p7 = str((root / "bottle/train/good/007.png").resolve())
    assert j["refs"]["1_0"] == [p7] and j["ref_keys"][p7] == "mvtec/bottle/bottle/train/good/007.png"
    assert j["own_ranks"] == {"1_0": 900, "2_0": 950}
    own["mvtec"]["bottle"]["settings"]["1_1"] = {"shots": ["bottle/train/good/999.png"], "rank": 1}
    with pytest.raises(FileNotFoundError, match="999.png"):
        ss.own_refs(jobs, own, {"mvtec": str(root)})


def test_subspacead_parity_job_covers_the_recorded_sets():
    import ast

    tree = ast.parse((ROOT / "benchmark/kaggle/gap/subspacead_parity/main.py").read_text())
    consts = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
              if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("SETS", "SETTINGS")}
    assert consts["SETS"] == set(json.loads((ROOT / "benchmark/subspacead_own_draws.json").read_text()))
    ss = _load("benchmark/kaggle/subspacead/main.py", "ss_par_t")
    assert set(consts["SETTINGS"]) <= set(ss.flags()) and consts["SETTINGS"]["REFS"] == "own"


def test_subspacead_own_keys_use_the_path_inside_the_dataset(tmp_path):
    ss = _load("benchmark/kaggle/subspacead/main.py", "ss_key_t")
    root = tmp_path / "dtd"
    rel = "Blotchy_099/train/good/037.png"
    (root / rel).parent.mkdir(parents=True)
    (root / rel).write_bytes(b"x")
    draws = tmp_path / "draws.csv"
    draws.write_text("dataset,class,shots,seed,rank,id,path\n"
                     f"dtd_synthetic,Blotchy_099,1,10,0,train/good/037.png,{rel}\n")
    p = str((root / rel).resolve())
    jobs = [{"ds": "dtd_synthetic", "c": "Blotchy_099", "refs": {"1_10": [p]}}, {"ds": "headct", "c": "x", "refs": {}}]
    out = ss.own_keys(jobs, draws, {"dtd_synthetic": str(root)})
    assert out[0]["ref_keys"] == {p: f"dtd/Blotchy_099/{rel}"}  # SubspaceAD's id for DTD-Synthetic is "dtd"
    assert "ref_keys" not in out[1]  # no references (test-set sets): unchanged
    bad = [{"ds": "dtd_synthetic", "c": "Blotchy_099", "refs": {"1_10": [str(tmp_path / "other.png")]}}]
    with pytest.raises(RuntimeError, match="no draws.csv path"):
        ss.own_keys(bad, draws, {"dtd_synthetic": str(root)})


def test_subspacead_variant_follows_refs_and_key():
    ss = _load("benchmark/kaggle/subspacead/main.py", "ss_var_t")
    assert ss.r_variant() == "R-standard-draws"
    ss.KEY = "own"
    assert ss.r_variant() == "R-standard-draws-ownkey"
    ss.REFS = "own"
    assert ss.r_variant() == "R-own-draws-rerun"


def test_subspacead_ownkey_job_covers_the_few_shot_sets():
    import ast

    from defectlens_bench.eval.protocol import FEW_SHOT_DATASETS

    tree = ast.parse((ROOT / "benchmark/kaggle/gap/subspacead_ownkey/main.py").read_text())
    consts = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
              if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("SETS", "SETTINGS")}
    assert consts["SETS"] == set(FEW_SHOT_DATASETS) and consts["SETTINGS"]["KEY"] == "own"
    assert consts["SETTINGS"]["KEEP_ALL_SCORES"] is True  # the bootstrap needs every seed's scores
