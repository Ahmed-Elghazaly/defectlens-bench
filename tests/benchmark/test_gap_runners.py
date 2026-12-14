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
