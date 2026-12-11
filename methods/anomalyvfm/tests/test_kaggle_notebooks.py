"""Kaggle notebook folders: private, the intended hardware, the code bundle as input, code that compiles (D1+)."""

import json
from pathlib import Path

import pytest

from anomalyvfm_repro import bundle

KAGGLE = Path(__file__).resolve().parents[1] / "kaggle"


@pytest.mark.parametrize("name,gpu", [("d1_weights", "false"), ("d2_sample", "false"), ("d3_evalsets", "false"),
                                      ("g1_session", "true"), ("b_session", "true"), ("b3_eval", "true"),
                                      ("p4_eval", "true"), ("m_data", "false"),
                                      ("m_eval", "true"), ("m_polyp_eval", "true"), ("p7_eval", "true")])
def test_notebook_metadata_and_syntax(name, gpu):
    meta = json.loads((KAGGLE / name / "kernel-metadata.json").read_text())
    assert meta["is_private"] == "true" and meta["enable_gpu"] == gpu and meta["enable_internet"] == "true"
    assert meta["id"].startswith(f"{bundle.KAGGLE_USER}/") and meta["kernel_type"] == "script"
    assert f"{bundle.KAGGLE_USER}/{bundle.DATASET_SLUG}" in meta["dataset_sources"]
    # the output is mounted under /kaggle/input/notebooks/<user>/<slug>/: no loader word in that path (K§2.1)
    assert not any(w in meta["id"] for w in ("train", "test", "good", "bad"))
    code = KAGGLE / name / meta["code_file"]
    compile(code.read_text(), str(code), "exec")


def test_d2_attaches_the_weights_notebook():
    meta = json.loads((KAGGLE / "d2_sample" / "kernel-metadata.json").read_text())
    d1 = json.loads((KAGGLE / "d1_weights" / "kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == [d1["id"]]


def test_d3_attaches_adaptclip_data_read_only():
    meta = json.loads((KAGGLE / "d3_evalsets" / "kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == ["nanonanite/adaptclip-repro-data"]  # attached, never pushed to (AGENTS.md)


def test_gpu1_inputs_and_probe_compile():
    import ast

    meta = json.loads((KAGGLE / "g1_session" / "kernel-metadata.json").read_text())
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["kernel_sources"] == ["nanonanite/anomalyvfm-repro-weights", "nanonanite/anomalyvfm-repro-sample",
                                      "nanonanite/anomalyvfm-repro-evalsets"]
    tree = ast.parse((KAGGLE / "g1_session" / "main.py").read_text())
    probe = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                 and getattr(n.targets[0], "id", "") == "probe")
    compile(ast.literal_eval(probe), "probe", "exec")  # the G1 probe string is valid Python


@pytest.mark.parametrize("name", ["g1_session", "b_session", "b3_eval", "p4_eval", "p7_eval"])
def test_manifests_the_gpu_notebook_checks_are_tracked_by_git(name):
    """GPU1 v1 stopped because .gitignore's `weights/` hid outputs/D1-weights/v2/weights/WEIGHTS_MANIFEST.json."""
    import re
    import subprocess

    repo = KAGGLE.parent
    tracked = set(subprocess.run(["git", "ls-files"], cwd=repo, capture_output=True, text=True).stdout.splitlines())
    code = (KAGGLE / name / "main.py").read_text()
    used = re.findall(r'rec((?: / "[^"]+")*? / "[^"]+\.json")', code)  # rec / "a" / ... / "X.json"
    paths = ["outputs/" + "/".join(re.findall(r'"([^"]+)"', chain)) for chain in used]
    assert len(paths) >= 3
    for path in paths:
        assert path in tracked, path


def test_gpu2_uses_the_same_inputs_as_gpu1_and_its_deadlines_fit_kaggle():
    """Kaggle: the notebook must finish within 12 h to save (K§4); training stops at 10.5 h, evaluation by 11 h."""
    import ast

    g1 = json.loads((KAGGLE / "g1_session" / "kernel-metadata.json").read_text())
    b = json.loads((KAGGLE / "b_session" / "kernel-metadata.json").read_text())
    assert b["kernel_sources"] == g1["kernel_sources"] and b["machine_shape"] == "NvidiaTeslaT4"
    assert b["id"] != g1["id"]
    tree = ast.parse((KAGGLE / "b_session" / "main.py").read_text())
    hours = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("TRAIN_DEADLINE", "EVAL_LATEST"):
            hours[n.targets[0].id] = ast.literal_eval(n.value.right.left)  # T0 + <hours> * 3600
    assert hours == {"TRAIN_DEADLINE": 10.5, "EVAL_LATEST": 11.0}


def test_gpu3_evaluates_session_2s_models_with_the_shared_configs():
    """GPU session 2 evaluated the paper model with test.py's defaults (load refused); session 3 takes its flags from
    anomalyvfm_repro.configs, which must hold the very flags session 2 trained with."""
    import ast
    import subprocess

    from anomalyvfm_repro import configs

    b2 = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.walk(ast.parse((KAGGLE / "b_session" / "main.py")
          .read_text())) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("CODE", "PAPER")}
    assert b2 == {"CODE": configs.CODE, "PAPER": configs.PAPER}
    meta = json.loads((KAGGLE / "b3_eval" / "kernel-metadata.json").read_text())
    b = json.loads((KAGGLE / "b_session" / "kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == ["nanonanite/anomalyvfm-repro-weights", "nanonanite/anomalyvfm-repro-evalsets",
                                      b["id"]] and meta["machine_shape"] == "NvidiaTeslaT4"
    code = (KAGGLE / "b3_eval" / "main.py").read_text()
    assert "configs.eval_flags(name)" in code and '"--peft-type"' not in code  # no hand-written model flags
    tracked = set(subprocess.run(["git", "ls-files"], cwd=KAGGLE.parent, capture_output=True, text=True)
                  .stdout.splitlines())
    needed = ["outputs/B-gpu2/v1/STATUS.json", "outputs/D1-weights/v2/weights/WEIGHTS_MANIFEST.json",
              "outputs/D3-evalsets/v1/EVALSETS_MANIFEST.json"]
    needed += [f"outputs/B-gpu2/v1/B3/code/{f}" for f in ("results.csv", "results_dataset.csv", "image_scores.csv")]
    assert [p for p in needed if p not in tracked] == []


def test_gpu4_archives_match_the_committed_manifest_and_the_loaders_folders(anomalyvfm_dir):
    """Phase 4 reads AdaptCLIP-Repro's data2 output (attached read-only, never pushed to): every archive it uses
    must be in the committed manifest copy, and each link name must be the folder datasets/dataset.py reads."""
    import ast
    import re
    import subprocess

    from anomalyvfm_repro import setcheck

    meta = json.loads((KAGGLE / "p4_eval" / "kernel-metadata.json").read_text())
    b = json.loads((KAGGLE / "b_session" / "kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == ["nanonanite/anomalyvfm-repro-weights", b["id"], "nanonanite/adaptclip-repro-data2"]
    assert "adaptclip" not in meta["id"]
    tree = ast.parse((KAGGLE / "p4_eval" / "main.py").read_text())
    consts = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign)
              and getattr(n.targets[0], "id", "") in ("ARCHIVES", "DATASETS")}
    assert sorted(consts["DATASETS"]) == sorted(consts["ARCHIVES"]) and set(consts["DATASETS"]) <= set(setcheck.EXPECTED)
    manifest = KAGGLE.parent / "outputs" / "P4-data" / "DATA2_MANIFEST.json"
    d2 = json.loads(manifest.read_text())
    assert d2["kind"] == "adaptclip-repro-data2"
    folders = dict(re.findall(r'DatasetProperties\(\s*"(\w+)",\s*f"\{DATASET_ROOT\}/([^"]+)"',
                              (anomalyvfm_dir / "datasets" / "dataset.py").read_text()))
    for ds, (entry, rel, _inner, folder) in consts["ARCHIVES"].items():
        assert d2["files"][entry]["file"] == rel.split("/")[-1] and len(d2["files"][entry]["sha256"]) == 64, ds
        assert folders[ds] == folder, ds
    tracked = subprocess.run(["git", "ls-files", str(manifest)], cwd=KAGGLE.parent, capture_output=True,
                             text=True).stdout.strip()
    assert tracked == "outputs/P4-data/DATA2_MANIFEST.json"
    code = (KAGGLE / "p4_eval" / "main.py").read_text()
    assert "configs.eval_flags" in code and '"--peft-type"' not in code


def test_gpu5_links_every_medical_folder_the_loaders_read_from_the_recorded_archives(anomalyvfm_dir):
    """Each ./data/<folder> link must be a folder datasets/dataset.py reads for a medical set, and each archive path
    it unpacks must exist in the M-data listings committed in outputs/M-data/v1."""
    import ast
    import re
    import subprocess

    from anomalyvfm_repro import compare, medsets, setcheck

    meta = json.loads((KAGGLE / "m_eval" / "kernel-metadata.json").read_text())
    b = json.loads((KAGGLE / "b_session" / "kernel-metadata.json").read_text())
    m = json.loads((KAGGLE / "m_data" / "kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == ["nanonanite/anomalyvfm-repro-weights", b["id"], m["id"]]
    tree = ast.parse((KAGGLE / "m_eval" / "main.py").read_text())
    c = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign)
         and getattr(n.targets[0], "id", "") in ("DATASETS", "UNPACK", "LINKS")}
    assert sorted(c["DATASETS"]) == sorted(compare.GROUPS["medical_image"] + compare.GROUPS["medical_pixel"])
    assert set(c["DATASETS"]) <= set(setcheck.EXPECTED) and set(c["UNPACK"]) == {a.key for a in medsets.ARCHIVES}
    paths = dict(re.findall(r'DatasetProperties\(\s*"(\w+)",\s*f"\{DATASET_ROOT\}/([^"]+)"',
                            (anomalyvfm_dir / "datasets" / "dataset.py").read_text()))
    for ds in c["DATASETS"]:
        assert paths[ds].split("/")[0] in c["LINKS"], ds  # its top folder is linked
    manifest = KAGGLE.parent / "outputs" / "M-data" / "v1" / "medical" / "MEDICAL_MANIFEST.json"
    folders = {k: set(v["folders"]) for k, v in json.loads(manifest.read_text())["listings"].items()}
    inner = {"isbi": [("isic_test_data", "ISBI2016_ISIC_Part1_Test_Data"), ("isic_test_gt", "ISBI2016_ISIC_Part1_Test_GroundTruth")],
             "polyp": [("polyp_testdataset", "TestDataset/CVC-ClinicDB/images")],
             "EndoTect_2020_Segmentation_Test_Dataset": [("endotect_test", "EndoTect_2020_Segmentation_Test_Dataset/images")],
             "thyro": [("tn3k", "Thyroid Dataset/tn3k/test-image")]}
    for folder, needs in inner.items():
        assert c["LINKS"][folder][0] == "sets"
        for key, inside in needs:
            assert inside in folders[key], (folder, key, inside)
    tracked = subprocess.run(["git", "ls-files", "outputs/M-data/v1"], cwd=KAGGLE.parent, capture_output=True,
                             text=True).stdout.split()
    assert "outputs/M-data/v1/medical/MEDICAL_MANIFEST.json" in tracked
    assert "configs.eval_flags" in (KAGGLE / "m_eval" / "main.py").read_text()


def test_gpu6_reads_the_whole_polyp_sets_from_the_figshare_file_where_the_loaders_look(anomalyvfm_dir):
    """Session 6: the polyp dataset and session 5's inputs are attached; each evaluated set's loader folder is a set
    of the figshare file with the count the data check expects; the PraNet folders compared exist in M-data's listing."""
    import ast
    import re

    from anomalyvfm_repro import medsets, setcheck

    meta = json.loads((KAGGLE / "m_polyp_eval" / "kernel-metadata.json").read_text())
    m5 = json.loads((KAGGLE / "m_eval" / "kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == m5["kernel_sources"]
    assert f"{bundle.KAGGLE_USER}/{medsets.POLYP_DATASET}" in meta["dataset_sources"]
    tree = ast.parse((KAGGLE / "m_polyp_eval" / "main.py").read_text())
    c = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign)
         and getattr(n.targets[0], "id", "") in ("DATASETS", "OVERLAP")}
    assert c["DATASETS"] == ["cvc_clinicdb", "kvasir"]
    paths = dict(re.findall(r'DatasetProperties\(\s*"(\w+)",\s*f"\{DATASET_ROOT\}/([^"]+)"',
                            (anomalyvfm_dir / "datasets" / "dataset.py").read_text()))
    for ds in c["DATASETS"]:
        top, folder = paths[ds].split("/")
        assert top == "polyp" and setcheck.EXPECTED[ds] == medsets.POLYP_COUNTS[folder], ds
    manifest = KAGGLE.parent / "outputs" / "M-data" / "v1" / "medical" / "MEDICAL_MANIFEST.json"
    listed = set(json.loads(manifest.read_text())["listings"]["polyp_testdataset"]["folders"])
    for a, b in c["OVERLAP"].items():
        assert {f"{a}/images", f"{a}/masks"} <= listed and b in medsets.POLYP_COUNTS, a
    code = (KAGGLE / "m_polyp_eval" / "main.py").read_text()
    assert "configs.eval_flags" in code and "medsets.check_polyp_file(POLYP)" in code


def test_p7_runs_17_sets_measured_first_and_gates_every_measured_one():
    """Registry P7-eval / P7-parity (owner 2026-12-07): 17 sets, both models, parity on the 15 measured ones."""
    import ast

    from anomalyvfm_repro import parity, setcheck

    tree = ast.parse((KAGGLE / "p7_eval" / "main.py").read_text())
    consts = {n.targets[0].id: n.value for n in tree.body if isinstance(n, ast.Assign)
              and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("MEASURED", "NEW", "MODELS_RUN")}
    measured, new = ast.literal_eval(consts["MEASURED"]), ast.literal_eval(consts["NEW"])
    assert len(set(measured + new)) == 17 and new == ["ksdd2", "dagm"]
    for model in ast.literal_eval(consts["MODELS_RUN"]).values():
        assert sorted(parity.REFERENCE_RUNS[model]) == sorted(measured)
    assert set(measured + new) - {"mvtec_ad", "visa"} <= set(setcheck.EXPECTED)
    meta = json.loads((KAGGLE / "p7_eval" / "kernel-metadata.json").read_text())
    assert "nanonanite/adaptclip-repro-data3" in meta["kernel_sources"]
    assert "mhskjelvareid/dagm-2007-competition-dataset-optical-inspection" in meta["dataset_sources"]
