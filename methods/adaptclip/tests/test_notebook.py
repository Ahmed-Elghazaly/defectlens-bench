"""Training schedule and resume discovery of the GPU notebooks; notebook metadata."""

import json
from pathlib import Path

import pytest

from adaptclip_repro import notebook as nb, parity, protocol

REPO = Path(__file__).resolve().parents[1]


def touch(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")


def test_latest_complete_epoch_needs_both_files(tmp_path):
    assert nb.latest_complete_epoch(tmp_path) == 0
    for n in (1, 2, 3):
        touch(tmp_path / f"epoch_{n}.pth")
    touch(tmp_path / "state_1.pth")
    touch(tmp_path / "state_2.pth")  # epoch 3 has no state (session died while saving): resume from 2
    assert nb.latest_complete_epoch(tmp_path) == 2


def test_find_previous_training_picks_most_epochs_outside_bundle(tmp_path):
    name = protocol.checkpoint_dirname("visa")
    a = tmp_path / "notebooks" / "u" / "gpu2" / "B2" / name
    b = tmp_path / "notebooks" / "u" / "gpu3" / "B2" / name
    inside = tmp_path / "datasets" / "u" / "code" / "repo" / "outputs" / "B2" / name
    for folder, n in ((a, 3), (b, 7), (inside, 15)):
        for k in range(1, n + 1):
            touch(folder / f"epoch_{k}.pth")
            touch(folder / f"state_{k}.pth")
    assert nb.find_previous_training(tmp_path, name, exclude=[tmp_path / "datasets"]) == b
    assert nb.find_previous_training(tmp_path / "nothing", name, exclude=[]) is None


def test_epoch_fits():
    assert nb.epoch_fits(elapsed_s=1000, deadline_s=5000, epoch_s=3000)  # 1000 + 3450 <= 5000
    assert not nb.epoch_fits(elapsed_s=2000, deadline_s=5000, epoch_s=3000)  # 2000 + 3450 > 5000


def test_train_losses_parses_patch_0004_lines_last_wins(tmp_path):
    log = tmp_path / "mvtec_10seed_1shot_train_log.txt"
    line = "26-11-22 20:12:54.957 - INFO: repro epoch={} global_loss={} local_loss={} seconds=20.5 peak_mem_bytes=7\n"
    log.write_text("noise\n" + line.format(1, 2.5, 4.0) + line.format(2, 2.0, 3.5) + line.format(2, 1.9, 3.4))
    assert nb.train_losses(tmp_path) == {1: {"global": 2.5, "local": 4.0, "seconds": 20.5, "peak_mem_bytes": 7},
                                         2: {"global": 1.9, "local": 3.4, "seconds": 20.5, "peak_mem_bytes": 7}}


def losses(g: float, loc: float) -> dict:
    return {"global": g, "local": loc}


def test_a1_rehearsal_verdict():
    a = {1: losses(2.0, 4.0)}
    noisy = {1: losses(2.001, 4.0)}
    assert nb.a1_rehearsal_verdict(a, noisy, {1: losses(2.002, 4.0)})["pass"]  # within 3 x the GPU's own noise
    assert not nb.a1_rehearsal_verdict(a, noisy, {1: losses(2.01, 4.0)})["pass"]
    assert nb.a1_rehearsal_verdict(a, a, {1: losses(2.0001, 4.0)})["pass"]  # identical live runs: 1e-4 floor
    assert not nb.a1_rehearsal_verdict(a, a, {1: losses(2.001, 4.0)})["pass"]
    with pytest.raises(ValueError, match="epochs differ"):
        nb.a1_rehearsal_verdict(a, a, {})


def test_gpu2_metadata_and_syntax():
    meta = json.loads((REPO / "kaggle" / "gpu2" / "kernel-metadata.json").read_text())
    assert meta["is_private"] == "true" and meta["enable_gpu"] == "true" and meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["kernel_sources"] == ["nanonanite/adaptclip-repro-data"]
    compile((REPO / "kaggle" / "gpu2" / "main.py").read_text(), "main.py", "exec")


def test_plan_session_from_previous_status(tmp_path):
    first = nb.plan_session(None, None, "abc")
    assert first == {"run_gate": True, "engine": None, "run_a2": True, "b3_done": []}
    prev = {"repo_commit": "abc", "engine": "single-pass", "A2_done": ["visa2mvtec"], "B3_done": ["mvtec2visa"],
            "G2": {"mvtec2visa": {"single_pass_identical": True, "patch_0001_identical": True},
                   "visa2mvtec": {"single_pass_identical": True, "patch_0001_identical": True}}}
    (tmp_path / "A2" / "visa2mvtec" / "summary").mkdir(parents=True)
    plan = nb.plan_session(prev, tmp_path, "abc")
    assert plan == {"run_gate": False, "engine": "single-pass", "run_a2": False, "b3_done": ["mvtec2visa"]}
    assert nb.plan_session(prev, tmp_path, "new")["run_gate"]  # other code: prove equality again
    assert nb.plan_session(prev, tmp_path / "x", "abc")["run_a2"]  # summary missing: A2 not really done
    prev["G2"]["visa2mvtec"]["single_pass_identical"] = False
    assert nb.plan_session(prev, tmp_path, "abc")["run_gate"]


def test_find_previous_status_by_session_name(tmp_path):
    real = tmp_path / "notebooks" / "u" / "adaptclip-repro-gpu2"
    other = tmp_path / "notebooks" / "u" / "adaptclip-repro-gpu1"
    copy = tmp_path / "datasets" / "u" / "code" / "repo" / "outputs" / "gpu1-v2"
    for folder, commit in ((real, "abc"), (other, "x"), (copy, "old")):
        folder.mkdir(parents=True)
        (folder / "STATUS.json").write_text(json.dumps({"repo_commit": commit}))
    status, root = nb.find_previous_status(tmp_path, "adaptclip-repro-gpu2")
    assert status["repo_commit"] == "abc" and root == real
    with pytest.raises(RuntimeError, match="expected one"):
        nb.find_previous_status(tmp_path, "adaptclip-repro-gpu9")


def test_gpu3_metadata_and_syntax():
    meta = json.loads((REPO / "kaggle" / "gpu3" / "kernel-metadata.json").read_text())
    assert meta["is_private"] == "true" and meta["enable_gpu"] == "true"
    assert meta["kernel_sources"] == ["nanonanite/adaptclip-repro-data", "nanonanite/adaptclip-repro-gpu2",
                                      "nanonanite/adaptclip-repro-gpu1"]
    source = (REPO / "kaggle" / "gpu3" / "main.py").read_text()
    compile(source, "main.py", "exec")
    assert 'PREVIOUS_SESSION = "adaptclip-repro-gpu2"' in source


def test_gpu4_metadata_and_syntax():
    meta = json.loads((REPO / "kaggle" / "gpu4" / "kernel-metadata.json").read_text())
    assert meta["id"] == "nanonanite/adaptclip-repro-gpu4" and meta["is_private"] == "true"
    assert meta["enable_gpu"] == "true" and meta["kernel_sources"] == ["nanonanite/adaptclip-repro-data"]
    source = (REPO / "kaggle" / "gpu4" / "main.py").read_text()
    compile(source, "main.py", "exec")
    assert "SEEDS = (10, 20, 30)" in source and '"--feature-cache"' in source


def test_viz1_metadata_and_syntax():
    meta = json.loads((REPO / "kaggle" / "viz1" / "kernel-metadata.json").read_text())
    assert meta["is_private"] == "true" and meta["enable_gpu"] == "true"
    assert meta["kernel_sources"] == ["nanonanite/adaptclip-repro-data", "nanonanite/adaptclip-repro-gpu2",
                                      "nanonanite/adaptclip-repro-gpu3"]
    compile((REPO / "kaggle" / "viz1" / "main.py").read_text(), "main.py", "exec")


def test_run_uses_the_working_folder(tmp_path):
    import sys

    nb.run([sys.executable, "-c", "import os; print(os.getcwd())"], tmp_path / "log.txt", cwd=tmp_path)
    assert (tmp_path / "log.txt").read_text().strip() == str(tmp_path.resolve())


def test_data2_metadata_and_syntax():
    meta = json.loads((REPO / "kaggle" / "data2" / "kernel-metadata.json").read_text())
    assert meta["is_private"] == "true" and meta["enable_gpu"] == "false" and meta["enable_internet"] == "true"
    assert meta["dataset_sources"] == ["nanonanite/adaptclip-repro-code"] and meta["kernel_sources"] == []
    compile((REPO / "kaggle" / "data2" / "main.py").read_text(), "main.py", "exec")


def test_gpu5_metadata_and_syntax():
    meta = json.loads((REPO / "kaggle" / "gpu5" / "kernel-metadata.json").read_text())
    assert meta["is_private"] == "true" and meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["kernel_sources"] == ["nanonanite/adaptclip-repro-data", "nanonanite/adaptclip-repro-data2",
                                      "nanonanite/adaptclip-repro-gpu2"]
    source = (REPO / "kaggle" / "gpu5" / "main.py").read_text()
    compile(source, "main.py", "exec")
    assert "2ba2f60eda87a36ddf5ad674fd62f150b1f9a5f5f92bfa7f14b5cd6e8b7db9bc" in (REPO / "ledgers" / "DATA.csv").read_text()


def test_gate_classes_exist_for_every_test_dataset():
    from adaptclip_repro import meta as meta_module

    for ds in nb.protocol.EXTRA_TEST_DATASETS:
        assert nb.GATE_CLASS[ds] in meta_module.FOLDER_DATASETS[ds][0]


def test_gpu6_metadata_and_authors_checkpoint():
    meta = json.loads((REPO / "kaggle" / "gpu6" / "kernel-metadata.json").read_text())
    assert meta["is_private"] == "true" and meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["id"] == "nanonanite/adaptclip-repro-gpu6"
    assert meta["kernel_sources"] == ["nanonanite/adaptclip-repro-data", "nanonanite/adaptclip-repro-data2"]
    source = (REPO / "kaggle" / "gpu6" / "main.py").read_text()
    compile(source, "main.py", "exec")
    sha = "90b95703879af490b6ce841e141625516db63d23fdaef4cf86731b3d7bb3b1bb"
    assert sha in source and sha in (REPO / "ledgers" / "DATA.csv").read_text()
    # the MVTec-trained checkpoint is the one every mvtec2<dataset> direction uses
    assert all(nb.protocol.DIRECTIONS[f"mvtec2{d}"].train == "mvtec" for d in nb.protocol.EXTRA_TEST_DATASETS)


def test_evaluate_uses_the_datasets_metrics_and_splits_shot_groups(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, log, env=None, cwd=None):
        calls.append([str(c) for c in cmd])
        if "eval" in cmd:  # what the runner leaves behind for each pass
            (tmp_path / "P5" / "mvtec2kvasir").mkdir(parents=True, exist_ok=True)
            for name in ("single_pass_run.json", "single_pass_console.log"):
                (tmp_path / "P5" / "mvtec2kvasir" / name).write_text(log.name)

    monkeypatch.setattr(nb, "run", fake_run)
    nb.evaluate("py", {}, "0", "mvtec2kvasir", tmp_path / "c.pth", tmp_path, tmp_path / "clip", tmp_path, "single-pass",
                tmp_path / "P5", tmp_path / "logs", shot_groups=[[0, 1], [2, 4]])
    evals = [c for c in calls if "eval" in c]
    assert [c[c.index("--shots") + 1:] for c in evals] == [["0", "1"], ["2", "4"]]
    assert all(c[c.index("--metrics") + 1:c.index("--shots")] == ["P-AUROC", "P-AP", "P-F1max"] for c in evals)
    assert "aggregate" in calls[-1]
    out = tmp_path / "P5" / "mvtec2kvasir"
    assert sorted(p.name for p in out.iterdir()) == [
        "single_pass_console_shots0-1.log", "single_pass_console_shots2-4.log",
        "single_pass_run_shots0-1.json", "single_pass_run_shots2-4.json"]


def test_evaluate_industrial_is_one_pass_with_six_metrics(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(nb, "run", lambda cmd, log, env=None, cwd=None: calls.append([str(c) for c in cmd]))
    nb.evaluate("py", {}, "0", "mvtec2btad", tmp_path / "c.pth", tmp_path, tmp_path / "clip", tmp_path, "single-pass",
                tmp_path / "P5", tmp_path / "logs")
    (ev,) = [c for c in calls if "eval" in c]
    assert ev[ev.index("--metrics") + 1:ev.index("--shots")] == nb.PAPER_METRICS
    assert ev[ev.index("--shots") + 1:] == ["0", "1", "2", "4"]


def test_image_modes_counts_and_accepts_what_the_official_transform_converts(tmp_path):
    from PIL import Image

    # gpu7-v1: Br35H holds 3 RGBA and 1 palette image; test.py's transform ends with image.convert('RGB')
    Image.new("RGB", (4, 4)).save(tmp_path / "a.jpg")
    Image.new("L", (4, 4)).save(tmp_path / "b.png")
    Image.new("RGBA", (4, 4)).save(tmp_path / "c.png")
    Image.new("P", (4, 4)).save(tmp_path / "d.png")
    info = {"test": {"c": [{"img_path": n} for n in ("a.jpg", "b.png", "c.png", "d.png")]}}
    assert nb.image_modes(tmp_path, info) == {"RGB": 1, "L": 1, "RGBA": 1, "P": 1}


def test_image_modes_refuses_high_bit_depth(tmp_path):
    from PIL import Image

    # convert('RGB') clips 16-bit values to 8 bits, which would change the input silently
    Image.new("I;16", (4, 4)).save(tmp_path / "e.png")
    with pytest.raises(ValueError, match="I;16"):
        nb.image_modes(tmp_path, {"test": {"c": [{"img_path": "e.png"}]}})


def test_gpu7_metadata_and_plan():
    meta = json.loads((REPO / "kaggle" / "gpu7" / "kernel-metadata.json").read_text())
    assert meta["is_private"] == "true" and meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["dataset_sources"] == ["nanonanite/adaptclip-repro-code", "nanonanite/anomalyvfm-repro-polyp"]
    assert "nanonanite/anomalyvfm-repro-medical" in meta["kernel_sources"]
    source = (REPO / "kaggle" / "gpu7" / "main.py").read_text()
    compile(source, "main.py", "exec")
    ns: dict = {}
    exec(source[source.index("AUTHORS_MVTEC_SHA256"):source.index("OUT.mkdir")], ns)  # the constants only
    for gpu_plan in (ns["PLAN"], ns["GATE"]):
        assert {d for _, dirs in gpu_plan.values() for d in dirs} == {f"mvtec2{d}" for d in nb.protocol.MEDICAL_TEST_DATASETS}
    gated = [d for _, dirs in ns["GATE"].values() for d in dirs]
    assert len(gated) == len(set(gated))  # a gate output folder per direction can exist only once
    ledger = (REPO / "ledgers" / "DATA.csv").read_text()
    assert ns["AUTHORS_MVTEC_SHA256"] in ledger and ns["OURS_MVTEC_SHA256"] in ledger


def test_gpu8_metadata_and_plan():
    meta = json.loads((REPO / "kaggle" / "gpu8" / "kernel-metadata.json").read_text())
    assert meta["id"] == "nanonanite/adaptclip-repro-gpu8" and meta["is_private"] == "true"
    assert meta["machine_shape"] == "NvidiaTeslaT4" and "nanonanite/anomalyvfm-repro-medical" in meta["kernel_sources"]
    source = (REPO / "kaggle" / "gpu8" / "main.py").read_text()
    compile(source, "main.py", "exec")
    ns: dict = {}
    exec(source[source.index("AUTHORS_MVTEC_SHA256"):source.index("OUT.mkdir")], ns)  # the constants only
    assert ns["PLAN"] == {"0": ("authors", ["mvtec2br35h"]), "1": ("ours", ["mvtec2br35h"])}
    assert ns["NORMAL_REFERENCES"] == ("br35h",) and ns["OUTPUT"] != "P5"  # gpu7's results stay apart
    assert "normal_references=NORMAL_REFERENCES" in source
    ledger = (REPO / "ledgers" / "DATA.csv").read_text()
    assert ns["AUTHORS_MVTEC_SHA256"] in ledger and ns["OURS_MVTEC_SHA256"] in ledger


def test_gpu9_phase7_plan_covers_17_sets_parity_first():
    meta = json.loads((REPO / "kaggle" / "gpu9" / "kernel-metadata.json").read_text())
    assert meta["id"] == "nanonanite/adaptclip-repro-gpu9" and meta["is_private"] == "true"
    for src in ("nanonanite/adaptclip-repro-data3", "nanonanite/adaptclip-repro-gpu3",
                "nanonanite/anomalyvfm-repro-medical", "nanonanite/adaptclip-repro-data2"):
        assert src in meta["kernel_sources"]
    source = (REPO / "kaggle" / "gpu9" / "main.py").read_text()
    compile(source, "main.py", "exec")
    ns: dict = {}
    exec(source[source.index("OURS_SHA256"):source.index("OUT.mkdir")], ns)  # the constants only
    tests = [nb.protocol.DIRECTIONS[d].test for dirs in ns["PLAN"].values() for d in dirs]
    assert sorted(tests) == sorted(set(tests)) and len(tests) == 17  # owner 2026-12-07 item 1
    assert set(tests) == set(nb.protocol.PHASE7_TEST_DATASETS) | {"mvtec", "visa", "btad", "mpdd", "ksdd", "dtd",
                                                                   "br35h", "kvasir", "endo"}
    assert nb.protocol.DIRECTIONS[ns["PLAN"]["0"][0]].train == "visa"  # MVTec AD: the VisA-trained checkpoint
    for dirs in ns["PLAN"].values():  # parity sets first: a parity failure stops before any new set starts
        measured = [nb.protocol.DIRECTIONS[d].test in parity.REFERENCE_RUNS for d in dirs]
        assert measured == sorted(measured, reverse=True)
    assert set(parity.REFERENCE_RUNS) | set(nb.protocol.NEW_DATASETS) == set(tests)
    assert ns["MAP_RUNS"] == ["0:10", "1:10", "2:10", "4:10"]
    assert set(ns["NORMAL_REFERENCES"]) == set(nb.protocol.IMAGE_ONLY)
    ledger = (REPO / "ledgers" / "DATA.csv").read_text()
    assert all(sha in ledger for sha in ns["OURS_SHA256"].values())


def test_evaluate_zero_shot_only_aggregates_only_zero_shot(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(nb, "run", lambda cmd, log, env=None, cwd=None: calls.append([str(c) for c in cmd]))
    nb.evaluate("py", {}, "1", "mvtec2kvasir", tmp_path / "c.pth", tmp_path, tmp_path / "clip", tmp_path, "single-pass",
                tmp_path / "P7", tmp_path / "logs", shot_groups=[[0]], map_runs=["0:10", "1:10"])
    agg = calls[-1]
    assert "aggregate" in agg and agg[agg.index("--shots") + 1:] == ["0"]
    ev = calls[0]
    assert ev[ev.index("--map-runs") + 1:] == ["0:10"]  # maps only for the shots this pass runs
