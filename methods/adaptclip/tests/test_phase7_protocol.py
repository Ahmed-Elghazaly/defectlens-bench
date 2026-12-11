"""Phase 7 (owner 2026-12-07): the new test sets, their metric levels and shots, and the runner options that turn
off the official Evaluator and save maps."""

from pathlib import Path

from adaptclip_repro import protocol, runner


def test_phase7_directions_and_levels():
    for d in ("headct", "brainmri", "isic", "clinicdb", "colondb", "tn3k", "ksdd2", "dagm"):
        assert protocol.DIRECTIONS[f"mvtec2{d}"].train == "mvtec"  # the paper's rule: MVTec-trained for all but MVTec
    assert protocol.metrics_for("headct") == protocol.metrics_for("brainmri") == protocol.IMAGE_METRICS
    for d in ("isic", "clinicdb", "colondb", "tn3k", "kvasir", "endo"):
        assert protocol.metrics_for(d) == protocol.PIXEL_METRICS and d in protocol.ZERO_SHOT_ONLY
    assert protocol.metrics_for("ksdd2") == protocol.metrics_for("dagm") == protocol.IMAGE_METRICS + protocol.PIXEL_METRICS
    assert not set(protocol.NEW_DATASETS) & {"mvtec", "visa", "btad", "mpdd", "ksdd", "dtd", "br35h", "kvasir", "endo"}


def test_single_pass_command_phase7_options():
    d = protocol.DIRECTIONS["mvtec2dagm"]
    base = runner.single_pass_command("py", d, Path("/up"), Path("/data"), Path("/ck.pth"), Path("/out/x"), [(0, 10)])
    assert "--no-official" not in base and "--map-runs" not in base  # defaults: unchanged command
    cmd = runner.single_pass_command("py", d, Path("/up"), Path("/data"), Path("/ck.pth"), Path("/out/x"),
                                     [(0, 10), (1, 10)], ["I-AUROC"], official=False, map_runs=[(0, 10), (1, 10)])
    assert cmd[cmd.index("--no-official") - 1] == "I-AUROC"
    i = cmd.index("--map-runs")
    assert cmd[i + 1:i + 5] == ["0:10", "1:10", "--map-root", "/out/x/maps"]
    assert runner.map_pairs(["0:10", "4:30"]) == [(0, 10), (4, 30)]


def test_expected_outputs_without_official_metrics():
    names = [p.name for p in runner.expected_eval_outputs(Path("/o"), "dagm", 1, 20, official=False)]
    assert names == ["dagm_20seed_1shot_test_image_scores.csv", "dagm_20seed_1shot_test_run_info.json",
                     "dagm_20seed_1shot_test_fullmetrics.csv", "dagm_20seed_1shot_test_prompts.txt"]
    full = [p.name for p in runner.expected_eval_outputs(Path("/o"), "mvtec", 0, 10, full=True)]
    assert "mvtec_10seed_0shot_test_log.txt" in full and "mvtec_10seed_0shot_test_fullmetrics.csv" in full
