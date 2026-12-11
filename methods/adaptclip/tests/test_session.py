"""Gate verdicts, the per-shot aggregation (authors' way + unrounded) and the resume comparison."""

import pandas as pd
import pytest
import torch

from adaptclip_repro import protocol, session
from adaptclip_repro.runner import plan_eval

METRICS = ["I-AUROC", "P-AP"]


def write_setting(root, direction, k, s, value, prompts="p\n"):
    dataset = protocol.DIRECTIONS[direction].test
    d = session.setting_dir(root, direction, k, s)
    d.mkdir(parents=True)
    stem = protocol.log_stem(dataset, s, k)
    (d / f"{stem}_metrics_full.csv").write_text(f"Name,I-AUROC,P-AP\na,{value!r},{value / 2!r}\nb,80.0,40.0\n"
                                                f"Avg,{(value + 80) / 2!r},{(value / 2 + 40) / 2!r}\n")
    (d / f"{stem}_image_scores.csv").write_text("img_path,score\nx,0.5\n")
    (d / f"{stem}_log.txt").write_text(f"t - INFO: \n| Name | I-AUROC |\n| a | {value:.1f} |\n")
    if k:
        (d / f"{stem}_prompts.txt").write_text(prompts)
    rounded = [round(value, 1), round(value / 2, 1)]
    (d / f"{dataset}_{s}seed_{k}shot.csv").write_text(
        f"Name,I-AUROC,P-AP\na,{rounded[0]},{rounded[1]}\nb,80.0,40.0\nAvg,{(rounded[0] + 80) / 2:.1f},"
        f"{(rounded[1] + 40) / 2:.1f}\n")


def test_gate_identical_and_mismatch(tmp_path):
    pairs = plan_eval([0, 1], [10])
    for root in ("off", "sp", "no"):
        for k, s in pairs:
            write_setting(tmp_path / root, "mvtec2visa", k, s, 90.0)
    v = session.gate(tmp_path / "off", tmp_path / "sp", tmp_path / "no", "mvtec2visa", pairs, pairs)
    assert v["single_pass_identical"] and v["patch_0001_identical"]
    (session.setting_dir(tmp_path / "sp", "mvtec2visa", 1, 10) / "visa_10seed_1shot_test_prompts.txt").write_text("q\n")
    v = session.gate(tmp_path / "off", tmp_path / "sp", tmp_path / "no", "mvtec2visa", pairs, pairs)
    assert not v["single_pass_identical"] and v["single_pass"]["1:10"] == ["visa_10seed_1shot_test_prompts.txt differs"]
    assert v["patch_0001_identical"]


def test_aggregate_writes_authors_and_full_tables(tmp_path, patched_dir):
    values = {10: 90.04, 20: 91.0, 30: 92.0}
    for k, seeds in protocol.SHOT_SEEDS.items():
        for s in seeds:
            write_setting(tmp_path / "A2", "mvtec2visa", k, s, values[s])
    written = session.aggregate(tmp_path / "A2", "mvtec2visa", patched_dir, tmp_path / "summary")
    assert [p.name for p in written] == [f"visa_{k}shot_mean_std{x}.csv" for k in (1, 2, 4) for x in ("", "_full")]
    authors = pd.read_csv(tmp_path / "summary" / "visa_1shot_mean_std.csv").set_index("Name")
    assert authors.loc["a", "I-AUROC"] == "91.0 ± 1.0"  # mean/std of the rounded 90.0, 91.0, 92.0
    full = pd.read_csv(tmp_path / "summary" / "visa_1shot_mean_std_full.csv").set_index("Name")
    assert full.loc["a", "I-AUROC_mean"] == pytest.approx((90.04 + 91 + 92) / 3)
    assert (tmp_path / "summary" / "visa_10seed_0shot.csv").is_file()
    with pytest.raises(FileExistsError):
        session.aggregate(tmp_path / "A2", "mvtec2visa", patched_dir, tmp_path / "summary")


def test_resume_check(tmp_path):
    state = {p: {"w": torch.ones(3), "n": torch.tensor(5)} for p in ("textual_learner", "visual_learner", "pq_learner")}
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    torch.save(state, tmp_path / "a" / "epoch_2.pth")
    state["pq_learner"]["w"] = torch.ones(3) + 1e-6
    torch.save(state, tmp_path / "b" / "epoch_2.pth")
    report = session.resume_check(tmp_path / "a", tmp_path / "b", 2)
    assert report["same_structure"] and report["max_abs_diff"] == pytest.approx(1e-6, rel=0.2)


def test_aggregate_only_the_shots_that_ran(tmp_path, patched_dir):
    """gpu9-v1: Kvasir is zero-shot only in Phase 7; aggregate looked for 1-shot files and stopped the smoke."""
    write_setting(tmp_path / "A2", "mvtec2visa", 0, 10, 90.0)
    written = session.aggregate(tmp_path / "A2", "mvtec2visa", patched_dir, tmp_path / "summary", shots=[0])
    assert written == [] and (tmp_path / "summary" / "visa_10seed_0shot.csv").is_file()
