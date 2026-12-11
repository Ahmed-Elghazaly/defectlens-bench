"""The authors' log -> CSV -> mean ± std path on a synthetic log; environment pins vs upstream requirements."""

import tomllib
from pathlib import Path

import pandas as pd
import pytest
from tabulate import tabulate

from adaptclip_repro import results

REPO = Path(__file__).resolve().parents[1]
METRICS = ["I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "P-F1max", "P-AUPRO"]


def write_log(path: Path, values: dict[str, list[float]]) -> None:
    """A log file whose table is built exactly as test.py builds it (classes, then the 'Avg' row)."""
    msg = {"Name": [], **{m: [] for m in METRICS}}
    for name, vals in values.items():
        msg["Name"].append(name)
        for m, v in zip(METRICS, vals):
            msg[m].append(v)
    msg["Name"].append("Avg")
    for m in METRICS:
        msg[m].append(sum(msg[m]) / len(msg[m]))
    tab = tabulate(msg, headers="keys", tablefmt="pipe", floatfmt=".1f", numalign="center", stralign="center")
    path.write_text("22-11-26 10:00:00.000 - INFO: \n" + tab + "\n")


SEEDS = {10: {"a": [90.04] * 7, "b": [80.06] * 7}, 20: {"a": [91.0] * 7, "b": [80.0] * 7},
         30: {"a": [92.0] * 7, "b": [81.0] * 7}}


def test_official_csv_and_mean_std(tmp_path, patched_dir):
    csvs = []
    for seed, vals in SEEDS.items():
        log = tmp_path / f"visa_{seed}seed_1shot_test_log.txt"
        write_log(log, vals)
        csvs.append(tmp_path / f"visa_{seed}seed_1shot.csv")
        results.official_csv(patched_dir, log, csvs[-1])
    first = pd.read_csv(csvs[0])
    assert first["Name"].tolist() == ["a", "b", "Avg"]
    assert first.loc[0, "I-AUROC"] == 90.0 and first.loc[1, "I-AUROC"] == 80.1  # rounded to 1 decimal
    table = results.official_mean_std(patched_dir, csvs).set_index("Name")
    # class a: mean(90.0, 91.0, 92.0) = 91.0, sample std = 1.0
    assert table.loc["a", "I-AUROC"] == "91.0 ± 1.0"
    assert table.index.tolist() == ["a", "b", "Avg"]


def test_unpatched_mean_std_script_cannot_even_import(tmp_path, upstream_dir):
    with pytest.raises(NameError, match="Path"):
        results.load_upstream_tool(upstream_dir, "compute_fs_mean_std")


def test_full_precision_mean_std(tmp_path):
    files = []
    for seed, vals in SEEDS.items():
        df = pd.DataFrame([[n, *v] for n, v in vals.items()], columns=["Name", *METRICS])
        files.append(tmp_path / f"{seed}.csv")
        df.to_csv(files[-1], index=False)
    out = results.full_mean_std(files).set_index("Name")
    assert out.loc["a", "I-AUROC_mean"] == pytest.approx((90.04 + 91 + 92) / 3)
    assert out.loc["b", "P-AP_std"] == pytest.approx(pd.Series([80.06, 80.0, 81.0]).std(ddof=1))


def test_official_mean_std_needs_one_folder(tmp_path, patched_dir):
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    with pytest.raises(ValueError, match="one folder"):
        results.official_mean_std(patched_dir, [tmp_path / "x" / "a.csv", tmp_path / "y" / "b.csv"])


def parse_pins(lines: list[str]) -> dict[str, str]:
    pins = {}
    for line in lines:
        line = line.split("#")[0].strip()
        if "==" in line:
            name, version = line.split("==")
            pins[name.strip().lower()] = version.strip()
    return pins


def test_lock_pins_are_official_minus_documented_changes(upstream_dir):
    official = parse_pins((upstream_dir / "requirements.txt").read_text().splitlines())
    ours = parse_pins(tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["dependencies"])
    expected = dict(official)
    del expected["gradio"], expected["opencv-python"]  # unused / duplicate cv2 (DECISIONS 2026-11-22)
    expected["opencv-python-headless"] = "4.11.0.86"  # 4.12.0.88 needs numpy>=2 (KNOWLEDGE §2.4 item 12)
    expected["setuptools"] = "80.9.0"  # pkg_resources (item 13)
    assert ours == expected


def test_exported_lock_has_hashes_and_the_pins():
    lock = (REPO / "env" / "requirements.lock.txt").read_text()
    assert "--hash=sha256:" in lock
    for pin in ("torch==2.7.1", "numpy==1.26.2", "torchmetrics==1.7.3", "setuptools==80.9.0",
                "opencv-python-headless==4.11.0.86"):
        assert pin in lock
    assert "gradio" not in lock and "\nopencv-python==" not in lock


def write_setting(folder: Path, metrics: str, scores: str, prompts: str | None) -> None:
    folder.mkdir(parents=True)
    stem = "visa_10seed_1shot_test"
    (folder / f"{stem}_metrics_full.csv").write_text(metrics)
    (folder / f"{stem}_image_scores.csv").write_text(scores)
    (folder / f"{stem}_log.txt").write_text("22-11-26 10:00:00.000 - INFO: \n| Name | I-AUROC |\n| a | 90.0 |\n")
    if prompts is not None:
        (folder / f"{stem}_prompts.txt").write_text(prompts)


def test_compare_runs_identical_and_different(tmp_path):
    write_setting(tmp_path / "a", "Name,I-AUROC\na,0.9\n", "img,score\nx,0.5\n", "p1\n")
    write_setting(tmp_path / "b", "Name,I-AUROC\na,0.9\n", "img,score\nx,0.5\n", "p1\n")
    assert results.compare_runs(tmp_path / "a", tmp_path / "b", "visa", 1, 10) == []
    write_setting(tmp_path / "c", "Name,I-AUROC\na,0.9000001\n", "img,score\nx,0.5\n", None)
    problems = results.compare_runs(tmp_path / "a", tmp_path / "c", "visa", 1, 10)
    assert "visa_10seed_1shot_test_metrics_full.csv differs" in problems
    assert any("missing visa_10seed_1shot_test_prompts.txt" in p for p in problems)
