"""Phase 7 combined table: seed means, name mapping, ledger rows and the markdown layout on toy outputs."""

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from adaptclip_repro import fullmetrics, p7table


def write_adapt(p7: Path, direction: str, shots: int, seed: int, rows: dict[str, dict]) -> None:
    d = p7 / direction / f"{shots}shot_seed{seed}"
    d.mkdir(parents=True)
    with open(d / f"x_{seed}seed_{shots}shot_fullmetrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Name", *fullmetrics.METRICS])
        for name, vals in rows.items():
            w.writerow([name, *[vals.get(m, float("nan")) for m in fullmetrics.METRICS]])


def test_few_shot_values_are_seed_means_in_points(tmp_path):
    for seed, v in ((10, 0.90), (20, 0.92), (30, 0.94)):
        write_adapt(tmp_path, "mvtec2btad", 1, seed, {"01": {"I-AUROC": v}, "mean": {"I-AUROC": v}})
    write_adapt(tmp_path, "mvtec2btad", 0, 10, {"mean": {"I-AUROC": 0.8}})
    write_adapt(tmp_path, "visa2mvtec", 0, 10, {"mean": {"P-AP": 0.5}})
    got = p7table.read_adaptclip(tmp_path)
    assert math.isclose(got[("btad", 1, "mean", "I-AUROC")], 92.0) and got[("btad", 0, "mean", "I-AUROC")] == 80.0
    assert got[("mvtec", 0, "mean", "P-AP")] == 50.0  # direction -> its test set


def test_anomalyvfm_names_and_average_rows(tmp_path):
    path = tmp_path / "f.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "category", *fullmetrics.METRICS])
        w.writerow(["thyro", "tn3k", *[0.5] * len(fullmetrics.METRICS)])
        w.writerow(["thyro", "Average", *[0.5] * len(fullmetrics.METRICS)])
    got = p7table.read_anomalyvfm(path)
    assert got[("tn3k", "mean", "P-AP")] == 50.0 and ("tn3k", "tn3k", "AUPRO@5") in got


def test_ledger_rows_drop_undefined_metrics_and_mark_seed_means():
    values = {("br35h", 0, "mean", "I-AUROC"): 95.5, ("br35h", 0, "mean", "P-AP"): float("nan"),
              ("br35h", 2, "mean", "I-AUROC"): 94.0}
    rows = p7table.ledger_rows(values, "gpu9-v1-P7-ours", "ours", {"br35h": "mvtec"})
    assert [(r["shots"], r["seed"], r["metric"]) for r in rows] == [(0, 10, "I-AUROC"), (2, "mean", "I-AUROC")]


def test_markdown_lists_only_metrics_some_method_reports():
    adapt = {("headct", 0, "mean", "I-AUROC"): 90.123, ("headct", 1, "mean", "I-AUROC"): 91.0}
    vfm = {"released RADIO": {("headct", "mean", "I-AUROC"): 93.0, ("headct", "mean", "P-AP"): float("nan")}}
    text = p7table.markdown(adapt, vfm, {"AdaptCLIP": "gpu9-v1"})
    lines = text.splitlines()
    assert lines[0] == ("| Dataset | Metric | AdaptCLIP (ours) 0-shot | AdaptCLIP (ours) 1-shot | AdaptCLIP (ours) 2-shot"
                        " | AdaptCLIP (ours) 4-shot | AnomalyVFM released RADIO 0-shot |")
    assert lines[2] == "| HeadCT | Image AUROC | 90.12% | 91.00% | — | — | 93.00% |"
    assert len([x for x in lines if x.startswith("| HeadCT")]) == 1  # Pixel AP: nan everywhere, so no row
    assert "Run ids: AdaptCLIP: gpu9-v1." in text


def test_results_rows_one_run_id_per_direction_and_no_double_append(tmp_path):
    values = {("mvtec", 0, "mean", "I-AUROC"): 92.5, ("btad", 0, "mean", "I-AUROC"): 92.3}
    rows = p7table.results_rows(values, "gpu9-v1")
    assert sorted({(r["run_id"], r["train_dataset"]) for r in rows}) == [
        ("gpu9-v1-P7-ours-mvtec2btad", "mvtec"), ("gpu9-v1-P7-ours-visa2mvtec", "visa")]
    ledger = tmp_path / "RESULTS.csv"
    ledger.write_text(",".join(rows[0]) + "\n")
    assert p7table.append_results(ledger, rows) == 2
    with pytest.raises(ValueError, match="already"):
        p7table.append_results(ledger, rows)


def test_level_only_files_skip_missing_columns(tmp_path):
    """Regression (gpu9-v1 smoke): image-only sets (HeadCT) and pixel-only sets (Kvasir) write only their own
    metric columns; the reader must take what is there, not fail on the absent ones."""
    for direction, cols in (("mvtec2headct", ["I-AUROC", "I-AP"]), ("mvtec2kvasir", ["P-AUROC", "AUPRO@5"])):
        d = tmp_path / direction / "0shot_seed10"
        d.mkdir(parents=True)
        (d / "x_10seed_0shot_fullmetrics.csv").write_text(
            "Name," + ",".join(cols) + "\nmean," + ",".join("0.5" for _ in cols) + "\n")
    got = p7table.read_adaptclip(tmp_path)
    assert got == {("headct", 0, "mean", "I-AUROC"): 50.0, ("headct", 0, "mean", "I-AP"): 50.0,
                   ("kvasir", 0, "mean", "P-AUROC"): 50.0, ("kvasir", 0, "mean", "AUPRO@5"): 50.0}
    vfm = tmp_path / "v.csv"
    vfm.write_text("dataset,category,I-AUROC\nheadct,Average,0.9\n")
    assert p7table.read_anomalyvfm(vfm) == {("headct", "mean", "I-AUROC"): 90.0}


SMOKE = Path(__file__).resolve().parents[1] / "outputs" / "gpu9-v1" / "smoke"


@pytest.mark.skipif(not SMOKE.is_dir(), reason="gpu9-v1 smoke outputs not in this checkout")
def test_cli_end_to_end_on_real_smoke_outputs(tmp_path, monkeypatch):
    """Integration on real Kaggle files (gpu9-v1 smoke, 8-image subsets): the CLI writes the table and appends
    ledger rows once per direction; a toy AnomalyVFM folder stands in for gpu8 (all 10 columns, nan where undefined,
    as patch 0010 writes them)."""
    vfm = tmp_path / "vfm"
    for model in ("released", "code"):
        (vfm / model).mkdir(parents=True)
        (vfm / model / "fullmetrics.csv").write_text(
            "dataset,category," + ",".join(fullmetrics.METRICS) + "\n"
            "headct,Average,0.9," + ",".join(["0.8"] * 2 + ["nan"] * 5 + ["0.7"] * 2) + "\n")
        (vfm / model / "image_scores.csv").write_text(
            "dataset,category,path,label,score\n" + "".join(f"headct,headct,{i}.png,{i % 2},{i / 10}\n" for i in range(10)))
    ledger = tmp_path / "RESULTS.csv"
    with open(Path(__file__).resolve().parents[1] / "ledgers" / "RESULTS.csv", newline="") as f:
        ledger.write_text(f.readline())  # the real header only
    table = tmp_path / "T.md"
    argv = ["p7table", "--adaptclip-p7", str(SMOKE), "--anomalyvfm", str(vfm), "--adaptclip-run", "smoke",
            "--anomalyvfm-run", "toy", "--table", str(table), "--append-results", str(ledger)]
    monkeypatch.setattr("sys.argv", argv)
    p7table.main()
    lines = table.read_text().splitlines()
    i = lines.index(next(x for x in lines if x.startswith("Image-level 95% intervals")))
    head = [x for x in lines[:i] if x.startswith("| HeadCT | Image AUROC")]
    assert len(head) == 1 and head[0].endswith("| 90.00% | 90.00% |")
    assert not any(x.startswith("| HeadCT | Pixel") for x in lines)  # image-only set: no pixel rows
    assert any(x.startswith("| Kvasir | Pixel AUROC") and x.count("—") >= 5 for x in lines)  # zero-shot only
    assert any(x.startswith("| DAGM | Image AUROC") and "± " in x for x in lines)  # few-shot seed spread
    assert any(x.startswith("| HeadCT | Image AUROC | [") for x in lines[i:])
    assert not any(x.startswith("| Kvasir") for x in lines[i:])  # pixel-only set: no image intervals
    with open(ledger, newline="") as f:
        rows = list(csv.DictReader(f))
    assert {r["run_id"] for r in rows} >= {"smoke-P7-ours-visa2mvtec", "smoke-P7-ours-mvtec2dagm"}
    assert all(r["train_dataset"] == ("visa" if r["test_dataset"] == "mvtec" else "mvtec") for r in rows)
    with pytest.raises(ValueError, match="already"):
        p7table.main()  # second run refuses double ledger rows


def test_seed_spread_is_sample_std_in_points_and_shown_in_few_shot_cells(tmp_path):
    for seed, v in ((10, 0.90), (20, 0.92), (30, 0.94)):
        write_adapt(tmp_path, "mvtec2btad", 1, seed, {"mean": {"I-AUROC": v}})
    write_adapt(tmp_path, "mvtec2btad", 0, 10, {"mean": {"I-AUROC": 0.8}})
    spread = p7table.read_adaptclip_spread(tmp_path)
    assert math.isclose(spread[("btad", 1, "mean", "I-AUROC")], 2.0)  # std(90, 92, 94), ddof=1
    assert ("btad", 0, "mean", "I-AUROC") not in spread  # one run: no spread
    text = p7table.markdown(p7table.read_adaptclip(tmp_path), {}, {"AdaptCLIP": "x"}, spread=spread)
    assert "| BTAD | Image AUROC | 80.00% | 92.00% ± 2.00 | — | — |" in text


def test_bootstrap_interval_is_deterministic_contains_estimate_and_degenerates_when_separated():
    rng = np.random.default_rng(1)
    labels = np.r_[np.zeros(40), np.ones(20)]
    scores = rng.normal(size=60) + labels
    groups = {"a": (scores, labels), "b": (scores[::-1].copy(), labels[::-1].copy())}
    got = p7table.image_intervals(groups, n=200)
    assert got == p7table.image_intervals(groups, n=200)  # fixed seed
    point = np.mean([fullmetrics.image_metrics(s, y)["I-AUROC"] for s, y in groups.values()]) * 100
    lo, hi = got["I-AUROC"]
    assert lo < point < hi and hi - lo > 1
    sep = p7table.image_intervals({"a": (labels.copy(), labels)}, n=50)
    assert sep["I-AUROC"] == (100.0, 100.0)
    assert p7table.image_intervals({"a": (scores, np.ones(60))}, n=10) == {}  # one label only: undefined


@pytest.mark.skipif(not SMOKE.is_dir(), reason="gpu9-v1 smoke outputs not in this checkout")
def test_image_score_files_reproduce_the_csv_point_values():
    """The 'score' column of the real image_scores files is the one fullmetrics scored (I-AUROC equal to the CSV)."""
    groups = p7table.read_adaptclip_image_scores(SMOKE)
    with open(next((SMOKE / "mvtec2dagm" / "0shot_seed10").glob("*_fullmetrics.csv")), newline="") as f:
        want = {r["Name"]: float(r["I-AUROC"]) for r in csv.DictReader(f)}
    got = {c: fullmetrics.image_metrics(s, y)["I-AUROC"] for c, (s, y) in groups["dagm"].items()}
    assert got == {c: want[c] for c in got}
    assert "kvasir" not in groups or all(len(set(y)) < 2 for _, y in groups["kvasir"].values())


def test_intervals_only_where_the_main_table_has_the_metric():
    """Regression (gpu8 + gpu9 table): AnomalyVFM's image_scores carry placeholder labels on pixel-only sets (half
    'normal'), where its own CSV leaves image metrics undefined; no interval may be printed there."""
    vfm = {"m": {("kvasir", "mean", "P-AP"): 57.0, ("kvasir", "mean", "I-AUROC"): float("nan"),
                 ("headct", "mean", "I-AUROC"): 94.0}}
    iv = {"AnomalyVFM m 0-shot": {"kvasir": {"I-AUROC": (45.0, 55.0)}, "headct": {"I-AUROC": (90.0, 97.0)}}}
    lines = p7table.markdown({}, vfm, {"x": "y"}, intervals=iv).splitlines()
    assert "| HeadCT | Image AUROC | [90.00, 97.00] |" in lines
    assert not any(x.startswith("| Kvasir | Image") for x in lines)


def test_table_carries_the_dataset_protocol_notes():
    text = p7table.markdown({}, {}, {"x": "y"})
    assert "KSDD: not the same test set." in text and "stay in the test set" in text
