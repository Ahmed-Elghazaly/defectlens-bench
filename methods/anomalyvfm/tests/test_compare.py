"""Results comparison against the authors' per-class files (S5)."""

import csv

import pytest

from anomalyvfm_repro import compare as cmp


def write(path, rows, dataset="mvtec_ad"):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Dataset", "Category", *cmp.METRICS])
        for cat, vals in rows:
            w.writerow([dataset, cat, *vals])


def test_authors_files_read_and_their_average_is_the_class_mean():
    for ds, n in (("mvtec_ad", 15), ("visa", 12)):
        path = cmp.reference_file("radio", ds)
        res = cmp.read_results(path, ds)
        assert len(res) == n
        with open(path, newline="") as f:
            avg = next(r for r in csv.DictReader(f) if r["Category"] == "Average")
        mean = cmp.with_mean(res)["mean"]
        for m in cmp.METRICS:
            assert mean[m] == pytest.approx(float(avg[m]), abs=1e-12)  # their Average = plain class mean


def test_compare_exact_toy_numbers(tmp_path):
    write(tmp_path / "ours.csv", [("a", [0.9] * 7), ("b", [0.5] * 7)])
    write(tmp_path / "ref.csv", [("a", [0.8] * 7), ("b", [0.5] * 7), ("Average", [0.65] * 7)])
    rows = cmp.compare(cmp.read_results(tmp_path / "ours.csv", "mvtec_ad"),
                       cmp.read_results(tmp_path / "ref.csv", "mvtec_ad"))
    by = {(r["category"], r["metric"]): r for r in rows}
    assert len(rows) == 3 * 7
    assert by[("a", "AUROC-IMG")]["delta"] == pytest.approx(0.1)
    assert by[("mean", "AUROC-IMG")]["value"] == pytest.approx(0.7)
    assert by[("mean", "AUROC-IMG")]["reference_value"] == pytest.approx(0.65)
    led = cmp.ledger_rows("r1", "ckpt", "radio", "mvtec_ad", rows, "results/x.csv")
    assert len(led) == 21 and len(led[0]) == len(cmp.LEDGER_HEADER)


def test_mismatched_classes_and_duplicates_are_errors(tmp_path):
    write(tmp_path / "ours.csv", [("a", [0.9] * 7)])
    write(tmp_path / "ref.csv", [("a", [0.8] * 7), ("b", [0.5] * 7)])
    with pytest.raises(ValueError, match="only theirs"):
        cmp.compare(cmp.read_results(tmp_path / "ours.csv", "mvtec_ad"),
                    cmp.read_results(tmp_path / "ref.csv", "mvtec_ad"))
    write(tmp_path / "dup.csv", [("a", [0.9] * 7), ("a", [0.9] * 7)])
    with pytest.raises(ValueError, match="appears twice"):
        cmp.read_results(tmp_path / "dup.csv", "mvtec_ad")
    with pytest.raises(ValueError, match="no rows"):
        cmp.read_results(tmp_path / "ours.csv", "visa")


def test_ledger_header_matches_the_file():
    from anomalyvfm_repro.upstream import REPO_ROOT

    assert (REPO_ROOT / "ledgers" / "RESULTS.csv").read_text().splitlines()[0] == ",".join(cmp.LEDGER_HEADER)


def test_verdict_rule_on_exact_toy_numbers(tmp_path):
    write(tmp_path / "ours.csv", [("a", [0.901] * 7), ("b", [0.5] * 7)])
    write(tmp_path / "ref.csv", [("a", [0.9] * 7), ("b", [0.5] * 7)])
    rows = cmp.compare(cmp.read_results(tmp_path / "ours.csv", "mvtec_ad"), cmp.read_results(tmp_path / "ref.csv", "mvtec_ad"))
    v = cmp.verdict(rows)
    assert v["verdict"] == "matches" and v["mean_delta_pp"]["AUROC-IMG"] == pytest.approx(0.05)
    assert v["largest_class_gap"]["category"] == "a" and v["largest_class_gap"]["delta_pp"] == pytest.approx(0.1)
    write(tmp_path / "ours2.csv", [("a", [0.91] * 7), ("b", [0.5] * 7)])  # mean +0.5 pp > 0.2
    rows = cmp.compare(cmp.read_results(tmp_path / "ours2.csv", "mvtec_ad"), cmp.read_results(tmp_path / "ref.csv", "mvtec_ad"))
    assert cmp.verdict(rows)["verdict"] == "differs"


# --- B3 additions: the paper's Table 2, any results CSV as the reference, the orientation band -------------------


def test_paper_table2_means_for_anomalyvfm_are_the_k13_targets():
    # K§1.3, reported by the paper: Table 2, AnomalyVFM (RADIO), zero-shot
    assert cmp.paper_means("mvtec_ad") == pytest.approx(
        {"AUROC-IMG": 0.949, "F1-IMG": 0.941, "AUROC-PIXEL": 0.927, "F1-PIXEL": 0.452}, abs=1e-12)
    assert cmp.paper_means("visa") == pytest.approx(
        {"AUROC-IMG": 0.936, "F1-IMG": 0.901, "AUROC-PIXEL": 0.962, "F1-PIXEL": 0.312}, abs=1e-12)


def write_paper(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["table", "dataset", "category", "method", "setting", "metric", "value", "notes"])
        w.writerows(rows)


def test_paper_means_refuses_duplicates_gaps_and_unknown_datasets(tmp_path):
    full = [["T2", "MVTec AD", "mean", "AnomalyVFM", "Z-S", m, "90.0", "R"]
            for m in ("I-AUROC", "I-F1-max", "P-AUROC", "P-F1-max")]
    write_paper(tmp_path / "dup.csv", [*full, full[0]])
    with pytest.raises(ValueError, match="twice"):
        cmp.paper_means("mvtec_ad", path=tmp_path / "dup.csv")
    write_paper(tmp_path / "gap.csv", full[:3])
    with pytest.raises(ValueError, match="F1-PIXEL"):
        cmp.paper_means("mvtec_ad", path=tmp_path / "gap.csv")
    with pytest.raises(ValueError, match="no paper name"):
        cmp.paper_means("goods_ad", path=tmp_path / "gap.csv")  # in the repo's results, not in the paper
    other = [["T2", "MVTec AD", "mean", "AnomalyVFM", "Z-X", m, "1.0", "R"] for m in ("I-AUROC",)]  # other setting
    write_paper(tmp_path / "other.csv", [*full, *other])
    assert cmp.paper_means("mvtec_ad", path=tmp_path / "other.csv") == pytest.approx(
        dict.fromkeys(["AUROC-IMG", "F1-IMG", "AUROC-PIXEL", "F1-PIXEL"], 0.9))


def test_compare_to_paper_uses_the_class_mean_and_only_the_printed_metrics(tmp_path):
    write(tmp_path / "ours.csv", [("a", [0.95] * 7), ("b", [0.93] * 7)])
    rows = cmp.compare_to_paper(cmp.read_results(tmp_path / "ours.csv", "mvtec_ad"), "mvtec_ad")
    assert [r["metric"] for r in rows] == ["AUROC-IMG", "F1-IMG", "AUROC-PIXEL", "F1-PIXEL"]
    assert {r["category"] for r in rows} == {"mean"}
    first = rows[0]
    assert first["value"] == pytest.approx(0.94) and first["reference_value"] == pytest.approx(0.949)
    assert first["delta"] == pytest.approx(-0.009)


def test_summary_shows_the_band_without_a_verdict(tmp_path):
    write(tmp_path / "ref.csv", [("a", [0.9] * 7), ("b", [0.5] * 7)])
    ref = cmp.read_results(tmp_path / "ref.csv", "mvtec_ad")
    write(tmp_path / "near.csv", [("a", [0.91] * 7), ("b", [0.5] * 7)])  # class a +1.0, mean +0.5 pp
    s = cmp.summary(cmp.compare(cmp.read_results(tmp_path / "near.csv", "mvtec_ad"), ref))
    assert "verdict" not in s and s["band_pp"] == 1.0
    assert s["mean_delta_pp"]["AUROC-IMG"] == pytest.approx(0.5) and s["within_band"]["AUROC-IMG"] is True
    assert s["largest_class_gap"]["category"] == "a" and s["largest_class_gap"]["delta_pp"] == pytest.approx(1.0)
    write(tmp_path / "far.csv", [("a", [0.93] * 7), ("b", [0.5] * 7)])  # mean +1.5 pp
    s = cmp.summary(cmp.compare(cmp.read_results(tmp_path / "far.csv", "mvtec_ad"), ref))
    assert s["within_band"] == dict.fromkeys(cmp.METRICS, False)
    paper = cmp.summary(cmp.compare_to_paper(cmp.read_results(tmp_path / "far.csv", "mvtec_ad"), "mvtec_ad"))
    assert paper["largest_class_gap"] is None and set(paper["mean_delta_pp"]) == set(cmp.PAPER_METRICS.values())


def run_cli(monkeypatch, *argv):
    monkeypatch.setattr("sys.argv", ["compare", *map(str, argv)])
    cmp.main()


def test_cli_writes_ledger_rows_for_each_kind_of_reference(tmp_path, monkeypatch):
    ledger = tmp_path / "RESULTS.csv"
    ledger.write_text(",".join(cmp.LEDGER_HEADER) + "\n")
    write(tmp_path / "ours.csv", [("a", [0.95] * 7), ("b", [0.93] * 7)])
    (tmp_path / "outputs").mkdir()
    write(tmp_path / "outputs" / "ref.csv", [("a", [0.9] * 7), ("b", [0.9] * 7)])
    common = ["--ours", tmp_path / "ours.csv", "--backbone", "radio", "--dataset", "mvtec_ad", "--run-id", "r1",
              "--checkpoint", "ckpt", "--ledger", ledger, "--notes", "n"]
    run_cli(monkeypatch, *common, "--paper")
    monkeypatch.setattr(cmp, "REPO_ROOT", tmp_path)  # a reference inside the repo is recorded relative to it
    run_cli(monkeypatch, *common, "--reference", tmp_path / "outputs" / "ref.csv")
    with open(ledger, newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["reference"] for r in rows] == [cmp.PAPER_REFERENCE] * 4 + ["outputs/ref.csv"] * 21
    assert {r["notes"] for r in rows} == {"n"} and {r["run_id"] for r in rows} == {"r1"}
    assert float(rows[0]["reference_value"]) == pytest.approx(0.949) and rows[0]["category"] == "mean"
    assert float(rows[4]["delta"]) == pytest.approx(0.05)  # class a: 0.95 - 0.9


def test_cli_rejects_two_references(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, "--ours", "x.csv", "--backbone", "radio", "--dataset", "mvtec_ad", "--run-id", "r",
                "--checkpoint", "c", "--paper", "--reference", "y.csv")


def test_paper_table2_means_for_the_four_phase4_datasets():
    """reference/paper_numbers.csv, Table 2 AnomalyVFM Z-S (reported by the paper), percent / 100."""
    want = {"btad": (96.0, 91.0, 92.3, 49.7), "mpdd": (85.5, 87.8, 97.0, 38.1), "ksdd": (92.5, 69.7, 99.0, 10.1),
            "dtd": (99.4, 99.0, 99.4, 66.5)}
    for ds, values in want.items():
        got = cmp.paper_means(ds)
        assert [got[m] for m in ("AUROC-IMG", "F1-IMG", "AUROC-PIXEL", "F1-PIXEL")] == pytest.approx(
            [v / 100 for v in values]), ds


def test_medical_sets_use_their_group_folder_metrics_and_table_3():
    """results/radio/medical_image/headct holds 0.0 for the pixel metrics test.py does not compute; Table 3 prints
    2 metrics per set (reported by the paper)."""
    assert cmp.group_of("headct") == "medical_image" and cmp.group_of("thyro") == "medical_pixel"
    assert cmp.group_of("mvtec_ad") == "industrial" and cmp.metrics_of("isic") == cmp.METRICS[3:]
    assert cmp.reference_file("radio", "endo").parts[-3:] == ("medical_pixel", "endo", "result.csv")
    want = {"headct": {"AUROC-IMG": 94.8, "F1-IMG": 90.5}, "br35h": {"AUROC-IMG": 94.4, "F1-IMG": 90.2},
            "thyro": {"AUROC-PIXEL": 89.0, "F1-PIXEL": 55.6}, "cvc_clinicdb": {"AUROC-PIXEL": 92.0, "F1-PIXEL": 57.6}}
    for ds, values in want.items():
        assert cmp.paper_means(ds) == pytest.approx({m: v / 100 for m, v in values.items()}), ds
    assert cmp.paper_reference("isic") == cmp.PAPER_REFERENCE_T3 and cmp.paper_reference("btad") == cmp.PAPER_REFERENCE


def test_cli_on_a_medical_set_writes_only_its_metrics(tmp_path, monkeypatch):
    ledger = tmp_path / "RESULTS.csv"
    ledger.write_text(",".join(cmp.LEDGER_HEADER) + "\n")
    with open(tmp_path / "ours.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Dataset", "Category", *cmp.METRICS])
        w.writerow(["headct", "head_ct", 0.95, 0.9, 0.93, 0.0, 0.0, 0.0, 0.0])
    common = ["--ours", tmp_path / "ours.csv", "--backbone", "radio", "--dataset", "headct", "--run-id", "r",
              "--checkpoint", "c", "--ledger", ledger]
    run_cli(monkeypatch, *common)  # against the authors' results/radio/medical_image/headct/result.csv
    run_cli(monkeypatch, *common, "--paper")
    with open(ledger, newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["category"], r["metric"]) for r in rows[:6]] == [(c, m) for c in ("head_ct", "mean")
                                                                for m in cmp.METRICS[:3]]
    assert rows[0]["reference"] == "results/radio/medical_image/headct/result.csv"
    assert [(r["metric"], r["reference"]) for r in rows[6:]] == [("AUROC-IMG", cmp.PAPER_REFERENCE_T3),
                                                                ("F1-IMG", cmp.PAPER_REFERENCE_T3)]
    assert float(rows[0]["reference_value"]) == pytest.approx(0.94005)  # the authors' file
