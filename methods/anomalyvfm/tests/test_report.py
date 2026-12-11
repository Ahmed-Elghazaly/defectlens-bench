"""Report generator (B3): docs/REPORT.md's tables come only from ledger rows, and the committed file is current."""

import csv

import pytest

from anomalyvfm_repro import compare as cmp
from anomalyvfm_repro import report


def toy(values: dict) -> dict:
    """category -> the same value for all 7 metrics."""
    return {c: dict.fromkeys(cmp.METRICS, v) for c, v in values.items()}


def write_ledger(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cmp.LEDGER_HEADER)
        w.writerows(rows)


def vs(run, ds, ours, theirs, ref, bb="radio"):
    return cmp.ledger_rows(run, f"ckpt of {run}", bb, ds, cmp.compare(toy(ours), toy(theirs)), ref)


def vs_paper(run, ds, ours):
    return cmp.ledger_rows(run, f"ckpt of {run}", "radio", ds, cmp.compare_to_paper(toy(ours), ds),
                           cmp.PAPER_REFERENCE)


AUTH = "results/radio/industrial/{}/result.csv"


def test_step_a_table_and_rule_come_from_the_rows(tmp_path):
    rows = vs("A1-gpu1-v2-radio", "mvtec_ad", {"a": 0.91, "b": 0.8}, {"a": 0.90, "b": 0.8}, AUTH.format("mvtec_ad"))
    rows += vs("A1-gpu1-v2-radio", "visa", {"a": 0.5, "b": 0.5}, {"a": 0.5, "b": 0.5}, AUTH.format("visa"))
    write_ledger(tmp_path / "R.csv", rows)
    text = report.build(tmp_path / "R.csv")
    a = text.split("\n## A. ")[1].split("\n## B. ")[0]
    assert "| RADIO | MVTec AD | 85.50 (+0.50) |" in a  # class mean of 0.91 and 0.8; Δ vs 0.85
    assert "| a I-AUROC +1.00 | differs | A1-gpu1-v2-radio |" in a  # +0.5 pp > the 0.2-point rule
    assert "| RADIO | VisA | 50.00 (+0.00) |" in a and "| matches |" in a
    assert "| DINOv2 | MVTec AD | not measured |" in a
    b = text.split("\n## B. ")[1]
    assert b.count("Not measured yet.") == len(report.STEP_B)


def test_step_b_means_against_every_reference_and_per_class(tmp_path):
    run = report.STEP_B[0][1][0]
    ours = {"a": 0.95, "b": 0.93}
    rows = vs(run, "mvtec_ad", ours, {"a": 0.90, "b": 0.92}, AUTH.format("mvtec_ad"))
    rows += vs(run, "mvtec_ad", ours, {"a": 0.94, "b": 0.93}, report.A1_RADIO)
    rows += vs_paper(run, "mvtec_ad", ours)
    write_ledger(tmp_path / "R.csv", rows)
    b = report.build(tmp_path / "R.csv").split("\n## B. ")[1].split("\n## C. ")[0]
    assert f"Run `{run}` (MVTec AD); model `ckpt of {run}`." in b
    assert "| ours (measured) | 94.00 | 94.00 |" in b
    assert "| paper, Table 2 (reported) | 94.9 (-0.90) | 94.1 (-0.10) | – | 92.7 (+1.30)* |" in b
    assert "| authors' results files (reported) | 91.00 (+3.00)* |" in b
    assert "| released checkpoint, our run A1-gpu1-v2-radio (measured) | 93.50 (+0.50) |" in b
    assert "| a | 95.0 / 90.0 (+5.0)* | 95.0 / 90.0 (+5.0)* | 95.0 / 90.0 (+5.0)* | 95.0 / 90.0 (+5.0)* |" in b
    assert "VisA" in b and "Not measured yet." in b  # VisA rows absent; the paper config absent
    assert "BTAD" not in b  # Phase 4 datasets appear only once measured


def test_inconsistent_or_duplicate_rows_are_errors(tmp_path):
    run = report.STEP_B[0][1][0]
    rows = vs(run, "mvtec_ad", {"a": 0.95}, {"a": 0.9}, AUTH.format("mvtec_ad"))
    rows += vs(run, "mvtec_ad", {"a": 0.96}, {"a": 0.9}, report.A1_RADIO)  # "ours" differs between references
    write_ledger(tmp_path / "R.csv", rows)
    with pytest.raises(ValueError, match="ours differs"):
        report.build(tmp_path / "R.csv")
    write_ledger(tmp_path / "D.csv", rows[:1] * 2)
    with pytest.raises(ValueError, match="twice"):
        report.build(tmp_path / "D.csv")


def test_hand_written_section_is_kept(tmp_path):
    write_ledger(tmp_path / "R.csv", [])
    fresh = report.build(tmp_path / "R.csv")
    assert report.MARK in fresh and "## C." in fresh.split(report.MARK)[1]
    kept = report.build(tmp_path / "R.csv", existing=f"old tables\n{report.MARK}\n## C. mine\n\nmy notes\n")
    assert kept.split(report.MARK)[1] == "\n## C. mine\n\nmy notes\n" and "old tables" not in kept


def test_signed_never_prints_minus_zero():
    assert report.signed(-0.001) == "+0.00" and report.signed(-0.006) == "-0.01" and report.signed(0.04, 1) == "+0.0"


def test_real_ledger_and_the_committed_report_is_current():
    text = report.build(report.LEDGER, report.REPORT.read_text())
    assert "| RADIO | MVTec AD | 96.45 (" in text  # K§1.3 Step A mean, measured A1-gpu1-v2-radio
    assert report.REPORT.read_text() == text, "docs/REPORT.md is stale: run python -m anomalyvfm_repro.report"


def test_phase4_runs_join_their_model_in_sections_a_and_b(tmp_path):
    rows = vs("A1-gpu1-v2-radio", "mvtec_ad", {"a": 0.9}, {"a": 0.9}, AUTH.format("mvtec_ad"))
    rows += vs("P4-gpu4-v1-released", "btad", {"01": 0.80}, {"01": 0.81}, AUTH.format("btad"))
    code_a, code_p4 = report.STEP_B[0][1][:2]
    rows += vs(code_a, "mvtec_ad", {"a": 0.95}, {"a": 0.9}, AUTH.format("mvtec_ad"))
    rows += vs(code_p4, "btad", {"01": 0.79}, {"01": 0.80}, report.P4_RELEASED)
    write_ledger(tmp_path / "R.csv", rows)
    text = report.build(tmp_path / "R.csv")
    a = text.split("\n## A. ")[1].split("\n## B. ")[0]
    assert "| RADIO | BTAD | 80.00 (-1.00) |" in a and "| differs | P4-gpu4-v1-released |" in a
    assert "| DINOv2 | BTAD |" not in a and "| DINOv2 | VisA | not measured |" in a
    assert "- RADIO, P4-gpu4-v1-released: `ckpt of P4-gpu4-v1-released`" in a
    b1 = text.split("\n### B.1 ")[1].split("\n### B.2 ")[0]
    assert f"Runs `{code_a}` (MVTec AD), `{code_p4}` (BTAD); model `ckpt of {code_a}`; `ckpt of {code_p4}`." in b1
    assert "| released checkpoint, our run P4-gpu4-v1-released (measured) | 80.00 (-1.00) |" in b1
    assert "Dataset means, BTAD" in b1 and "VisA: not measured yet." in b1


def test_two_runs_of_one_model_on_one_dataset_are_an_error(tmp_path):
    code_a, code_p4 = report.STEP_B[0][1][:2]
    rows = vs(code_a, "btad", {"01": 0.9}, {"01": 0.9}, AUTH.format("btad"))
    rows += vs(code_p4, "btad", {"01": 0.9}, {"01": 0.9}, AUTH.format("btad"))
    write_ledger(tmp_path / "R.csv", rows)
    with pytest.raises(ValueError, match="more than one run"):
        report.build(tmp_path / "R.csv")


def test_medical_sets_show_only_their_metric_group_and_table_3(tmp_path):
    def med(run, ds, cls, ours, theirs, ref, paper=False):
        o = {cls: dict.fromkeys(cmp.METRICS, ours)}
        if paper:
            return cmp.ledger_rows(run, f"ckpt of {run}", "radio", ds, cmp.compare_to_paper(o, ds),
                                   cmp.paper_reference(ds))
        t = {cls: dict.fromkeys(cmp.METRICS, theirs)}
        return cmp.ledger_rows(run, f"ckpt of {run}", "radio", ds, cmp.compare(o, t, cmp.metrics_of(ds)), ref)

    rows = med("M-gpu5-v1-released", "headct", "head_ct", 0.94, 0.94, "results/radio/medical_image/headct/result.csv")
    rows += med("M-gpu5-v1-released", "isic", "skin", 0.90, 0.91, "results/radio/medical_pixel/isic/result.csv")
    rows += med("M-gpu5-v1-paper", "isic", "skin", 0.80, None, None, paper=True)
    write_ledger(tmp_path / "R.csv", rows)
    text = report.build(tmp_path / "R.csv")
    a = text.split("\n## A. ")[1].split("\n## B. ")[0]
    assert "| RADIO | HeadCT | 94.00 (+0.00) | 94.00 (+0.00) | 94.00 (+0.00) | – | – | – | – |" in a
    assert "| RADIO | ISIC | – | – | – | 90.00 (-1.00) | 90.00 (-1.00) | 90.00 (-1.00) | 90.00 (-1.00) |" in a
    b2 = text.split("\n### B.2 ")[1].split("\n## C. ")[0]
    assert "| paper, Table 3 (reported) | – | – | – | 90.8 (-10.80)* | 74.4 (+5.60)* | – | – |" in b2
    assert "Per class, ISIC" not in b2  # one class: the means table already holds it


def test_session_6_replaces_session_5_on_clinicdb_and_kvasir_only_once_it_has_rows(tmp_path):
    def med(run, ds, ours, theirs):
        o, t = {"polyp": dict.fromkeys(cmp.METRICS, ours)}, {"polyp": dict.fromkeys(cmp.METRICS, theirs)}
        ref = f"results/radio/medical_pixel/{ds}/result.csv"
        return cmp.ledger_rows(run, f"ckpt of {run}", "radio", ds, cmp.compare(o, t, cmp.metrics_of(ds)), ref)

    rows = med("M-gpu5-v1-released", "cvc_clinicdb", 0.53, 0.59) + med("M-gpu5-v1-released", "cvc_colondb", 0.46, 0.46)
    rows += med("M-gpu5-v1-code", "cvc_clinicdb", 0.54, 0.59)
    write_ledger(tmp_path / "R.csv", rows)
    text = report.build(tmp_path / "R.csv")  # session 6 not measured: session 5's subset rows are shown
    assert "| RADIO | ClinicDB | – | – | – | 53.00 (-6.00) |" in text and "Replaced rows:" not in text
    rows += med("M-gpu6-v1-released", "cvc_clinicdb", 0.59, 0.59) + med("M-gpu6-v1-code", "cvc_clinicdb", 0.60, 0.59)
    write_ledger(tmp_path / "R.csv", rows)
    text = report.build(tmp_path / "R.csv")
    a = text.split("\n## A. ")[1].split("\n## B. ")[0]
    assert "| RADIO | ClinicDB | – | – | – | 59.00 (+0.00) |" in a and "| matches | M-gpu6-v1-released |" in a
    assert "| RADIO | ColonDB | – | – | – | 46.00 (+0.00) |" in a  # not replaced: session 5 keeps it
    assert "53.00" not in a and "- ClinicDB: run `M-gpu5-v1-released` is replaced by `M-gpu6-v1-released`" in a
    b1 = text.split("\n### B.1 ")[1].split("\n### B.2 ")[0]
    assert "Run `M-gpu6-v1-code` (ClinicDB); model `ckpt of M-gpu6-v1-code`." in b1  # session 5's run: nothing left
    assert "| ours (measured) | – | – | – | 60.00 |" in b1
    assert "- ClinicDB: run `M-gpu5-v1-code` is replaced by `M-gpu6-v1-code`" in b1


def test_only_the_registered_pairs_are_replaced():
    assert set(report.SUPERSEDED) == {(f"M-gpu5-v1-{m}", ds) for m in ("released", "code", "paper")
                                      for ds in ("cvc_clinicdb", "kvasir")}
    assert all(new.replace("gpu6", "gpu5") == old for (old, _), new in report.SUPERSEDED.items())


def test_phase7_shared_metric_rows_are_not_report_rows(tmp_path):
    """Regression (P7 merge): Phase 7 rows (run ids P7-..., p7ledger) have no reference value where nothing was
    compared; they belong to AdaptCLIP-Repro's combined table, so the report leaves them out instead of failing."""
    path = tmp_path / "RESULTS.csv"
    with open(report.LEDGER, newline="") as f:
        header = next(csv.reader(f))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, header)
        w.writeheader()
        w.writerow(dict.fromkeys(header, "") | {"run_id": "P7-gpu8-v1-released", "dataset": "dagm",
                                                 "category": "mean", "metric": "I-AUROC", "value": "0.99"})
    assert report.load(path) == ({}, {})
