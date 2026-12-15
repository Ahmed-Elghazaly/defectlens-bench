"""Tests of benchmark/import_run.py (row re-checks against the imported files) and benchmark/check_parity.py
(re-run versus recorded numbers), on small made-up runs."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmark"))
import check_parity  # noqa: E402
import import_run  # noqa: E402

from defectlens_bench.eval import compact  # noqa: E402
from defectlens_bench.eval.metrics import IMAGE_METRICS, METRICS  # noqa: E402
from defectlens_bench.eval.score import ids_digest, score_file  # noqa: E402

IDS = ["/bottle/test/good/000.png", "/bottle/test/good/001.png", "/bottle/test/broken_large/000.png",
       "/bottle/test/broken_large/001.png"]
LABELS = [0, 0, 1, 1]
CANON = {("mvtec", "bottle"): {"test/good/000.png": 0, "test/good/001.png": 0, "test/broken_large/000.png": 1,
                               "test/broken_large/001.png": 1}}


def run_with_one_file(tmp_path: Path, *, raw: bool = False) -> tuple[Path, dict]:
    """A run folder with one class file (compact, or an enhancement raw/ file) and the kernel's row for it."""
    run = tmp_path / "kaggle_v1"
    comp = tmp_path / "compact" / "bottle.npz"
    compact.save(comp, IDS, [0.1, 0.2, 0.8, 0.9], LABELS)
    row = score_file(comp, source="m", variant="v", dataset="mvtec", cls="bottle", shots=0, seed="0",
                     testsets=CANON)
    if raw:
        rel = "raw/mvtec_ad__bottle.npz"
        (run / "raw").mkdir(parents=True)
        np.savez(run / rel, ids=np.asarray(IDS), labels=np.asarray(LABELS, dtype=np.uint8),
                 parts=np.zeros((4, 1, 3), np.float32))
    else:
        rel = "maps/v/mvtec/0shot_seed0/bottle.npz"
        (run / rel).parent.mkdir(parents=True)
        (run / rel).write_bytes(comp.read_bytes())
    row["file"] = rel
    return run, {k: (str(v) if not isinstance(v, float) else f"{v:.6f}") for k, v in row.items()}


def test_recheck_accepts_a_matching_file_and_checks_its_bytes(tmp_path):
    run, row = run_with_one_file(tmp_path)
    rep = import_run.recheck([row], run, CANON, None)
    assert (rep["checked"], rep["sha_checked"], rep["file_missing"], rep["testset_changed"]) == (1, 1, 0, [])
    assert row["testset"] == "canonical"


def test_recheck_finds_files_in_the_staging_mirror(tmp_path):
    run, row = run_with_one_file(tmp_path)
    staged = tmp_path / "staged"
    (staged / row["file"]).parent.mkdir(parents=True)
    (run / row["file"]).rename(staged / row["file"])
    assert import_run.recheck([row], run, CANON, staged)["sha_checked"] == 1


def test_recheck_refuses_changed_bytes(tmp_path):
    run, row = run_with_one_file(tmp_path)
    compact.save(run / row["file"], IDS, [0.9, 0.2, 0.8, 0.1], LABELS)  # same ids, other scores
    with pytest.raises(ValueError, match="SHA-256"):
        import_run.recheck([row], run, CANON, None)


def test_recheck_refuses_other_images(tmp_path):
    run, row = run_with_one_file(tmp_path)
    row["ids_sha256"] = ids_digest(IDS[:3] + ["/bottle/test/good/009.png"], LABELS, "mvtec")
    with pytest.raises(ValueError, match="ids / labels"):
        import_run.recheck([row], run, CANON, None)


def test_recheck_refuses_a_wrong_count(tmp_path):
    run, row = run_with_one_file(tmp_path)
    row["n_test"] = "5"
    with pytest.raises(ValueError, match="ids / labels"):
        import_run.recheck([row], run, CANON, None)


def test_raw_enhancement_files_are_checked_by_ids_only(tmp_path):
    run, row = run_with_one_file(tmp_path, raw=True)
    rep = import_run.recheck([row], run, CANON, None)
    assert (rep["checked"], rep["sha_checked"]) == (1, 0)


def test_rows_without_a_file_keep_the_kernels_verdict(tmp_path):
    run, row = run_with_one_file(tmp_path)
    dropped = {**row, "file": "/tmp/compact/R/mvtec/1shot_seed20/bottle.npz", "testset": "kernel verdict"}
    missing = {**row, "file": "maps/v/mvtec/1shot_seed10/bottle.npz", "testset": "kernel verdict"}
    rep = import_run.recheck([dropped, missing], run, CANON, None)
    assert (rep["checked"], rep["file_missing"]) == (0, 2)
    assert dropped["testset"] == missing["testset"] == "kernel verdict"


def test_testset_verdict_is_recomputed_with_the_current_lists(tmp_path):
    run, row = run_with_one_file(tmp_path)
    other = {("mvtec", "bottle"): {**CANON[("mvtec", "bottle")], "test/good/002.png": 0}}
    rep = import_run.recheck([row], run, other, None)
    assert row["testset"].startswith("different: 4 of 5")
    assert rep["testset_changed"] == [("v", "mvtec", "bottle", "canonical", row["testset"][:60])]


def test_locate_ignores_runner_local_paths(tmp_path):
    assert import_run.locate(tmp_path, "/tmp/compact/x.npz", tmp_path) is None
    assert import_run.locate(tmp_path, "", None) is None


def test_staged_dir_mirrors_the_repo_path():
    run = ROOT / "benchmark/results/mrad/kaggle_v1"
    assert import_run.staged_dir(run, Path("/s")) == Path("/s/benchmark/results/mrad/kaggle_v1")
    assert import_run.staged_dir(Path("/elsewhere/kaggle_v1")) is None


# ---------------------------------------------------------------- parity
def row(variant, cls, auroc, ids="a", source="mrad", dataset="mvtec", **extra):
    r = {"source": source, "variant": variant, "dataset": dataset, "class": cls, "shots": "0", "seed": "0",
         "ids_sha256": ids, **{m: "" for m in METRICS}}
    r.update({m: str(auroc) for m in IMAGE_METRICS})
    r.update(extra)
    return r


def test_rerun_is_matched_to_the_recorded_variant_per_class():
    rows = [row("stage1-models-tf-rerun", "bottle", 90.0), row("stage1-models-tf-rerun", "cable", 80.5),
            row("stage1-models-tf-rerun", "grid", 70.0),  # only re-run
            row("stage1-models-tf", "bottle", 90.0), row("stage1-models-tf", "cable", 80.0, ids="b"),
            row("stage1-models-tf", "screw", 60.0),  # only recorded
            row("stage1-models-ft", "bottle", 10.0)]  # another variant: never a reference of tf
    (rep,) = check_parity.rerun_vs_recorded(rows)
    assert (rep["classes_compared"], rep["same_test_images"], rep["rerun_only"], rep["reference_only"]) == (2, 1, 1, 1)
    assert rep["mean_diff_I-AUROC"] == pytest.approx(0.25)
    assert rep["max_abs_diff_I-AUROC"] == rep["max_abs_diff_image"] == pytest.approx(0.5)


def test_parity_skips_metrics_undefined_on_both_sides_but_flags_one_sided_gaps():
    a, b = row("x-rerun", "bottle", 90.0), row("x", "bottle", 90.0)
    a["I-TPR@1%FPR"] = b["I-TPR@1%FPR"] = ""
    (rep,) = check_parity.rerun_vs_recorded([a, b])
    assert rep["max_abs_diff_image"] == 0.0
    a["I-AP"] = ""
    (rep,) = check_parity.rerun_vs_recorded([a, b])
    assert math.isnan(rep["max_abs_diff_image"])  # a value against nothing is never reported as agreement


def test_enhancement_parity_against_the_registered_experiments(tmp_path):
    v1d = tmp_path / "metrics_image.csv"
    with open(v1d, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "class", "k", "seed", "I-AUROC", "I-AP", "I-F1max"])
        w.writerow(["mvtec_ad", "bottle", "0", "", "99.0", "98.0", "97.0"])
        w.writerow(["mvtec_ad", "bottle", "1", "42", "50.0", "50.0", "50.0"])  # k = 1: not a reference
        w.writerow(["mvtec_ad", "metal nut", "0", "", "90.0", "90.0", "90.0"])
    v1j = tmp_path / "decision.json"
    v1j.write_text(json.dumps({"primary": "b12_top1", "v1_zt": {"datasets": {"mvtec_ad": {"8": 95.0}}},
                               "signals": {"b12_top1": {"datasets": {"mvtec_ad": {"8": 96.0}}}}}))
    rows = [row("V1-k0", "bottle", 99.0, source="enhancements", **{"I-AP": "98.5", "I-F1max": "97.0"}),
            row("V1-k0", "metal_nut", 90.0, source="enhancements"),
            row("V1-k0", "bottle", 80.0, source="enhancements", dataset="ksdd2"),  # no reference
            row("V1-transductive-k8", "bottle", 94.0, source="enhancements"),
            row("V1-transductive-k8", "cable", 97.0, source="enhancements"),
            row("V1+addon-transductive-k8", "bottle", 96.5, source="enhancements")]
    out = check_parity.enhancement_parity(rows, v1d, v1j)
    assert all(set(r) == set(check_parity.FIELDS) for r in out)  # every row has every column of PARITY.csv
    rep = {(r["rerun_variant"], r["dataset"]): r for r in out}
    assert set(rep) == {("V1-k0", "mvtec"), ("V1-transductive-k8", "mvtec"), ("V1+addon-transductive-k8", "mvtec")}
    k0 = rep[("V1-k0", "mvtec")]
    assert (k0["classes_compared"], k0["max_abs_diff_I-AUROC"], k0["max_abs_diff_image"]) == (2, 0.0, 0.5)
    assert rep[("V1-transductive-k8", "mvtec")]["mean_diff_I-AUROC"] == pytest.approx(0.5)
    assert rep[("V1+addon-transductive-k8", "mvtec")]["mean_diff_I-AUROC"] == pytest.approx(0.5)


def test_recorded_enhancement_references_exist_and_hold_the_promoted_numbers():
    """The references the parity report reads are the registered files (paths and values pinned)."""
    dec = json.loads(check_parity.V1J.read_text())
    assert dec["primary"] == "b12_top1" and dec["promoted"] is True
    assert dec["k8_vs_reported_best"]["mvtec_ad"]["ours"] == dec["signals"]["b12_top1"]["datasets"]["mvtec_ad"]["8"]
    with open(check_parity.V1_IMAGE, newline="") as fh:
        k0 = [r for r in csv.DictReader(fh) if r["k"] == "0"]
    assert {r["dataset"] for r in k0} == {"visa", "mpdd"} and len(k0) == 18  # V1 run v3 measured these at k = 0


@pytest.mark.parametrize("diffs, expected", [([0.1, -0.3], 0.3), ([math.nan, 0.1], math.nan),
                                             ([0.1, math.nan], math.nan), ([], math.nan)])
def test_worst_never_drops_a_nan(diffs, expected):
    got = check_parity.worst(diffs)
    assert (math.isnan(got) and math.isnan(expected)) or got == pytest.approx(expected)


# ---------------------------------------------------------------- MRAD float64 image scores
S64 = [0.1, 0.3, 0.3 + 1e-9, 0.9]  # images 1 (normal) and 2 (anomalous) tie once rounded to float32


def mrad_run(tmp_path: Path, json_labels=None, json_scores=None) -> tuple[Path, dict]:
    """An MRAD re-run folder: a 1.0.0 class file (float32 scores) and MRAD's own float64 score file."""
    run = tmp_path / "kaggle_v1"
    rel = "maps/stage1-models-tf-rerun/mvtec/0shot_seed0/bottle.npz"
    ids, labels = ["/bottle/test/good/000.png", "/bottle/test/good/001.png", "/bottle/test/broken_large/000.png",
                   "/bottle/test/broken_large/001.png"], [0, 0, 1, 1]
    compact.save(run / rel, ids, np.float32(S64), labels)  # what evaluator 1.0.0 wrote
    r = score_file(run / rel, source="mrad", variant="stage1-models-tf-rerun", dataset="mvtec", cls="bottle",
                   shots=0, seed="0", note="MRAD's own code", testsets=CANON)
    r.update(file=rel, evaluator_version="1.0.0")
    recs = [{"sample_id": i, "cls": "bottle", "label": lab, "score": s}
            for i, lab, s in zip(ids, json_labels or labels, json_scores or S64, strict=True)]
    out = run / "mrad_outputs/stage1/mvtec/scores_mrad_tf.json"
    out.parent.mkdir(parents=True)
    out.write_text(json.dumps(recs[::-1]))  # MRAD's order may differ from the class file's
    return run, {k: (str(v) if not isinstance(v, float) else f"{v:.6f}") for k, v in r.items()}


def test_mrad_rows_get_the_image_metrics_of_mrads_float64_scores(tmp_path):
    run, r = mrad_run(tmp_path)
    assert float(r["I-AUROC"]) == pytest.approx(87.5)  # the float32 tie (3.5 of 4 pairs)
    rep = import_run.mrad_float64_images([r], run, None)
    assert r["I-AUROC"] == pytest.approx(100.0) and r["evaluator_version"] != "1.0.0"
    assert rep["rows_updated"] == 1 and rep["values_changed"] >= 1
    assert rep["max_abs_change"] == pytest.approx(50.0)  # the tie also halves TPR@1%FPR (50 -> 100) on 2 anomalies
    assert "float64 scores (scores_mrad_tf.json" in r["note"] and r["note"].startswith("MRAD's own code; ")


def test_mrad_score_file_with_other_labels_is_refused(tmp_path):
    run, r = mrad_run(tmp_path, json_labels=[0, 1, 0, 1])
    with pytest.raises(ValueError, match="images / labels"):
        import_run.mrad_float64_images([r], run, None)


def test_mrad_scores_that_do_not_round_to_the_class_file_are_refused(tmp_path):
    run, r = mrad_run(tmp_path, json_scores=[0.1, 0.3, 0.31, 0.9])
    with pytest.raises(ValueError, match="round"):
        import_run.mrad_float64_images([r], run, None)


def test_rows_of_other_methods_or_versions_are_left_alone(tmp_path):
    run, r = mrad_run(tmp_path)
    newer, other = {**r, "evaluator_version": "1.1.0"}, {**r, "source": "subspacead"}
    rep = import_run.mrad_float64_images([newer, other], run, None)
    assert rep["rows_updated"] == 0 and newer["I-AUROC"] == other["I-AUROC"] == r["I-AUROC"]


def test_a_missing_mrad_score_file_is_counted_not_guessed(tmp_path):
    run, r = mrad_run(tmp_path)
    (run / "mrad_outputs/stage1/mvtec/scores_mrad_tf.json").unlink()
    rep = import_run.mrad_float64_images([r], run, None)
    assert rep["no_score_file"] == 1 and r["evaluator_version"] == "1.0.0"


@pytest.mark.parametrize("variant, expected", [
    ("stage1-models-tf-rerun", "mrad_outputs/stage1/ksdd/scores_mrad_tf.json"),
    ("stage1-models-clip-rerun", "mrad_outputs/stage1/ksdd/scores_mrad_clip.json"),
    ("stage3-ft-plus-rerun", "mrad_outputs/stage3/ksdd/scores_mrad_ft.json"),
    ("stage3-clip-plus-rerun", "mrad_outputs/stage3/ksdd/scores_mrad_clip.json"),
])
def test_mrad_score_file_names(variant, expected):
    assert import_run.mrad_scores_file(variant, "ksdd") == expected


# ---------------------------------------------------------------- superseded image-only rows
def test_image_only_rows_scored_elsewhere_move_to_superseded(tmp_path):
    import score_image_scores as sis

    for run, seeds in (("image_scores", ("20",)), ("p7_maps", ("10", "20"))):
        (tmp_path / run).mkdir()
        with open(tmp_path / run / "per_class.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=sis.KEY)
            w.writeheader()
            for s in seeds:
                w.writerow({"source": "adaptclip", "variant": "v", "dataset": "visa", "class": "candle", "shots": 1,
                            "seed": s})
    elsewhere = sis.scored_elsewhere(tmp_path, "image_scores")  # its own old file never counts
    assert elsewhere == {("adaptclip", "v", "visa", "candle", "1", s) for s in ("10", "20")}
    mine = [{"source": "adaptclip", "variant": "v", "dataset": "visa", "class": "candle", "shots": 1, "seed": s}
            for s in ("20", "30")]
    keep, gone = sis.split_superseded(mine, elsewhere)
    assert [r["seed"] for r in keep] == ["30"] and [r["seed"] for r in gone] == ["20"]


def test_superseded_rows_are_compared_with_the_rows_that_replaced_them(tmp_path):
    old = [row("retrain", "candle", 90.0, source="adaptclip", dataset="visa", seed="20"),
           row("retrain", "pcb1", 80.0, source="adaptclip", dataset="visa", seed="20")]
    path = tmp_path / "superseded.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(old[0]))
        w.writeheader()
        w.writerows(old)
    new = [{**row("retrain", "candle", 90.2, source="adaptclip", dataset="visa", seed="20"), "_run": "p7_maps"}]
    (rep,) = check_parity.superseded_parity(new, path)
    assert (rep["classes_compared"], rep["reference_only"], rep["same_test_images"]) == (1, 1, 1)
    assert rep["mean_diff_I-AUROC"] == pytest.approx(0.2) and "results/p7_maps" in rep["reference"]
    assert check_parity.superseded_parity(new, tmp_path / "none.csv") == []


def test_recheck_uses_the_labels_the_row_was_scored_with(tmp_path):
    """Evaluator >= 1.2.0 scores with the canonical labels; a file whose own label is wrong still checks out."""
    run = tmp_path / "kaggle_v1"
    rel = "maps/v/mvtec/0shot_seed0/bottle.npz"
    compact.save(run / rel, IDS, [0.1, 0.2, 0.8, 0.9], [0, 0, 1, 0])  # the last defective image labelled normal
    row = score_file(run / rel, source="m", variant="v", dataset="mvtec", cls="bottle", shots=0, seed="0",
                     testsets=CANON)
    assert row["label_source"].startswith("canonical (1 ")
    row = {**{k: str(v) for k, v in row.items()}, "file": rel}
    rep = import_run.recheck([row], run, CANON, None)
    assert (rep["checked"], rep["sha_checked"], row["testset"]) == (1, 1, "canonical")
    with pytest.raises(ValueError, match="ids / labels"):  # an older row (method's own labels) would not match
        import_run.recheck([{**row, "label_source": ""}], run, CANON, None)


def test_recheck_finds_files_named_from_the_working_folder(tmp_path):
    """adaptclip_gap names files from /kaggle/working ("adaptclip_gap/<direction>/maps/..."); the import copies the
    adaptclip_gap folder itself, so that leading folder is dropped."""
    run, row = run_with_one_file(tmp_path)
    row["file"] = "adaptclip_gap/" + row["file"]
    assert import_run.recheck([dict(row)], run, CANON, None)["file_missing"] == 1
    assert import_run.recheck([row], run, CANON, None, prefix="adaptclip_gap/")["sha_checked"] == 1


def test_scores_rerun_parity_counts_identical_files_and_compares_every_metric(tmp_path):
    from defectlens_bench.eval.metrics import IMAGE_METRICS, PIXEL_METRICS

    def r(seed, sha, auroc, pauroc):
        return {"source": "subspacead", "variant": "R-standard-draws", "dataset": "btad", "class": "01",
                "shots": "1", "seed": seed, "ids_sha256": "i", "file_sha256": sha,
                **{m: "90.0" for m in (*IMAGE_METRICS, *PIXEL_METRICS)}, "I-AUROC": auroc, "P-AUROC": pauroc}

    bench = [r("10", "aa", "91.0", "97.0"), r("20", "bb", "92.0", "97.5")]
    run = tmp_path / "subspacead_scores" / "kaggle_v1"
    run.mkdir(parents=True)
    (run / "INDEX.csv").write_text("source,input_path,sha256,n,scores_file\n")
    rerun = [r("10", "aa", "91.0", "97.0"), r("20", "cc", "92.0", "97.6")]  # seed 20: other bytes, pixel off by 0.1
    with open(run / "per_class.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rerun[0]))
        w.writeheader()
        w.writerows(rerun)
    (tmp_path / "scores_extract" / "kaggle_v1").mkdir(parents=True)  # an INDEX without rows: not compared
    (tmp_path / "scores_extract" / "kaggle_v1" / "INDEX.csv").write_text("source,input_path,sha256,n,scores_file\n")
    out = check_parity.scores_rerun_parity(bench, tmp_path)
    assert len(out) == 1
    row = out[0]
    assert row["classes_compared"] == 2 and "1 of 2 class files byte-identical" in row["reference"]
    assert row["max_abs_diff_I-AUROC"] == 0.0
    assert abs(row["max_abs_diff_pixel"] - 0.1) < 1e-9


def test_recorded_metrics_parity_reads_each_methods_own_files(tmp_path):
    from defectlens_bench.eval.metrics import METRICS

    def row(src, variant, ds, cls, shots, seed, **vals):
        return {"source": src, "variant": variant, "dataset": ds, "class": cls, "shots": shots, "seed": seed,
                **{m: "" for m in METRICS}, **{k: str(v) for k, v in vals.items()}}

    avfm = tmp_path / "avfm"
    (avfm / "released").mkdir(parents=True)
    (avfm / "released" / "results.csv").write_text(
        "Dataset,Category,AUROC-IMG,F1-IMG,AP-IMG,AUROC-PIXEL,F1-PIXEL,AP-PIXEL,AUPRO-0.3\n"
        "mvtec_ad,bottle,0.9,0.8,0.95,0.97,0.5,0.6,0.88\nmvtec_ad,Average,0.9,0.8,0.95,0.97,0.5,0.6,0.88\n")
    ac = tmp_path / "ac"
    run = ac / "mvtec2btad" / "1shot_seed20"
    run.mkdir(parents=True)
    (run / "btad_20seed_1shot_test_metrics_full.csv").write_text(
        "Name,I-AUROC,I-AP,I-F1max,P-AUROC,P-AP,P-F1max\n01,91.0,50.0,80.0,96.0,40.0,45.0\nAvg,91,50,80,96,40,45\n")
    rows = [row("anomalyvfm", "released-radio", "mvtec", "bottle", "0", "0", **{"I-AUROC": 90.0, "I-AP": 95.0,
                "I-F1max": 80.0, "P-AUROC": 96.0}),
            row("adaptclip", "retrain-b2-seed10-aux-mvtec", "btad", "01", "1", "20", **{"I-AUROC": 91.0,
                "I-AP": 53.5, "I-F1max": 80.0, "P-AUROC": 96.2})]
    out = {r["source"]: r for r in check_parity.recorded_metrics_parity(rows, avfm, ac)}
    assert out["anomalyvfm"]["classes_compared"] == 1 and out["anomalyvfm"]["max_abs_diff_image"] < 1e-9
    assert abs(out["anomalyvfm"]["mean_diff_P-AUROC"] - (-1.0)) < 1e-9  # pixel: reported as a mean shift
    # AdaptCLIP's own "I-AP" is a trapezoid AUPR, another quantity: not compared, so it does not show as a difference
    assert out["adaptclip"]["max_abs_diff_image"] < 1e-9 and "I-AP" not in out["adaptclip"]["metrics_compared"]
