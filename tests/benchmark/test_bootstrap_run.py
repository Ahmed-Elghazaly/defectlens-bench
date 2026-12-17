"""Tests of benchmark/bootstrap_run.py: where a row's per-image scores come from, the labels they are scored with, the
proof that they are the scored file (the row's I-AUROC must come back), and the RESULTS.md cell each column pairs."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmark")]
import bootstrap  # noqa: E402
import bootstrap_run as br  # noqa: E402

from defectlens_bench.eval import compact  # noqa: E402
from defectlens_bench.eval.score import load_testsets  # noqa: E402

CANON = load_testsets(ROOT / "benchmark" / "testsets")[("btad", "01")]  # 70 images, 49 defective


def btad01(rng, flip: int = 0):
    """ids, scores, own labels of BTAD class 01 (canonical ids); `flip` own labels differ from the canonical ones."""
    ids = sorted(CANON)
    canon = np.array([bool(CANON[i]) for i in ids])
    own = canon.copy()
    own[:flip] = ~own[:flip]
    return np.array(ids), rng.normal(size=len(ids)) + canon, own, canon


def row(path: Path, scores, labels, **kw) -> dict:
    r = {"source": "m", "variant": "v", "dataset": "btad", "class": "01", "shots": "0", "seed": "0",
         "testset": "canonical", "label_source": "method's own", "_run": "run", "file": path.name,
         "file_sha256": compact.sha256_of(path), "I-AUROC": f"{bootstrap.auroc(scores, labels):.6f}"}
    r.update(kw)
    return r


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(br, "RESULTS", tmp_path)
    (tmp_path / "run" / "kaggle_v1").mkdir(parents=True)
    return tmp_path


def test_scores_from_the_runs_own_file(results):
    ids, s, own, _ = btad01(np.random.default_rng(0))
    f = results / "run" / "kaggle_v1" / "c.npz"
    compact.save(f, ids, s, own)
    r = row(f, s, own)
    got = br.Scores([r]).get(("m", "v", "btad", "01", "0", "0"))
    assert got is not None and np.array_equal(got[1], s) and np.array_equal(got[2], own)


def test_file_named_with_the_output_folder_in_front(results):
    ids, s, own, _ = btad01(np.random.default_rng(6))
    f = results / "run" / "kaggle_v1" / "sub" / "c.npz"
    compact.save(f, ids, s, own)
    r = row(f, s, own, file="outfolder/sub/c.npz")  # the run's folder name, dropped by the import
    got = br.Scores([r]).get(("m", "v", "btad", "01", "0", "0"))
    assert got is not None and np.array_equal(got[1], s)


def test_file_with_other_sha_is_not_used(results):
    ids, s, own, _ = btad01(np.random.default_rng(1))
    f = results / "run" / "kaggle_v1" / "c.npz"
    compact.save(f, ids, s, own)
    r = row(f, s, own, file_sha256="0" * 64)
    assert br.Scores([r]).get(("m", "v", "btad", "01", "0", "0")) is None


def test_scores_from_the_extraction_by_sha(results):
    ids, s, own, _ = btad01(np.random.default_rng(2))
    original = results / "elsewhere.npz"
    compact.save(original, ids, s, own)
    ex = results / "scores_extract" / "kaggle_v1"
    (ex / "scores").mkdir(parents=True)
    np.savez(ex / "scores" / "c.npz", ids=ids, scores=s, labels=own.astype(np.uint8))
    with open(ex / "INDEX.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["source", "input_path", "sha256", "n", "scores_file"])
        w.writeheader()
        w.writerow({"source": "x", "input_path": "/kaggle/input/c.npz", "sha256": compact.sha256_of(original),
                    "n": len(ids), "scores_file": "scores/c.npz"})
    r = row(original, s, own, file="")  # Kaggle-only rows name no file
    got = br.Scores([r]).get(("m", "v", "btad", "01", "0", "0"))
    assert got is not None and np.array_equal(got[1], s)


def test_other_kind_of_index_is_skipped(results):
    """Regression (2026-12-17): the pixel-bootstrap draws' INDEX.csv (no sha256 / scores_file columns) sits next to
    the score indexes; it must be ignored, not stop the run with a KeyError, and the score index must still work."""
    ids, s, own, _ = btad01(np.random.default_rng(9))
    original = results / "elsewhere.npz"
    compact.save(original, ids, s, own)
    px = results / "pixel_draws_kaggle" / "kaggle_v1"
    px.mkdir(parents=True)
    with open(px / "INDEX.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "dataset", "class", "n_images", "n_bins", "point_binned", "status"])
        w.writeheader()
        w.writerow({"key": "k", "dataset": "btad", "class": "01", "n_images": 70, "n_bins": 4096,
                    "point_binned": 90.0, "status": "ok"})
    ex = results / "scores_extract" / "kaggle_v1"
    (ex / "scores").mkdir(parents=True)
    np.savez(ex / "scores" / "c.npz", ids=ids, scores=s, labels=own.astype(np.uint8))
    with open(ex / "INDEX.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["source", "input_path", "sha256", "n", "scores_file"])
        w.writeheader()
        w.writerow({"source": "x", "input_path": "/kaggle/input/c.npz", "sha256": compact.sha256_of(original),
                    "n": len(ids), "scores_file": "scores/c.npz"})
    got = br.Scores([row(original, s, own, file="")]).get(("m", "v", "btad", "01", "0", "0"))
    assert got is not None and np.array_equal(got[1], s)


def write_index(folder: Path, entries: list[dict]) -> None:
    fields = ["source", "input_path", "sha256", "n", "scores_file", "variant", "dataset", "class", "shots", "seed"]
    with open(folder / "INDEX.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(entries)


def test_rerun_index_matched_by_setting_when_not_byte_identical(results):
    ids, s, own, _ = btad01(np.random.default_rng(7))
    original = results / "deleted.npz"  # the scored file, gone; its row keeps the SHA-256
    compact.save(original, ids, s, own)
    rerun = results / "rerun" / "kaggle_v1"
    (rerun / "scores").mkdir(parents=True)
    np.savez(rerun / "scores" / "c.npz", ids=ids, scores=s + 1e-12, labels=own.astype(np.uint8))  # same ranks
    write_index(rerun, [{"source": "m", "input_path": "/tmp/c.npz", "sha256": "f" * 64, "n": len(ids),
                         "scores_file": "scores/c.npz", "variant": "v", "dataset": "btad", "class": "01",
                         "shots": "1", "seed": "20"}])
    r = row(original, s, own, file="/tmp/c.npz", shots="1", seed="20")
    got = br.Scores([r]).get(("m", "v", "btad", "01", "1", "20"))
    assert got is not None and np.allclose(got[1], s)
    other = row(original, s, own, file="/tmp/c.npz", shots="1", seed="30")  # no entry for seed 30
    assert br.Scores([other]).get(("m", "v", "btad", "01", "1", "30")) is None


def test_rerun_index_with_other_scores_fails_the_i_auroc_check(results):
    ids, s, own, _ = btad01(np.random.default_rng(8))
    original = results / "deleted.npz"
    compact.save(original, ids, s, own)
    rerun = results / "rerun" / "kaggle_v1"
    (rerun / "scores").mkdir(parents=True)
    np.savez(rerun / "scores" / "c.npz", ids=ids, scores=-s, labels=own.astype(np.uint8))
    write_index(rerun, [{"source": "m", "input_path": "/tmp/c.npz", "sha256": "f" * 64, "n": len(ids),
                         "scores_file": "scores/c.npz", "variant": "v", "dataset": "btad", "class": "01",
                         "shots": "1", "seed": "20"}])
    r = row(original, s, own, file="/tmp/c.npz", shots="1", seed="20")
    sc = br.Scores([r])
    assert sc.get(("m", "v", "btad", "01", "1", "20")) is None and len(sc.mismatch) == 1


def test_canonical_labels_replace_the_files_own(results):
    ids, s, own, canon = btad01(np.random.default_rng(3), flip=2)
    f = results / "run" / "kaggle_v1" / "c.npz"
    compact.save(f, ids, s, own)
    r = row(f, s, canon, label_source="canonical (2 of the method's own labels differ)")
    got = br.Scores([r]).get(("m", "v", "btad", "01", "0", "0"))
    assert got is not None and np.array_equal(got[2], canon) and not np.array_equal(got[2], own)


def test_row_whose_i_auroc_does_not_come_back_is_left_out_and_counted(results):
    ids, s, own, canon = btad01(np.random.default_rng(4), flip=3)
    f = results / "run" / "kaggle_v1" / "c.npz"
    compact.save(f, ids, s, own)
    r = row(f, s, canon)  # I-AUROC of the canonical labels, but the row says the method's own were used
    sc = br.Scores([r])
    assert sc.get(("m", "v", "btad", "01", "0", "0")) is None
    assert len(sc.mismatch) == 1 and sc.mismatch[0][:4] == ("m", "v", "btad", "01")


def test_non_canonical_test_set_is_not_paired(results):
    ids, s, own, _ = btad01(np.random.default_rng(5))
    f = results / "run" / "kaggle_v1" / "c.npz"
    compact.save(f, ids, s, own)
    r = row(f, s, own, testset="method's own")
    assert br.Scores([r]).get(("m", "v", "btad", "01", "0", "0")) is None


def test_missing_row_is_none(results):
    assert br.Scores([]).get(("m", "v", "btad", "01", "0", "0")) is None


def means(rows):
    import make_results as mr

    return mr.seed_means(rows)


def cell(source, variant, shots, seed, value=90.0):
    import make_results as mr

    return {**{m: "" for m in mr.METRICS}, "source": source, "variant": variant, "dataset": "btad", "class": "01",
            "shots": str(shots), "seed": seed, "testset": "canonical", "I-AUROC": str(value)}


def test_few_shot_column_needs_all_standard_seeds_like_results_md():
    first, second = (lambda ds: "first"), (lambda ds: "second")
    rows = [cell("m", "first", 1, "10")]  # first choice has seed 10 only: RESULTS.md skips it
    rows += [cell("m", "second", 1, s) for s in ("10", "20", "30")]
    assert br.column_rows(means(rows), [first, second], "m", "btad", 1, True) == ("second", ("10", "20", "30"))


def test_single_run_column_takes_the_lowest_seed():
    only = lambda ds: "zs"  # noqa: E731
    rows = [cell("m", "zs", 0, s) for s in ("20", "0")]
    assert br.column_rows(means(rows), [only], "m", "btad", 0, False) == ("zs", ("0",))
    assert br.column_rows(means([]), [only], "m", "btad", 0, False) is None
