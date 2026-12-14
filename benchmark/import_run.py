"""Import one finished Kaggle scoring run into benchmark/results/<name>/ and redo its row checks on the Mac.

What:
  1. copies the downloaded output folder unchanged into benchmark/results/<name>/kaggle_v<N>/, one provenance row per
     file (tools/import_git.import_dir: text files into git, class files and other arrays into the staging folder
     that is uploaded to Hugging Face);
  2. re-checks every result row against the class file that came with it: the file's SHA-256 equals the row's
     file_sha256 (compact files; the enhancement run's raw/ files are the inputs of its compact files, so only their
     ids are checked), the image ids and labels give the row's ids_sha256 and n_test, and the test-set verdict is
     recomputed with the current id rule (protocol.norm_id) against benchmark/testsets (make_testsets.py);
  3. MRAD re-run scored with evaluator 1.0.0 (its class files hold float32 image scores; compact.py says why that is
     not metric-neutral): recomputes the image metrics from MRAD's own float64 scores (mrad_outputs/<stage>/
     <dataset>/scores_mrad_<head>.json, written in the same run), after checking that they cover exactly the row's
     images and labels and round to the class file's float32 scores; pixel metrics do not depend on the scores;
  4. writes benchmark/results/<name>/per_class.csv, the rows build_table.py reads (ROW_FIELDS; the run's extra
     columns stay in the imported copy).
The metrics are not recomputed here (the shared evaluator computed them next to the maps on Kaggle). Rows whose class
file is not in the folder (dropped by the runner, e.g. SubspaceAD's seeds 20 / 30, or left in the Kaggle output
to keep the download small) keep the kernel's verdicts and are counted in the report.
Why: build_table.py reads one per_class.csv per run folder; the copy keeps the run's own bytes for provenance, and the
re-check makes sure each row describes the file it names, on the current protocol.
Usage: PYTHONPATH=src python benchmark/import_run.py NAME DOWNLOADED_DIR --kernel OWNER/SLUG --version N
       (DOWNLOADED_DIR = the folder holding the run's per_class.csv, e.g. <download>/mrad)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
import numpy as np  # noqa: E402

from defectlens_bench.eval import compact  # noqa: E402
from defectlens_bench.eval.metrics import EVALUATOR_VERSION, image_metrics  # noqa: E402
from defectlens_bench.eval.protocol import DATASETS, canonical  # noqa: E402
from defectlens_bench.eval.score import (  # noqa: E402
    ROW_FIELDS,
    canonical_labels,
    compare_testset,
    ids_digest,
    load_testsets,
    write_csv,
)

STAGING = ROOT.parent / "defectlens-bench-artifacts"  # mirrors repo paths (tools/import_git.py)


def staged_dir(run_dir: Path, staging: Path = STAGING) -> Path | None:
    """Where tools/import_git.py put a run folder's arrays and big files (the staging mirror of the repo path)."""
    return staging / run_dir.relative_to(ROOT) if run_dir.is_relative_to(ROOT) else None


def locate(run_dir: Path, rel: str, staged: Path | None) -> Path | None:
    """A file named relative to the run's output folder, in the imported copy: in git (run_dir) or in staging."""
    if not rel or Path(rel).is_absolute():  # runner-local paths (/tmp/...) name files the runner deleted
        return None
    for base in (run_dir, staged):
        if base is not None and (base / rel).is_file():
            return base / rel
    return None


def ids_labels(path: Path) -> tuple[np.ndarray, np.ndarray, bool]:
    """(ids, labels, is_compact) of a class file: a compact file (compact.load) or an enhancement raw/ file."""
    with np.load(path, allow_pickle=False) as z:
        if "scores" in z.files:
            d = compact.load(path)
            return d["ids"], d["labels"].astype(np.uint8), True
        return z["ids"], z["labels"].astype(np.uint8), False


def recheck(rows: list[dict], run_dir: Path, testsets: dict, staged: Path | None, prefix: str = "") -> dict:
    """Re-check rows in place against their files (see the module docstring). Returns the report counts; raises
    ValueError if a file contradicts its row (wrong bytes, other images, other count)."""
    rep = {"rows": len(rows), "checked": 0, "sha_checked": 0, "file_missing": 0, "testset_changed": []}
    for r in rows:
        rel = r["file"].removeprefix(prefix) if prefix else r["file"]  # runners that name files from /kaggle/working
        path = locate(run_dir, rel, staged)
        if path is None:
            rep["file_missing"] += 1
            continue
        ids, labels, is_compact = ids_labels(path)
        canon = testsets.get((r["dataset"], r["class"]))
        if r.get("label_source", "").startswith("canonical"):  # scored with the canonical labels (evaluator >= 1.2.0)
            labels = canonical_labels(ids, labels, canon, r["dataset"])[0].astype(np.uint8)
        if is_compact:
            if compact.sha256_of(path) != r["file_sha256"]:
                raise ValueError(f"{path}: SHA-256 differs from its row's file_sha256")
            rep["sha_checked"] += 1
        if len(ids) != int(r["n_test"]) or ids_digest(ids, labels, r["dataset"]) != r["ids_sha256"]:
            raise ValueError(f"{path}: image ids / labels differ from its row ({r['variant']} {r['class']})")
        verdict = compare_testset(ids, labels, canon, r["dataset"])
        if verdict != r["testset"]:
            rep["testset_changed"].append((r["variant"], r["dataset"], r["class"], r["testset"][:60], verdict[:60]))
            r["testset"] = verdict
        rep["checked"] += 1
    return rep


def mrad_scores_file(variant: str, dataset: str) -> str:
    """The MRAD re-run's own score file of a row (kaggle/mrad/main.py's names):
    'stage1-models-tf-rerun' -> mrad_outputs/stage1/<ds>/scores_mrad_tf.json,
    'stage3-ft-plus-rerun'   -> mrad_outputs/stage3/<ds>/scores_mrad_ft.json."""
    parts = variant.split("-")
    head = parts[2] if parts[0] == "stage1" else parts[1]
    return f"mrad_outputs/{parts[0]}/{dataset}/scores_mrad_{head}.json"


def mrad_float64_images(rows: list[dict], run_dir: Path, staged: Path | None) -> dict:
    """Step 3 of the module docstring, in place, for MRAD rows of evaluator 1.0.0. Returns counts; raises ValueError
    if a score file contradicts its row (other images or labels, or scores that do not round to the class file's)."""
    rep = {"rows_updated": 0, "values_changed": 0, "max_abs_change": 0.0, "no_score_file": 0}
    cache: dict[str, dict] = {}
    for r in rows:
        if r["source"] != "mrad" or r["evaluator_version"] != "1.0.0":
            continue
        rel = mrad_scores_file(r["variant"], r["dataset"])
        if rel not in cache:
            path = locate(run_dir, rel, staged)
            by_cls: dict[str, list[dict]] = {}
            for rec in json.loads(path.read_text()) if path is not None else []:
                by_cls.setdefault(canonical(r["dataset"], rec["cls"])[1], []).append(rec)
            cache[rel] = by_cls
        recs = cache[rel].get(r["class"])
        if not recs:
            rep["no_score_file"] += 1
            continue
        ids = [x["sample_id"] for x in recs]
        labels = np.asarray([int(x["label"]) for x in recs], dtype=np.uint8)
        scores = np.asarray([float(x["score"]) for x in recs], dtype=np.float64)
        if len(ids) != int(r["n_test"]) or ids_digest(ids, labels, r["dataset"]) != r["ids_sha256"]:
            raise ValueError(f"{rel} {r['class']}: images / labels differ from the row")
        f = locate(run_dir, r["file"], staged)
        if f is not None:  # the class file holds the same scores rounded to float32 (same order as its ids)
            d = compact.load(f)
            order = {i: k for k, i in enumerate(ids)}
            if not np.array_equal(d["scores"], scores[[order[i] for i in d["ids"]]].astype(np.float32)):
                raise ValueError(f"{rel} {r['class']}: scores do not round to the class file's")
        spec = DATASETS[r["dataset"]]
        if spec.has_normal_test and labels.any() and not labels.all():
            for m, v in image_metrics(scores, labels).items():
                old = float(r[m]) if r[m] not in ("", None) else math.nan
                if not (v == old or (math.isnan(v) and math.isnan(old))):  # a NaN on one side only counts as inf
                    rep["values_changed"] += 1
                    change = math.inf if math.isnan(v) or math.isnan(old) else abs(v - old)
                    rep["max_abs_change"] = max(rep["max_abs_change"], change)
                r[m] = v
        r["evaluator_version"] = EVALUATOR_VERSION
        r["note"] = (r["note"] + "; " if r["note"] else "") + \
            f"image metrics from MRAD's float64 scores ({rel.rsplit('/', 1)[1]}; evaluator {EVALUATOR_VERSION})"
        rep["rows_updated"] += 1
    return rep


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("name", help="run folder under benchmark/results/")
    ap.add_argument("src", help="downloaded output folder holding per_class.csv")
    ap.add_argument("--kernel", required=True, help="OWNER/SLUG of the Kaggle notebook")
    ap.add_argument("--version", required=True, type=int)
    a = ap.parse_args(argv)
    src = Path(a.src).expanduser().resolve()
    run = json.loads((src / "RUN.json").read_text())  # fails early on an unfinished download
    run_dir = ROOT / "benchmark/results" / a.name / f"kaggle_v{a.version}"
    if run_dir.exists():
        raise SystemExit(f"{run_dir} exists (imports never overwrite)")
    from import_git import import_dir

    url = (f"https://www.kaggle.com/code/{a.kernel} (version {a.version}, eval code "
           f"{run.get('eval_code_commit', '?')[:7]})")
    files = import_dir(src, run_dir, f"kaggle_{a.kernel.split('/')[0]}", url)  # SOURCES.csv ids: kaggle_<account>
    staged = staged_dir(run_dir)
    per_class = locate(run_dir, "per_class.csv", staged)  # over 5 MB it is staged like any big file
    if per_class is None:
        raise SystemExit(f"{src} has no per_class.csv")
    with open(per_class, newline="") as fh:
        rows = list(csv.DictReader(fh))
    rep = recheck(rows, run_dir, load_testsets(ROOT / "benchmark/testsets"), staged, prefix=f"{src.name}/")
    f64 = mrad_float64_images(rows, run_dir, staged)
    write_csv(ROOT / "benchmark/results" / a.name / "per_class.csv", rows, ROW_FIELDS)
    print(f"{len(files)} files imported into {run_dir.relative_to(ROOT)}; {rep['rows']} rows, {rep['checked']} "
          f"checked against their files ({rep['sha_checked']} by SHA-256), {rep['file_missing']} without a file")
    if f64["rows_updated"] or f64["no_score_file"]:
        print(f"MRAD float64 image scores: {f64}")
    for change in rep["testset_changed"]:
        print("test-set verdict changed:", change)


if __name__ == "__main__":
    main(sys.argv[1:])
