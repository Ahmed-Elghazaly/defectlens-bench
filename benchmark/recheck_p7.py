"""Redo the test-set checks of the phase-7 re-score from its exported image ids.

What: reads benchmark/results/p7_maps/kaggle_vN/ (the Kaggle run's per_class.csv and ids.csv, imported unchanged) and
writes benchmark/results/p7_maps/per_class.csv: the Kaggle rows with `testset` and `ids_sha256` recomputed with the
current id rule (protocol.norm_id) against benchmark/testsets (benchmark/make_testsets.py).
The metrics are not touched (they do not depend on how ids are matched). AdaptCLIP's KSDD rows (its paper's 340
strips) are renamed to the variant "...-340strips", so they never share a setting with the canonical whole-image run.
Why: the id rule was refined after the run (VisA's two folder layouts); redoing only the id checks needs no new run.
Usage: PYTHONPATH=src python benchmark/recheck_p7.py [kaggle_vN]   (the imported run folder; default kaggle_v4)
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from defectlens_bench.eval.protocol import canonical  # noqa: E402
from defectlens_bench.eval.score import (  # noqa: E402
    ROW_FIELDS,
    canonical_labels,
    compare_testset,
    ids_digest,
    load_testsets,
    write_csv,
)

RUN = ROOT / "benchmark/results/p7_maps/" / (sys.argv[1] if len(sys.argv) > 1 else "kaggle_v4")
STAGING = ROOT.parent / "defectlens-bench-artifacts"


def main() -> None:
    ids_path = RUN / "ids.csv"
    ids_path = ids_path if ids_path.exists() else STAGING / ids_path.relative_to(ROOT)
    files: dict[tuple, tuple[list, list]] = defaultdict(lambda: ([], []))
    with open(ids_path, newline="") as fh:
        for r in csv.DictReader(fh):
            ds, cls = canonical(r["dataset"], r["class"])  # rows carry canonical names, ids.csv the method's own
            key = (r["source"], r["variant"], ds, cls, r["shots"], r["seed"])
            files[key][0].append(r["id"])
            files[key][1].append(int(r["label"]))
    testsets = load_testsets(ROOT / "benchmark/testsets")  # written by benchmark/make_testsets.py
    with open(RUN / "per_class.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        ids, labels = files[(r["source"], r["variant"], r["dataset"], r["class"], r["shots"], r["seed"])]
        if len(ids) != int(r["n_test"]):
            raise SystemExit(f"ids of {r['file']} do not match its row ({len(ids)} vs {r['n_test']})")
        canon = testsets.get((r["dataset"], r["class"]))
        if r.get("label_source", "").startswith("canonical"):  # the row was scored with the canonical labels
            labels = [int(x) for x in canonical_labels(ids, labels, canon, r["dataset"])[0]]
        r["testset"] = compare_testset(ids, labels, canon, r["dataset"])
        r["ids_sha256"] = ids_digest(ids, labels, r["dataset"])
        if r["source"] == "adaptclip" and r["dataset"] == "ksdd":  # its paper's 340 strips, not the canonical 399
            r["variant"] += "-340strips"  # images: a variant of its own (the canonical run is benchmark/kaggle/gap)
    write_csv(ROOT / "benchmark/results/p7_maps/per_class.csv", rows, ROW_FIELDS)
    other = sorted({(r["source"], r["dataset"], r["testset"][:60]) for r in rows if r["testset"] != "canonical"})
    print(f"{len(rows)} rows; not canonical:", other)


if __name__ == "__main__":
    main()
