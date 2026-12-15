"""Score compact per-class files with the shared evaluator, check their test sets, and aggregate to dataset level.

What:
  score_file(path, ...)    one compact class file -> one row: run labels, counts, test-set check, the 14 metrics.
                           Ground truth comes from the benchmark: canonical masks (MaskStore) and, when every image
                           of the file is in the class's canonical test set, the canonical labels (a method's own
                           labels can be wrong, e.g. a defect lost in a mask resize); label_source says which.
  testset_rows(path, ...)  the (class, normalized id, label) list of one file: how canonical test sets are written
  aggregate(rows)          per-class rows -> per-dataset rows: macro mean over classes (per seed), then mean and
                           sample standard deviation (ddof = 1) over seeds
CLI (repo root): python -m defectlens_bench.eval.score files JOBS.csv OUT.csv [--testsets DIR]
                 python -m defectlens_bench.eval.score summary ROWS.csv OUT.csv
JOBS.csv columns: path, source, variant, dataset, class, shots, seed, note (dataset / class in the method's naming;
they are mapped to the canonical names by protocol.canonical).
Why: one code path turns every method's saved outputs into comparable numbers (benchmark/README.md).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import compact
from .metrics import EVALUATOR_VERSION, IMAGE_METRICS, METRICS, PIXEL_METRICS, evaluate_class, reason
from .protocol import DATASETS, canonical, norm_id

ROW_FIELDS = ["source", "variant", "dataset", "class", "shots", "seed", "n_test", "n_normal", "n_anomalous",
              "testset", "label_source", "mask_source", "ids_sha256", "file", "file_sha256", *METRICS, "reason", "note",
              "evaluator_version"]
SUMMARY_FIELDS = ["source", "variant", "dataset", "shots", "n_seeds", "n_seeds_image", "n_seeds_pixel", "seeds",
                  "n_classes", "testset",
                  *[f"{m}{s}" for m in METRICS for s in ("", "_sd")], "note", "evaluator_version"]


def ids_digest(ids, labels, dataset: str) -> str:
    """SHA-256 of the sorted (normalized id, label) pairs: equal digests = the same test images and labels."""
    pairs = sorted(f"{norm_id(i, dataset)}\t{int(lab)}" for i, lab in zip(ids, labels, strict=True))
    return hashlib.sha256("\n".join(pairs).encode()).hexdigest()


def load_testsets(folder: Path | None) -> dict[tuple[str, str], dict[str, int]]:
    """benchmark/testsets/<dataset>.csv files (class, id, label) -> {(dataset, class): {id: label}}."""
    out: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
    if folder is None:
        return out
    for f in sorted(Path(folder).glob("*.csv")):
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                out[(f.stem, r["class"])][r["id"]] = int(r["label"])
    return out


def compare_testset(ids, labels, canon: dict[str, int] | None, dataset: str) -> str:
    """'canonical' if the normalized ids and labels equal the canonical test set; else what differs."""
    if not canon:
        return "no canonical list"
    mine = {norm_id(i, dataset): int(lab) for i, lab in zip(ids, labels, strict=True)}
    if mine == canon:
        return "canonical"
    common = set(mine) & set(canon)
    wrong = sum(mine[i] != canon[i] for i in common)
    return f"different: {len(common)} of {len(canon)} canonical images present, {len(mine) - len(common)} extra, " \
           f"{wrong} labels differ"


class MaskStore:
    """The canonical 256 x 256 masks (benchmark/kaggle/canonical_masks: <dataset>/<class>.npz with ids, labels,
    packed masks), looked up by normalized image id, so every method is scored against the same ground truth."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self._cache: dict[tuple[str, str], dict[str, np.ndarray]] = {}
        self._files: dict[tuple[str, str], Path] = {}
        manifest = json.loads((self.root / "MASKS_MANIFEST.json").read_text())  # "<loader dataset>/<class>": entry
        for key, entry in manifest.items():
            name, cls = key.split("/", 1)
            f = self.root / entry["file"]
            if compact.sha256_of(f) != entry["sha256"]:
                raise ValueError(f"{f} differs from MASKS_MANIFEST.json")
            self._files[canonical(name, cls)] = f

    def masks_for(self, ds: str, cls: str, ids) -> np.ndarray | None:
        """(N, 256, 256) bool canonical masks in the order of `ids`, or None if any image is not in the store."""
        key = (ds, cls)
        if key not in self._files:
            return None
        if key not in self._cache:
            with np.load(self._files[key], allow_pickle=False) as z:
                masks = np.unpackbits(z["masks"], axis=-1, count=compact.MAP_SIZE).astype(bool)
                self._cache[key] = {norm_id(i, ds): m for i, m in zip(z["ids"].tolist(), masks, strict=True)}
        table = self._cache[key]
        wanted = [norm_id(i, ds) for i in ids]
        if any(w not in table for w in wanted):
            return None
        return np.stack([table[w] for w in wanted])


def canonical_labels(ids, own, canon: dict[str, int] | None, dataset: str) -> tuple[np.ndarray, str]:
    """The labels to score with, and where they come from: the canonical ones when every image is in the canonical
    test set (how many of the method's own differ is said), else the method's own. own: (N,) bool or 0/1."""
    own = np.asarray(own).astype(bool)
    keys = [norm_id(i, dataset) for i in ids]
    if not canon or any(k not in canon for k in keys):
        return own, "method's own (" + ("no canonical list" if not canon else "images not in the canonical set") + ")"
    lab = np.asarray([bool(canon[k]) for k in keys])
    differ = int((lab != own).sum())
    return lab, "canonical" + (f" ({differ} of the method's own labels differ)" if differ else "")


def score_file(path: Path, *, source: str, variant: str, dataset: str, cls: str, shots: int, seed: int | str,
               note: str = "", testsets: dict | None = None, masks: MaskStore | None = None) -> dict:
    """One compact class file -> one result row (metrics in percent, NaN where undefined; see metrics.reason)."""
    d = compact.load(path)
    ds, c = canonical(dataset, cls)
    spec = DATASETS[ds]
    ids = d["ids"]
    if len({norm_id(i, ds) for i in ids}) != len(ids):
        raise ValueError(f"{path}: image ids are not unique after normalization")
    labels, label_source = canonical_labels(ids, d["labels"], (testsets or {}).get((ds, c)), ds)
    gt = None
    mask_source = ""
    if spec.has_masks and "maps" in d:
        gt = masks.masks_for(ds, c, ids) if masks is not None else None
        mask_source = "canonical"
        if gt is None and "masks" in d:  # no store, or images outside it (e.g. KSDD strips): the method's own masks
            gt = d["masks"]
            mask_source = "method's own (" + ("images not in the canonical set" if masks is not None
                                              else "no canonical masks given") + ")"
    has_maps = gt is not None
    image_ok = spec.has_normal_test and labels.any() and not labels.all()
    res = evaluate_class(d["scores"] if image_ok else None, labels if image_ok else None,
                         d["maps"] if has_maps else None, gt)
    n_anom = int(labels.sum())
    why = reason(res, has_maps, len(labels) - n_anom, n_anom, spec.has_masks)
    if spec.has_masks and "maps" not in d:
        why = (why + "; " if why else "n/a: ") + "maps not saved (pixel metrics not computed)"
    elif spec.has_masks and gt is None:  # maps, but neither the mask store nor the file has this class's masks
        why = (why + "; " if why else "n/a: ") + "masks not given (pixel metrics not computed)"
    return {"source": source, "variant": variant, "dataset": ds, "class": c, "shots": int(shots), "seed": seed,
            "n_test": len(labels), "n_normal": len(labels) - n_anom, "n_anomalous": n_anom,
            "testset": compare_testset(ids, labels, (testsets or {}).get((ds, c)), ds), "label_source": label_source,
            "mask_source": mask_source,
            "ids_sha256": ids_digest(ids, labels, ds), "file": str(path), "file_sha256": compact.sha256_of(path),
            **res, "reason": why, "note": note, "evaluator_version": EVALUATOR_VERSION}


def testset_rows(path: Path, dataset: str, cls: str) -> list[dict]:
    """(class, normalized id, label) rows of one file, sorted: the content of a canonical test-set list."""
    d = compact.load(path)
    ds, c = canonical(dataset, cls)
    if len({norm_id(i, ds) for i in d["ids"]}) != len(d["ids"]):
        raise ValueError(f"{path}: image ids are not unique after normalization")
    return sorted(({"class": c, "id": norm_id(i, ds), "label": int(lab)} for i, lab in zip(d["ids"], d["labels"],
                                                                                        strict=True)),
                  key=lambda r: r["id"])


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def aggregate(rows: list[dict]) -> list[dict]:
    """Per-class rows -> per-dataset rows (see module docstring). A class whose metric is NaN is left out of that
    metric's mean; n_classes counts the class files."""
    by_seed: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        by_seed[(r["source"], r["variant"], r["dataset"], int(r["shots"]), str(r["seed"]))].append(r)
    by_run: dict[tuple, list[tuple[str, dict]]] = defaultdict(list)
    for (src, var, ds, shots, seed), rs in by_seed.items():
        means = {}
        for m in METRICS:
            vals = [_f(r[m]) for r in rs if not math.isnan(_f(r[m]))]
            means[m] = float(np.mean(vals)) if vals else math.nan
        means["_n_classes"] = len(rs)
        means["_testset"] = "canonical" if all(r["testset"] == "canonical" for r in rs) else \
            "; ".join(sorted({r["testset"] for r in rs if r["testset"] != "canonical"}))[:300]
        means["_note"] = "; ".join(sorted({r.get("note", "") for r in rs if r.get("note")}))
        means["_versions"] = {r.get("evaluator_version") or EVALUATOR_VERSION for r in rs}
        by_run[(src, var, ds, shots)].append((seed, means))
    out = []
    for (src, var, ds, shots), seeds in sorted(by_run.items()):
        row = {"source": src, "variant": var, "dataset": ds, "shots": shots, "n_seeds": len(seeds),
               "seeds": " ".join(sorted(s for s, _ in seeds)), "n_classes": seeds[0][1]["_n_classes"],
               "testset": "; ".join(sorted({m["_testset"] for _, m in seeds})),
               "note": "; ".join(sorted({m["_note"] for _, m in seeds if m["_note"]})),
               "evaluator_version": " ".join(sorted(set().union(*(m["_versions"] for _, m in seeds))))}
        for m in METRICS:
            vals = [s[m] for _, s in seeds if not math.isnan(s[m])]
            row[m] = float(np.mean(vals)) if vals else math.nan
            row[f"{m}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else math.nan
        # seeds that carry image / pixel metrics (a run may have saved maps for one seed only)
        row["n_seeds_image"] = sum(any(not math.isnan(s[m]) for m in IMAGE_METRICS) for _, s in seeds)
        row["n_seeds_pixel"] = sum(any(not math.isnan(s[m]) for m in PIXEL_METRICS) for _, s in seeds)
        out.append(row)
    return out


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) and not math.isnan(v) else
                            ("" if isinstance(v, float) else v)) for k, v in r.items()})


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("files")
    f.add_argument("jobs")
    f.add_argument("out")
    f.add_argument("--testsets")
    s = sub.add_parser("summary")
    s.add_argument("rows")
    s.add_argument("out")
    a = ap.parse_args(argv)
    if a.cmd == "files":
        ts = load_testsets(Path(a.testsets) if a.testsets else None)
        with open(a.jobs, newline="") as fh:
            jobs = list(csv.DictReader(fh))
        rows = [score_file(Path(j["path"]), source=j["source"], variant=j["variant"], dataset=j["dataset"],
                           cls=j["class"], shots=int(j["shots"]), seed=j["seed"], note=j.get("note", ""), testsets=ts)
                for j in jobs]
        write_csv(Path(a.out), rows, ROW_FIELDS)
    else:
        with open(a.rows, newline="") as fh:
            rows = list(csv.DictReader(fh))
        write_csv(Path(a.out), aggregate(rows), SUMMARY_FIELDS)


if __name__ == "__main__":
    main(sys.argv[1:])
