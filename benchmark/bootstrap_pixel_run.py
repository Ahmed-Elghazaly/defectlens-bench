"""Paired bootstrap intervals of pixel AUROC for the zero-shot and transductive tables: benchmark/BOOTSTRAP_PIXEL.csv.

What: two steps around benchmark/pixel_draws.py (per-method draws of pixel AUROC under a resample fixed by the class).
  jobs  lists the class files with maps behind every zero-shot / transductive P-AUROC cell of RESULTS.md (same
        variant choice as make_results): files kept here (git, the staging mirror, enhancement raw files regenerated
        by their runner) -> pixel_draws runs on them here (results/pixel_draws_local); files that
        stay on Kaggle (their path in the score extraction's INDEX.csv) -> kaggle/pixel_draws/jobs.json for the
        CPU kernel kaggle/pixel_draws (its output is imported as results/pixel_draws_kaggle).
  pair  checks every binned point value against the row's exact P-AUROC (within TOL) and pairs the columns as
        bootstrap_run.py does: per dataset, the difference of the class-mean pixel AUROC (exact values) with the
        95 % percentile interval of the paired draws' differences (B = 1000). Few-shot cells are left out: their maps
        were kept for seed 10 only (SubspaceAD, the enhancement), so the three-seed mean cannot be resampled.
Why: AGENTS.md section 2, rule 6, for the pixel metric that every method defines (AUPRO and the PR metrics are
not resampled here).
Usage: PYTHONPATH=src python benchmark/bootstrap_pixel_run.py jobs | pair
"""

from __future__ import annotations

import csv
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmark")]
import make_results as mr  # noqa: E402
import pixel_draws  # noqa: E402
from build_table import load_rows  # noqa: E402
from import_run import locate, staged_dir  # noqa: E402

from defectlens_bench.eval import compact  # noqa: E402
from defectlens_bench.eval.protocol import DATASETS  # noqa: E402

RESULTS = ROOT / "benchmark" / "results"
LOCAL = RESULTS / "pixel_draws_local"
KAGGLE_JOBS = ROOT / "benchmark" / "kaggle" / "pixel_draws" / "jobs.json"
MASKS = ROOT / "benchmark" / "canonical_masks" / "canonical_masks"  # manifest in git, arrays in the staging mirror
TOL = 0.02  # points: binned point value against the row's exact P-AUROC
SAME_MAPS = {"V1+addon-transductive-k8": "V1-transductive-k8"}  # the add-on changes image scores only: its pixel
#                                                                values are V1's (kaggle/enhance class_rows)
FIELDS = ["regime", "shots", "dataset", "method_a", "method_b", "variant_a", "seeds_a", "variant_b", "seeds_b",
          "classes", "runs", "a", "b", "diff", "lo", "hi", "significant", "n_boot", "note"]


def key(r: dict) -> str:
    return "|".join(str(r[k]) for k in ("source", "variant", "dataset", "class", "shots", "seed"))


def maps_key(k: str) -> str:
    """The key whose maps a row's pixel values come from (itself, or V1's for an add-on row)."""
    src, var, *rest = k.split("|")
    return "|".join([src, SAME_MAPS.get(var, var), *rest])


def cells(rows: list[dict]):
    """(regime, column, source, variant, seed, dataset) of every zero-shot / transductive cell with masks."""
    sm = mr.seed_means(rows)
    for regime, methods in (("zero-shot", mr.ZERO_SHOT), ("transductive", mr.TRANSDUCTIVE)):
        for ds in DATASETS:
            if not DATASETS[ds].has_masks:
                continue
            for col, source, choosers in methods:
                hit = mr.pick(sm, source, choosers, ds, 0, None)
                if hit:
                    yield regime, col, source, choosers[hit[0]](ds), sorted(hit[1])[0], ds


def jobs(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """(local jobs, Kaggle jobs) for every class row behind a cell (rows without pixel values are skipped)."""
    by = {key(r): r for r in rows}
    extract = {}
    with open(RESULTS / "scores_extract/kaggle_v1/INDEX.csv", newline="") as fh:
        for e in csv.DictReader(fh):
            extract[e["sha256"]] = e["input_path"]
    local, kaggle, seen = [], [], set()
    for _, _, source, variant, seed, ds in cells(rows):
        for cls in DATASETS[ds].classes:
            r = by.get(maps_key(f"{source}|{variant}|{ds}|{cls}|0|{seed}"))
            if r is None or r["P-AUROC"] in ("", "nan") or key(r) in seen:
                continue
            seen.add(key(r))
            base = {"key": key(r), "dataset": ds, "class": cls, "file_sha256": r["file_sha256"]}
            runs = sorted(RESULTS.glob(f"{r['_run']}/kaggle_v*"))
            if r["file"].startswith("raw/"):
                raw = next((f for f in (locate(run, r["file"], staged_dir(run)) for run in runs) if f), None)
                if raw is not None:
                    local.append({**base, "raw": str(raw), "loader": r["dataset"], "cls": r["class"]})
                continue
            names = [r["file"]] + ([r["file"].split("/", 1)[1]] if "/" in r["file"] else []) if r["file"] else []
            found = next((f for run in runs for n in names if (f := locate(run, n, staged_dir(run))) is not None
                          and f.suffix == ".npz" and compact.sha256_of(f) == r["file_sha256"]), None)
            if found is not None:
                local.append({**base, "path": str(found)})
            elif r["file_sha256"] in extract:
                kaggle.append({**base, "path": extract[r["file_sha256"]]})
    return local, kaggle


def mask_root(tmp: Path) -> Path:
    """A folder MaskStore can read: the manifest from git and each array from git or the staging mirror (linked;
    MaskStore checks every array's SHA-256 against the manifest)."""
    staged = staged_dir(MASKS)
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "MASKS_MANIFEST.json").symlink_to(MASKS / "MASKS_MANIFEST.json")
    for entry in json.loads((MASKS / "MASKS_MANIFEST.json").read_text()).values():
        src = next((p for p in (MASKS / entry["file"], staged / entry["file"]) if p.is_file()), None)
        if src is None:
            raise FileNotFoundError(f"mask array {entry['file']} is neither in git nor in the staging mirror")
        (tmp / entry["file"]).parent.mkdir(parents=True, exist_ok=True)
        (tmp / entry["file"]).symlink_to(src)
    return tmp


def read_draws(folder: Path) -> dict[str, dict]:
    """key -> {"point": binned point, "draws": (B,)} of one pixel_draws output folder (status ok only)."""
    idx = locate(folder, "INDEX.csv", staged_dir(folder))
    table = locate(folder, "DRAWS.csv", staged_dir(folder))  # over 5 MB it is in the staging mirror (big files)
    if idx is None or table is None:
        return {}
    with open(table, newline="") as fh:
        values = {r[0]: np.array([float(x) for x in r[1:]]) for r in csv.reader(fh)}
    out = {}
    with open(idx, newline="") as fh:
        for e in csv.DictReader(fh):
            if e["status"] == "ok":
                out[e["key"]] = {"point": float(e["point_binned"]), "draws": values[e["key"]]}
    return out


def pair(rows: list[dict], draws: dict[str, dict]) -> tuple[list[dict], list[tuple]]:
    """BOOTSTRAP_PIXEL rows, and the rows whose binned point misses their exact P-AUROC by more than TOL."""
    by = {key(r): r for r in rows}
    off = [(k, d["point"], float(by[k]["P-AUROC"])) for k, d in draws.items()
           if k in by and abs(d["point"] - float(by[k]["P-AUROC"])) > TOL]
    bad = {k for k, _, _ in off}
    out = []
    groups: dict[tuple, dict] = {}
    for regime, col, source, variant, seed, ds in cells(rows):
        groups.setdefault((regime, ds), {})[col] = (source, variant, seed)
    for (regime, ds), cols in groups.items():
        for (ca, (sa, va, ea)), (cb, (sb, vb, eb)) in combinations(cols.items(), 2):
            if SAME_MAPS.get(va, va) == SAME_MAPS.get(vb, vb) and sa == sb:  # one set of maps: difference 0
                continue
            base = {"regime": regime, "shots": 0, "dataset": ds, "method_a": ca, "method_b": cb, "variant_a": va,
                    "seeds_a": ea, "variant_b": vb, "seeds_b": eb}
            ka = {c: maps_key(f"{sa}|{va}|{ds}|{c}|0|{ea}") for c in DATASETS[ds].classes}
            kb = {c: maps_key(f"{sb}|{vb}|{ds}|{c}|0|{eb}") for c in DATASETS[ds].classes}
            classes = [c for c in DATASETS[ds].classes if ka[c] in draws and kb[c] in draws
                       and ka[c] not in bad and kb[c] not in bad]
            if len(classes) < len(DATASETS[ds].classes):
                out.append({**base, "note": f"pixel draws missing or off for "
                                            f"{len(DATASETS[ds].classes) - len(classes)} class(es)"})
                continue
            a = np.mean([float(by[ka[c]]["P-AUROC"]) for c in classes])
            b = np.mean([float(by[kb[c]]["P-AUROC"]) for c in classes])
            d = np.mean([draws[ka[c]]["draws"] for c in classes], axis=0) - np.mean(
                [draws[kb[c]]["draws"] for c in classes], axis=0)
            lo, hi = np.percentile(d, [2.5, 97.5])
            out.append({**base, "classes": len(classes), "runs": 1, "a": float(a), "b": float(b),
                        "diff": float(a - b), "lo": float(lo), "hi": float(hi),
                        "significant": bool(lo > 0 or hi < 0), "n_boot": len(d), "note": ""})
    return out, off


def main(step: str) -> None:
    rows = load_rows()
    if step == "jobs":
        local, kaggle = jobs(rows)
        LOCAL.mkdir(parents=True, exist_ok=True)
        KAGGLE_JOBS.parent.mkdir(parents=True, exist_ok=True)
        KAGGLE_JOBS.write_text(json.dumps(kaggle, indent=1) + "\n")
        print(f"{len(local)} local jobs, {len(kaggle)} Kaggle jobs")
        import tempfile

        with tempfile.TemporaryDirectory(prefix="masks_") as tmp:  # job list: this machine's paths, not kept
            runner = ROOT / "benchmark/kaggle/enhance/main.py"  # regenerates enhancement class files
            (Path(tmp) / "jobs.json").write_text(json.dumps(local))
            pixel_draws.main(Path(tmp) / "jobs.json", LOCAL, mask_root(Path(tmp) / "masks"), runner)
        return
    draws = read_draws(LOCAL)
    for folder in sorted(RESULTS.glob("pixel_draws_kaggle/kaggle_v*")):
        draws.update(read_draws(folder / "pixel_draws") if (folder / "pixel_draws").exists() else read_draws(folder))
    out, off = pair(rows, draws)
    with open(ROOT / "benchmark" / "BOOTSTRAP_PIXEL.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in out:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) and not math.isnan(v) else v) for k, v in r.items()})
    done = [r for r in out if not r["note"]]
    print(f"{len(draws)} draw sets; {len(done)} pairs computed, {sum(r['significant'] for r in done)} significant, "
          f"{len(out) - len(done)} skipped; {len(off)} binned points off by > {TOL}: {off[:3]}")


if __name__ == "__main__":
    main(sys.argv[1])
