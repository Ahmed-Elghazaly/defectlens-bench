"""Paired bootstrap intervals for every pair of methods in RESULTS.md's tables: benchmark/BOOTSTRAP.csv.

What: for each regime (zero-shot; few-shot k = 1, 2, 4; transductive) and each dataset, the columns of
make_results.py (same variant choice) are paired, and bootstrap.paired_diff_runs gives the I-AUROC difference with its
95 % interval (B = 1000, paired, stratified by label). Few-shot cells pair the three standard seeds (one image
resample shared by all seeds of both methods), so the difference is the one RESULTS.md shows (mean over seeds); the
interval has image sampling noise only, not seed noise (that is summary.csv's SD).
Per-image scores of a row come from (first that exists):
  1. its class file in the imported run (git or the staging mirror; import_run.locate), equal to the row's SHA-256;
  2. an INDEX.csv of any imported run (the score extraction of Kaggle-only class files; SubspaceAD's scores re-run):
     the scored file's SHA-256, which equals the row's file_sha256, -> an ids / scores / labels file; a re-run's file
     that is not byte-identical is matched by its setting instead;
  3. results/image_scores rows: the adapter regenerates its class files (no maps) and each must have the row's SHA;
  4. the enhancement's raw/ files: the runner's own class_rows regenerates the class files (masks not needed); a
     file must have the row's SHA-256 (settings whose maps were kept) or else match the row's setting by path.
Every row's scores, with the labels the evaluator used (canonical when the row says so), must give back the row's
I-AUROC to 1e-5, or the row is left out and counted (proof each score file is the one that was scored).
A pair is skipped (and listed with the reason) when either side lacks per-image scores or a canonical test set.
Why: a difference in RESULTS.md is reported as real only if its interval excludes 0 (AGENTS.md section 2, rule 6).
Every pair has its own random generator (the same seed), so datasets can run as separate processes with equal results:
Usage: PYTHONPATH=src python benchmark/bootstrap_run.py [--datasets mvtec,visa --out part1.csv]
       PYTHONPATH=src python benchmark/bootstrap_run.py --merge part1.csv part2.csv ...
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import sys
import tempfile
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmark")]
import bootstrap  # noqa: E402
import make_results as mr  # noqa: E402
from build_table import load_rows  # noqa: E402
from import_run import locate, staged_dir  # noqa: E402

from defectlens_bench.eval import compact  # noqa: E402
from defectlens_bench.eval.protocol import DATASETS, FEW_SHOT_DATASETS, norm_id  # noqa: E402
from defectlens_bench.eval.score import canonical_labels, load_testsets  # noqa: E402

RESULTS = ROOT / "benchmark" / "results"
FIELDS = ["regime", "shots", "dataset", "method_a", "method_b", "variant_a", "seeds_a", "variant_b", "seeds_b",
          "classes", "runs", "a", "b", "diff", "lo", "hi", "significant", "n_boot", "note"]


class Scores:
    """Per-image scores of result rows: get((source, variant, dataset, class, shots, seed)) -> (ids, scores, labels)."""

    def __init__(self, rows: list[dict]):
        self.rows = {(r["source"], r["variant"], r["dataset"], r["class"], str(r["shots"]), str(r["seed"])): r
                     for r in rows}
        self.testsets = load_testsets(ROOT / "benchmark" / "testsets")
        self.mismatch: list[tuple] = []  # rows whose per-image scores do not give back the row's I-AUROC
        self.extract = {}  # scored file's SHA-256 -> (run folder, scores file)
        self.by_setting = {}  # (source, variant, dataset, class, shots, seed) -> (run folder, scores file)
        for idx in sorted(RESULTS.glob("*/kaggle_v*/INDEX.csv")):  # score extraction; runs keeping all scores
            run = idx.parent
            with open(idx, newline="") as fh:
                reader = csv.DictReader(fh)
                if not {"sha256", "scores_file"} <= set(reader.fieldnames or ()):
                    continue  # another kind of index (the pixel-bootstrap draws of pixel_draws_kaggle), not scores
                for e in reader:
                    self.extract[e["sha256"]] = (run, e["scores_file"])
                    if e.get("variant"):
                        key = (e["source"], e["variant"], e["dataset"], e["class"], e["shots"], e["seed"])
                        self.by_setting[key] = (run, e["scores_file"])
        self._cache: dict[tuple, tuple | None] = {}
        self._enhance: dict[str, dict] = {}  # raw file -> regenerated class files' scores by SHA-256 and by path
        self._em = None
        self._saved: dict[str, tuple] | None = None

    def _saved_scores(self) -> dict[str, tuple]:
        """Rows of results/image_scores: the adapter regenerates its 1,368 small class files (no maps) in a temporary
        folder in a few seconds; they are kept in memory by SHA-256."""
        if self._saved is None:
            sys.path.insert(0, str(ROOT / "benchmark" / "adapters"))
            import image_scores

            with tempfile.TemporaryDirectory(prefix="bootstrap_saved_") as tmp:
                image_scores.main(Path(tmp))
                self._saved = {compact.sha256_of(f): read(f) for f in Path(tmp).rglob("*.npz")}
        return self._saved

    def get(self, key: tuple):
        if key not in self._cache:
            r = self.rows.get(key)
            self._cache[key] = None if r is None or r["testset"] != "canonical" else self._checked(r)
        return self._cache[key]

    def _checked(self, r: dict):
        """The row's scores with the labels the evaluator used (canonical ones when the row says so), kept only if
        they give back the row's own I-AUROC (6 decimals in per_class.csv): proof the file is the one scored."""
        got = self._scores(r)
        if got is None:
            return None
        ids, scores, own = got
        labels = own
        if r["label_source"].startswith("canonical"):
            labels = canonical_labels(ids, own, self.testsets.get((r["dataset"], r["class"])), r["dataset"])[0]
        want = float(r["I-AUROC"]) if r["I-AUROC"] not in ("", "nan") else math.nan
        if labels.any() and not labels.all() and not math.isnan(want):
            have = bootstrap.auroc(scores, labels)
            if abs(have - want) > 1e-5:
                self.mismatch.append((r["source"], r["variant"], r["dataset"], r["class"], r["shots"], r["seed"],
                                      round(have, 6), want))
                return None
        return ids, scores, labels

    def _scores(self, r: dict):
        runs = sorted(RESULTS.glob(f"{r['_run']}/kaggle_v*"))
        if r["source"] == "enhancements" and r["file"].startswith("raw/"):  # a raw file, never the scored class file
            raw = next((f for f in (locate(run, r["file"], staged_dir(run)) for run in runs) if f is not None), None)
            return self._enhancement(r, raw) if raw is not None else None
        # a row may name its file with the run's output folder in front ("adaptclip_gap/mvtec2ksdd_whole/..."),
        # which the import drops (import_run's prefix); both spellings are tried, the SHA-256 decides
        names = [r["file"]] + ([r["file"].split("/", 1)[1]] if "/" in r["file"] else []) if r["file"] else []
        for run in runs:
            for name in names:
                f = locate(run, name, staged_dir(run))
                if f is not None and f.suffix == ".npz" and compact.sha256_of(f) == r["file_sha256"]:
                    return read(f)
        if r["file"].startswith("(regenerated by"):
            return self._saved_scores().get(r["file_sha256"])
        hit = self.extract.get(r["file_sha256"])
        if hit is None:  # a re-run whose file is not byte-identical (GPU arithmetic): matched by setting, then
            # accepted only if it gives back the row's I-AUROC (_checked)
            hit = self.by_setting.get((r["source"], r["variant"], r["dataset"], r["class"], str(r["shots"]),
                                       str(r["seed"])))
        if hit is not None:
            f = locate(hit[0], hit[1], staged_dir(hit[0]))
            if f is not None:
                return read(f)
        return None

    def _enhancement(self, r: dict, raw: Path):
        """Scores of an enhancement row: the runner's own class_rows regenerates the class's files from its raw/ file
        in a temporary folder; each file's scores are kept by its SHA-256 and the folder is deleted at once (one class
        holds ~1 GB of 256 px maps; keeping them all filled the disk on 2026-12-14)."""
        if r["file"] not in self._enhance:
            if self._em is None:
                spec = importlib.util.spec_from_file_location("bench_enhance_main",
                                                              ROOT / "benchmark/kaggle/enhance/main.py")
                self._em = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(self._em)
            with np.load(raw, allow_pickle=False) as z:
                data = {k: z[k] for k in z.files}
            # the kept raw file holds maps for k = 0 and seed 10 only (maps_keys); class_rows wants one per setting:
            # the kept ones go back in place, the others are zeros, so only files of kept settings match their rows
            keys, kept = [str(k) for k in data["keys"]], [str(k) for k in data["maps_keys"]]
            full = np.zeros((len(keys), *data["maps"].shape[1:]), dtype=data["maps"].dtype)
            for j, k in enumerate(kept):
                full[keys.index(k)] = data["maps"][j]
            data["maps"] = full
            ds_c = Path(r["file"]).stem.split("__", 1)
            job = {"loader": r["dataset"], "cls": r["class"], "ds": ds_c[0], "c": ds_c[1],
                   "ids": [str(i) for i in data["ids"]], "labels": [int(x) for x in data["labels"]]}
            with tempfile.TemporaryDirectory(prefix="bootstrap_enhance_") as tmp:
                self._em.class_rows(data, job, None, None, Path(tmp))
                files = sorted(Path(tmp).rglob("*.npz"))
                self._enhance[r["file"]] = {
                    "sha": {compact.sha256_of(f): read(f) for f in files},
                    "path": {f.relative_to(tmp).as_posix(): read(f) for f in files}}
        got = self._enhance[r["file"]]
        if r["file_sha256"] in got["sha"]:  # settings whose maps were kept: the very file that was scored
            return got["sha"][r["file_sha256"]]
        # other seeds: their maps were not kept, so the regenerated file differs in its maps only; the scores are
        # matched by setting and accepted only if they give back the row's I-AUROC (_checked)
        ds, c = Path(r["file"]).stem.split("__", 1)
        return got["path"].get(f"{r['variant']}/{ds}/{r['shots']}shot_seed{r['seed']}/{c}.npz")


def read(f: Path) -> tuple:
    """(ids, scores float64, labels bool) of a class file or a score-extraction file."""
    with np.load(f, allow_pickle=False) as z:
        return z["ids"], z["scores"].astype(np.float64), z["labels"].astype(bool)


def column_rows(sm: dict, choosers: list, source: str, ds: str, shots: int, few_shot: bool) -> tuple | None:
    """(variant, seeds) of a RESULTS.md cell: the variant make_results shows (same pick: a few-shot cell needs all the
    standard seeds) and the seeds whose per-image scores are paired (few-shot: the standard seeds, whose mean the
    cell shows; else the cell's seed, or its lowest if a cell averages several: the CSV names it)."""
    hit = mr.pick(sm, source, choosers, ds, shots, mr.STANDARD_SEEDS if few_shot else None)
    if hit is None:
        return None
    rank, by_seed = hit
    return choosers[rank](ds), mr.STANDARD_SEEDS if few_shot else (sorted(by_seed)[0],)


def regime_list() -> list[tuple]:
    """(regime, columns, shots, few-shot?, datasets) in the order of BOOTSTRAP.csv."""
    return [("zero-shot", mr.ZERO_SHOT, 0, False, tuple(DATASETS)),
            *[("few-shot", mr.FEW_SHOT, k, True, FEW_SHOT_DATASETS) for k in mr.SHOTS],
            ("transductive", mr.TRANSDUCTIVE, 0, False, tuple(DATASETS))]


def merge(parts: list[Path], out: Path) -> None:
    """Join part files into BOOTSTRAP.csv's order; every dataset must come from exactly one part."""
    rows, seen = [], {}
    for p in parts:
        with open(p, newline="") as fh:
            for r in csv.DictReader(fh):
                if seen.setdefault(r["dataset"], p) != p:
                    raise SystemExit(f"{r['dataset']} is in {seen[r['dataset']]} and {p}")
                rows.append(r)
    order = {(reg, str(k), ds): i for i, (reg, k, ds) in enumerate(
        (reg, k, ds) for reg, _, k, _, dss in regime_list() for ds in dss)}
    if set(seen) != set(DATASETS):
        raise SystemExit(f"datasets missing from the parts: {sorted(set(DATASETS) - set(seen))}")
    rows.sort(key=lambda r: order[(r["regime"], r["shots"], r["dataset"])])  # stable: the pair order is kept
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows, {sum(not r['note'] for r in rows)} comparisons -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="", help="comma-separated; default all")
    ap.add_argument("--out", type=Path, default=ROOT / "benchmark" / "BOOTSTRAP.csv")
    ap.add_argument("--merge", type=Path, nargs="+", default=None)
    a_ = ap.parse_args()
    if a_.merge:
        return merge(a_.merge, a_.out)
    only = set(a_.datasets.split(",")) if a_.datasets else set(DATASETS)
    if not only <= set(DATASETS) or (only != set(DATASETS) and a_.out == ap.get_default("out")):
        raise SystemExit("unknown dataset, or a partial run without its own --out")
    rows = load_rows()
    sm = mr.seed_means(rows)
    scores = Scores(rows)
    out = []
    for regime, methods, shots, few_shot, datasets in regime_list():
        datasets = [d for d in datasets if d in only]
        for ds in datasets:
            resolved = {}
            for col, source, choosers in methods:
                hit = column_rows(sm, choosers, source, ds, shots, few_shot)
                if hit:
                    resolved[col] = (source, *hit)
            for (ca, (sa, va, ea)), (cb, (sb, vb, eb)) in combinations(resolved.items(), 2):
                base = {"regime": regime, "shots": shots, "dataset": ds, "method_a": ca, "method_b": cb,
                        "variant_a": va, "seeds_a": " ".join(ea), "variant_b": vb, "seeds_b": " ".join(eb)}
                a, b, missing = {}, {}, []
                for cls in DATASETS[ds].classes:
                    # runs are paired by position: the same standard seed on both sides (few-shot), else the one run
                    xa = [scores.get((sa, va, ds, cls, str(shots), str(e))) for e in ea]
                    xb = [scores.get((sb, vb, ds, cls, str(shots), str(e))) for e in eb]
                    if any(x is None for x in xa + xb):
                        missing.append(cls)
                        continue
                    a[cls], b[cls] = dict(enumerate(xa)), dict(enumerate(xb))
                if missing or not a:
                    out.append({**base, "note": f"no per-image scores or no canonical test set for {len(missing)} "
                                                f"class(es), e.g. {missing[:2]}"})
                    continue
                try:
                    res = bootstrap.paired_diff_runs(a, b, norm=lambda i, d=ds: norm_id(str(i), d))
                except ValueError as err:  # e.g. no class with both labels (pixel-only sets)
                    out.append({**base, "note": str(err)})
                    continue
                out.append({**base, **{k: res[k] for k in ("classes", "runs", "a", "b", "diff", "lo", "hi",
                                                           "significant", "n_boot")}, "note": ""})
                print(f"{regime:12} k={shots} {ds:13} {ca:28} vs {cb:28} {res['diff']:+.2f} "
                      f"[{res['lo']:+.2f}, {res['hi']:+.2f}]{' *' if res['significant'] else ''}", flush=True)
    with open(a_.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in out:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) and not math.isnan(v) else v) for k, v in r.items()})
    done = sum(1 for r in out if not r["note"])
    print(f"{done} comparisons, {len(out) - done} skipped -> {a_.out}")
    if scores.mismatch:  # such rows were left out of every pair (their pairs are in the skipped list)
        print(f"{len(scores.mismatch)} rows whose scores do not give back their I-AUROC, e.g. {scores.mismatch[:3]}")


if __name__ == "__main__":
    main()
