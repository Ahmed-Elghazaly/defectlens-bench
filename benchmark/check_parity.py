"""Compare the benchmark's re-runs with the numbers the methods recorded earlier (parity report).

What: writes benchmark/PARITY.csv, one row per (source, re-run variant, dataset):
  - re-runs named "<variant>-rerun" (MRAD's stage-1 / stage-3 models, SubspaceAD batch zero-shot) against the scores
    recorded by the methods' own earlier runs, re-scored by the same evaluator (results/image_scores, variant
    without "-rerun"): matched per class; the row gives the classes compared, how many have the same test images
    (ids_sha256), the mean and the largest |difference| of I-AUROC and the largest |difference| over every image
    metric (re-run minus recorded, in points);
  - settings re-run with maps under the same variant name (AdaptCLIP's seeds 20 / 30 in results/p7_maps) against
    the recorded image scores they superseded (results/image_scores/superseded.csv, same evaluator), per class;
  - MRAD's re-run rows (benchmark evaluator: 256 px maps, canonical masks) against the per-class values of MRAD's own
    evaluator in the recorded runs (metrics_14_<head>.json: 518 px maps, MRAD's own masks; same checkpoints, SHA-256
    pinned in kaggle/mrad/main.py): all 14 metrics. Image metrics should agree to GPU precision; pixel metrics
    differ by the map resolution and mask copy, so their mean differences are reported (a map-order bug would show
    as a collapse, not a small shift). MRAD's own metric files written inside the re-run are not used: the runner
    gives MRAD's loader no mask paths (the benchmark scores pixels on the canonical masks), so its own pixel values
    there are computed on empty masks;
  - the re-scoring of AnomalyVFM's and AdaptCLIP's saved outputs against the per-class metrics their own evaluators
    recorded in the same runs (image metrics should agree; pixel metrics differ by map size);
  - runs imported only for their per-image scores (INDEX.csv beside their own per_class.csv: SubspaceAD's scores
    re-run) against the benchmark rows of the same setting, every metric, with the count of byte-identical files;
  - the enhancement re-run against its recorded runs: V1 at k = 0 per class against V1 run v3's own
    metrics_image.csv (k = 0; VisA and MPDD; I-AUROC, I-AP, I-F1max; EXP-V1d's "rawhead" rows are a W1 variant, not
    this model), and the transductive rows (k = 8) per dataset against EXP-V1j's decision.json (V1 alone: v1_zt;
    with the add-on: the primary signal at the weight of that run, so the rows as the run wrote them: as_run).
Why: a re-run replaces a recorded number only if it reproduces it. GPU kernels are not bit-exact, so small
differences are expected; they are reported, never hidden. Different test images (ids differ) explain larger ones.
Usage: PYTHONPATH=src python benchmark/check_parity.py
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmark"))
from build_table import load_rows  # noqa: E402

from defectlens_bench.eval.metrics import IMAGE_METRICS, PIXEL_METRICS, TEAM_NAMES  # noqa: E402
from defectlens_bench.eval.protocol import DATASET_ALIASES, canonical  # noqa: E402
from defectlens_bench.eval.score import write_csv  # noqa: E402

SUPERSEDED = ROOT / "benchmark/results/image_scores/superseded.csv"  # score_image_scores.py
ENH = ROOT / "enhancements/outputs/enhance"
V1_IMAGE = ENH / "v1/full-v3/v1/metrics_image.csv"  # V1 run v3 itself (k = 0 measured on VisA and MPDD)
V1J = ENH / "v1j/decision.json"  # EXP-V1j (transductive V1 and add-on, per dataset and k)
V1_METRICS = ("I-AUROC", "I-AP", "I-F1max")
MRAD_RESULTS = ROOT / "methods/mrad/results"
MRAD_OWN = {  # MRAD's own evaluator, recorded runs (per class, 14 metrics)
    "stage1-models-{h}-rerun": MRAD_RESULTS / "2_benchmark_18datasets/eval_all_heads_consolidated/datasets",
    "stage3-{h}-plus-rerun": MRAD_RESULTS / "3_improvements/final_eval/datasets"}
FIELDS = ["source", "rerun_variant", "reference", "dataset", "classes_compared", "same_test_images", "rerun_only",
          "reference_only", "mean_diff_I-AUROC", "max_abs_diff_I-AUROC", "max_abs_diff_image", "mean_diff_P-AUROC",
          "mean_diff_AUPRO@30", "max_abs_diff_pixel", "metrics_compared"]


def num(x) -> float:
    """A metric value: CSV text, a number, or MRAD's 'n/a (...)' text (undefined) -> float or NaN."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def worst(diffs: list[float]) -> float:
    """Largest |difference|; NaN if any difference is NaN (a value against a missing one is never agreement; Python's
    max() would silently drop a NaN depending on its position)."""
    if not diffs or any(math.isnan(d) for d in diffs):
        return math.nan
    return max(abs(d) for d in diffs)


def compare(source: str, variant: str, ref_name: str, dataset: str, pairs: list[tuple[dict, dict]],
            metrics: tuple[str, ...], rerun_only: int, ref_only: int, same: int | str) -> dict:
    """One report row from matched (re-run row, reference row) pairs of one dataset, over the given metrics (re-run
    minus reference, points). A metric undefined on both sides (NaN-NaN) is skipped; on one side only, it makes the
    row's largest difference NaN (see worst)."""
    def diffs(ms) -> list[float]:
        return [num(a[m]) - num(b[m]) for a, b in pairs for m in ms if m in metrics
                and not (math.isnan(num(a[m])) and math.isnan(num(b[m])))]

    def mean(ds: list[float]) -> float:
        return sum(ds) / len(ds) if ds else math.nan

    return {"source": source, "rerun_variant": variant, "reference": ref_name, "dataset": dataset,
            "classes_compared": len(pairs), "same_test_images": same, "rerun_only": rerun_only,
            "reference_only": ref_only, "mean_diff_I-AUROC": mean(diffs(("I-AUROC",))),
            "max_abs_diff_I-AUROC": worst(diffs(("I-AUROC",))), "max_abs_diff_image": worst(diffs(IMAGE_METRICS)),
            "mean_diff_P-AUROC": mean(diffs(("P-AUROC",))), "mean_diff_AUPRO@30": mean(diffs(("AUPRO@30",))),
            "max_abs_diff_pixel": worst(diffs(PIXEL_METRICS)), "metrics_compared": " ".join(metrics)}


def rerun_vs_recorded(rows: list[dict]) -> list[dict]:
    """Rows of every '<variant>-rerun' against '<variant>' of the same source, per dataset (classes matched)."""
    key = lambda r: (r["source"], r["variant"], r["dataset"], r["class"], r["shots"], r["seed"])  # noqa: E731
    index = {key(r): r for r in rows}
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r["variant"].endswith("-rerun"):
            groups[(r["source"], r["variant"], r["dataset"])].append(r)
    out = []
    for (src, var, ds), rerun in sorted(groups.items()):
        ref_var = var.removesuffix("-rerun")
        ref_rows = [r for r in rows if (r["source"], r["variant"], r["dataset"]) == (src, ref_var, ds)]
        pairs = [(r, index[(src, ref_var, *key(r)[2:])]) for r in rerun if (src, ref_var, *key(r)[2:]) in index]
        same = sum(a["ids_sha256"] == b["ids_sha256"] for a, b in pairs)
        out.append(compare(src, var, f"{src} {ref_var} (recorded scores, same evaluator)", ds, pairs, IMAGE_METRICS,
                           len(rerun) - len(pairs), len(ref_rows) - len(pairs), same))
    return out


def superseded_parity(rows: list[dict], superseded: Path = SUPERSEDED) -> list[dict]:
    """Rows that replaced recorded image-only rows of the same setting, against those recorded rows, per dataset."""
    if not superseded.exists():
        return []
    with open(superseded, newline="") as fh:
        old = list(csv.DictReader(fh))
    key = lambda r: (r["source"], r["variant"], r["dataset"], r["class"], str(r["shots"]), str(r["seed"]))  # noqa: E731
    index = {key(r): r for r in rows}
    groups: dict[tuple, list[tuple[dict | None, dict]]] = defaultdict(list)
    for r in old:
        groups[(r["source"], r["variant"], r["dataset"])].append((index.get(key(r)), r))
    out = []
    for (src, var, ds), pairs in sorted(groups.items()):
        matched = [(a, b) for a, b in pairs if a is not None]
        runs = ", ".join(sorted({f"results/{a['_run']}" for a, _ in matched})) or "nothing (no row replaces them)"
        out.append(compare(src, var, f"recorded image scores superseded by {runs} (same evaluator)", ds, matched,
                           IMAGE_METRICS, 0, len(pairs) - len(matched),
                           sum(a["ids_sha256"] == b["ids_sha256"] for a, b in matched)))
    return out


def mrad_own_parity(rows: list[dict], recorded: dict[str, Path] = MRAD_OWN) -> list[dict]:
    """MRAD's re-run rows against MRAD's own evaluator in the recorded runs, per class, all 14 metrics (module doc)."""
    ours = {(r["variant"], r["dataset"], r["class"]): r for r in rows if r["source"] == "mrad"}
    out = []
    for pattern, folder in recorded.items():
        for f in sorted(folder.glob("*/metrics_14_mrad_*.json")):
            variant = pattern.format(h=f.stem.removeprefix("metrics_14_mrad_"))
            ds = DATASET_ALIASES.get(f.parent.name, f.parent.name)  # MRAD's folder names (sdd = KSDD)
            mine = {c: r for (v, d, c), r in ours.items() if (v, d) == (variant, ds)}
            if not mine:
                continue
            ref = {canonical(ds, c)[1]: {m: vals[TEAM_NAMES[m]] for m in TEAM_NAMES}
                   for c, vals in json.loads(f.read_text())["per_category"].items()}
            pairs = [(mine[c], ref[c]) for c in sorted(mine) if c in ref]
            out.append(compare("mrad", variant, "MRAD's own evaluator, recorded run (518 px, MRAD's masks)", ds, pairs,
                               IMAGE_METRICS + PIXEL_METRICS, len(mine) - len(pairs), len(ref) - len(pairs),
                               "not recorded"))
    return out


def enhancement_parity(rows: list[dict], v1_image: Path = V1_IMAGE, v1j: Path = V1J) -> list[dict]:
    """V1-k0 per class against V1 run v3's k = 0 rows; transductive k = 8 per dataset against EXP-V1j's decision."""
    out = []
    k0 = {(r["dataset"], r["class"]): r for r in rows if (r["source"], r["variant"]) == ("enhancements", "V1-k0")}
    if k0 and v1_image.exists():
        ref: dict[str, dict] = defaultdict(dict)
        with open(v1_image, newline="") as fh:
            for r in csv.DictReader(fh):
                if r["k"] == "0":
                    ds, c = canonical(r["dataset"], r["class"])
                    ref[ds][c] = r
        for ds in sorted({d for d, _ in k0} | set(ref)):
            mine = {c: r for (d, c), r in k0.items() if d == ds}
            pairs = [(mine[c], ref[ds][c]) for c in sorted(mine) if c in ref[ds]]
            if pairs:  # datasets V1 run v3 did not measure have no reference
                out.append(compare("enhancements", "V1-k0", "V1 run v3 metrics_image.csv (k = 0)", ds, pairs,
                                   V1_METRICS, len(mine) - len(pairs), len(ref[ds]) - len(pairs), "not recorded"))
    if v1j.exists():
        dec = json.loads(v1j.read_text())
        refs = {"V1-transductive-k8": ("EXP-V1j decision.json v1_zt (k = 8)", dec["v1_zt"]["datasets"]),
                "V1+addon-transductive-k8": (f"EXP-V1j decision.json {dec['primary']} (k = 8)",
                                             dec["signals"][dec["primary"]]["datasets"])}
        for var, (name, by_ds) in refs.items():
            for ds_name, by_k in sorted(by_ds.items()):
                ds = DATASET_ALIASES.get(ds_name, ds_name)
                mine = [r for r in rows if (r["source"], r["variant"], r["dataset"]) == ("enhancements", var, ds)]
                if not mine:
                    continue
                vals = [num(r["I-AUROC"]) for r in mine]
                diff = sum(vals) / len(vals) - float(by_k["8"])
                out.append({"source": "enhancements", "rerun_variant": var, "reference": name, "dataset": ds,
                            "classes_compared": len(mine), "same_test_images": "not recorded", "rerun_only": 0,
                            "reference_only": 0, "mean_diff_I-AUROC": diff, "max_abs_diff_I-AUROC": abs(diff),
                            "max_abs_diff_image": abs(diff), "mean_diff_P-AUROC": math.nan,
                            "mean_diff_AUPRO@30": math.nan, "max_abs_diff_pixel": math.nan,
                            "metrics_compared": "I-AUROC (dataset mean)"})
    return out


def as_run(rows: list[dict], results: Path = ROOT / "benchmark/results") -> list[dict]:
    """rows with the add-on rows as the runs wrote them (results/enhance*/kaggle_v*/per_class.csv). The benchmark's
    add-on rows were recomputed with the settings of EXP-S1 (reapply_addon.py); EXP-V1j's reference has the old ones."""
    out = [r for r in rows if not r["variant"].startswith("V1+addon")]
    for f in sorted(results.glob("enhance*/kaggle_v*/per_class.csv")):
        with open(f, newline="") as fh:
            out += [r for r in csv.DictReader(fh) if r["variant"].startswith("V1+addon")]
    return out


def scores_rerun_parity(rows: list[dict], results: Path = ROOT / "benchmark/results") -> list[dict]:
    """Runs imported only for their per-image scores (an INDEX.csv next to their own per_class.csv, e.g. SubspaceAD's
    scores re-run) against the benchmark rows of the same setting: every metric, per dataset. The reference text
    counts the class files that are byte-identical (same file_sha256): with identical files the scores are exactly
    the ones scored before."""
    key = lambda r: (r["source"], r["variant"], r["dataset"], r["class"], str(r["shots"]), str(r["seed"]))  # noqa: E731
    index = {key(r): r for r in rows}
    out = []
    for idx in sorted(results.glob("*/kaggle_v*/INDEX.csv")):
        own = idx.parent / "per_class.csv"
        if not own.exists():  # the score extraction: no rows of its own
            continue
        with open(own, newline="") as fh:
            rerun = list(csv.DictReader(fh))
        groups: dict[tuple, list[dict]] = defaultdict(list)
        for r in rerun:
            groups[(r["source"], r["variant"], r["dataset"])].append(r)
        for (src, var, ds), rs in sorted(groups.items()):
            pairs = [(r, index[key(r)]) for r in rs if key(r) in index]
            same_file = sum(a["file_sha256"] == b["file_sha256"] for a, b in pairs)
            out.append(compare(src, f"{var} ({idx.parent.parent.name})",
                               f"{src} {var} benchmark rows ({same_file} of {len(pairs)} class files byte-identical)",
                               ds, pairs, (*IMAGE_METRICS, *PIXEL_METRICS), len(rs) - len(pairs), 0,
                               sum(a["ids_sha256"] == b["ids_sha256"] for a, b in pairs)))
    return out


AVFM_RECORDED = ROOT / "methods/anomalyvfm/outputs/P7-gpu8/v1"  # results.csv per model: per class, fractions
AVFM_DIRS = {"released-radio": "released", "retrain-code-seed12": "code"}
AVFM_COLS = {"AUROC-IMG": "I-AUROC", "AP-IMG": "I-AP", "F1-IMG": "I-F1max", "AUROC-PIXEL": "P-AUROC",
             "AP-PIXEL": "P-AP", "F1-PIXEL": "P-F1max", "AUPRO-0.3": "AUPRO@30"}
AC_RECORDED = ROOT / "methods/adaptclip/outputs/gpu9-v2/P7"  # <aux>2<target>/<k>shot_seed<s>/*_metrics_full.csv
SUMMARY_NAMES = {"avg", "average", "mean"}  # the methods' own summary rows, not classes
# percent; AdaptCLIP's own "I-AP" / "P-AP" are trapezoid areas under its precision-recall curve (= the I-AUPR-trapz
# column of its fullmetrics.csv, e.g. MPDD connector 1-shot seed 30: 71.71), not average precision (75.22, equal to
# the benchmark's I-AP and to its fullmetrics' AP): another quantity, so not compared
AC_COLS = ("I-AUROC", "I-F1max", "P-AUROC", "P-F1max")
AC_FULL_COLS = ("I-AUROC", "I-AP", "I-F1max", "I-TPR@1%FPR", "I-TPR@5%FPR", "P-AUROC", "P-AP", "P-F1max", "AUPRO@30",
                "AUPRO@5")  # fractions; its I-AUPR-trapz / P-AUPR-trapz use another curve convention: not compared


def recorded_metrics_parity(rows: list[dict], avfm: Path = AVFM_RECORDED, ac: Path = AC_RECORDED) -> list[dict]:
    """The benchmark's re-scoring of AnomalyVFM's and AdaptCLIP's saved outputs (results/p7_maps, image_scores)
    against the per-class metrics each method's own evaluator recorded in the same runs, per dataset. Image metrics
    should agree; pixel metrics differ by the map size (the benchmark scores at 256 px, AnomalyVFM recorded at 518 px
    and AdaptCLIP at 96 px) and the mask copy, so their mean differences are what the row shows."""
    key = lambda r: (r["source"], r["variant"], r["dataset"], r["class"], str(r["shots"]), str(r["seed"]))  # noqa: E731
    index = {key(r): r for r in rows}
    refs: dict[tuple, list[tuple[dict | None, dict]]] = defaultdict(list)
    for variant, folder in AVFM_DIRS.items():
        f = avfm / folder / "results.csv"
        if not f.exists():
            continue
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                if r["Category"].lower() in SUMMARY_NAMES:
                    continue
                ds, c = canonical(r["Dataset"], r["Category"])
                ref = {AVFM_COLS[k]: 100 * num(v) for k, v in r.items() if k in AVFM_COLS}
                refs[("anomalyvfm", variant, ds)].append((index.get(("anomalyvfm", variant, ds, c, "0", "0")), ref))
    for f in sorted(ac.glob("*2*/*shot_seed*/*_test_metrics_full.csv")):
        aux, target = f.parent.parent.name.split("2", 1)
        k, seed = f.parent.name.split("shot_seed")
        ds = DATASET_ALIASES.get(target.lower(), target.lower())
        variant = f"retrain-b2-seed10-aux-{aux}" + ("-340strips" if ds == "ksdd" else "")  # its KSDD: the strips
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                if r["Name"].lower() in SUMMARY_NAMES:
                    continue
                ds_c, c = canonical(target, r["Name"])
                ref = {m: num(r[m]) for m in AC_COLS if m in r}
                refs[("adaptclip", variant, ds_c)].append((index.get(("adaptclip", variant, ds_c, c, k, seed)), ref))
    for f in sorted(ac.glob("*2*/*shot_seed*/*_test_fullmetrics.csv")):  # the repro's full-metric evaluator, every run
        aux, target = f.parent.parent.name.split("2", 1)
        k, seed = f.parent.name.split("shot_seed")
        ds = DATASET_ALIASES.get(target.lower(), target.lower())
        variant = f"retrain-b2-seed10-aux-{aux}" + ("-340strips" if ds == "ksdd" else "")
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                if r["Name"].lower() in SUMMARY_NAMES:
                    continue
                ds_c, c = canonical(target, r["Name"])
                ref = {m: 100 * num(r[m]) for m in AC_FULL_COLS if m in r}
                row = index.get(("adaptclip", variant, ds_c, c, k, seed))
                refs[("adaptclip-full", variant, ds_c)].append((row, ref))
    names = {"anomalyvfm": "AnomalyVFM's own evaluator (results.csv, 518 px)",
             "adaptclip": "AdaptCLIP's own evaluator (metrics_full.csv, 96 px)",
             "adaptclip-full": "AdaptCLIP repro's full-metric evaluator (fullmetrics.csv, 96 px)"}
    out = []
    for (src, var, ds), pairs in sorted(refs.items()):
        matched = [(a, b) for a, b in pairs if a is not None]
        metrics = tuple(sorted({m for _, b in matched for m in b}))
        name = names[src]
        src = src.split("-")[0]
        out.append(compare(src, var, f"{name}, same saved outputs", ds, matched, metrics, 0,
                           len(pairs) - len(matched), "not recorded"))
    return out


def main() -> None:
    rows = load_rows()
    report = (rerun_vs_recorded(rows) + superseded_parity(rows) + mrad_own_parity(rows)
              + enhancement_parity(as_run(rows)) + scores_rerun_parity(rows) + recorded_metrics_parity(rows))
    write_csv(ROOT / "benchmark/PARITY.csv", report, FIELDS)
    for r in report:
        print(f"{r['source']:12} {r['rerun_variant']:28} {r['dataset']:14} n={r['classes_compared']:>3} "
              f"same ids={r['same_test_images']!s:>12}  mean dAUROC={r['mean_diff_I-AUROC']:+.4f}  "
              f"max |d| image={r['max_abs_diff_image']:.4f} pixel={r['max_abs_diff_pixel']:.4f}")


if __name__ == "__main__":
    main()
