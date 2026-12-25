"""Write benchmark/RESULTS.md: the benchmark's comparison tables, generated from the scored rows (never edited by hand).

What: reads every results/*/per_class.csv (build_table.load_rows) and writes one table per regime and metric:
  Zero-shot     nothing from the target dataset is seen before scoring (models trained on another dataset or
                training-free); one value per dataset.
  Few-shot      k = 1, 2, 4 normal training images of the class as references, the standard draws only
                (benchmark/draws.csv, seeds 10, 20, 30; the 7 datasets with a training split); mean +- sample SD
                over the seeds.
  Transductive  the class's unlabelled test images are used (SubspaceAD's batch zero-shot fits its PCA on them; the
                enhancement's transductive rows take the most normal-looking ones as references).
Regimes are never mixed in one table: their numbers answer different questions.
Rules:
  - one model per column. The only per-dataset choice is the cross-dataset protocol: models trained on MVTec AD
    are tested on every other set, models trained on VisA on MVTec AD (AdaptCLIP's two variants; MRAD's checkpoints
    inside one variant);
  - a method's re-run with maps is preferred to its recorded image-only scores; a cell filled from the recorded run
    is marked † (same model and code; check_parity.py compares the two where both exist);
  - a cell whose test images or labels differ from the canonical test set is marked ‡ and left out of group means;
  - group rows: the mean over the group's datasets, given only when the method has a canonical value on every one
    of them (else "– (n/N)"); for few-shot, the group mean is taken per seed, then mean +- SD over the seeds;
    "Core without MVTec AD, VisA" leaves out the two datasets the add-on's settings were chosen on (EXP-S1);
  - I-AUROC tables (and the zero-shot / transductive P-AUROC tables, from BOOTSTRAP_PIXEL.csv): a row's best
    canonical cell is marked ◆ when benchmark/BOOTSTRAP.csv (bootstrap_run.py) shows
    it above every canonical cell of the other methods in the row with a paired 95 % interval excluding 0, and the
    bootstrap's own values are the cells' values (within 0.001). Columns of the same method (AnomalyVFM's two
    checkpoints, MRAD's heads, V1 with and without the add-on) do not block the mark: their differences are a
    separate question, answered in BOOTSTRAP.csv. ‡ cells (another test set) are not compared. No mark: not shown
    to differ, or a pair not computed.
All 14 metrics, every variant (also own draws and test-set references) and the test-set checks are in summary.csv
and STATUS.csv; this file shows the main metrics of the comparable rows.
Usage: PYTHONPATH=src python benchmark/make_results.py
"""

from __future__ import annotations

import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmark"))
from build_table import load_rows  # noqa: E402

from defectlens_bench.eval.metrics import EVALUATOR_VERSION, PIXEL_METRICS  # noqa: E402
from defectlens_bench.eval.protocol import DATASETS, FEW_SHOT_DATASETS  # noqa: E402

SHOTS = (1, 2, 4)
STANDARD_SEEDS = ("10", "20", "30")
METRICS = ("I-AUROC", "I-AP", "P-AUROC", "P-AP", "AUPRO@30")
INDUSTRIAL = tuple(d for d, s in DATASETS.items() if s.domain == "industrial")
MED_IMAGE = tuple(d for d, s in DATASETS.items() if s.domain == "medical" and s.has_normal_test)
MED_PIXEL = tuple(d for d, s in DATASETS.items() if s.domain == "medical" and s.has_masks)
# groups follow the protocol's flags: a medical set counts where its metric is defined (image labels / masks)
# Extended sets: scored like every other set here, but not the way papers score them (the caveat is shown with the
# set's name, marked §); the core groups leave them out, so the main comparison is free of every caveat.
EXTENDED = {"ksdd": "the 399 whole images (papers: 340 strips)", "dagm": "a team-made test split (not the paper's)",
            "liver_ct": "BMAD copy scored with masks and few-shot (MRAD's paper: image level only)",
            "kvasir": "AUPRO depends on the scoring resolution (README section 2)",
            "tn3k": "AUPRO depends on the scoring resolution (README section 2)"}
CORE_INDUSTRIAL = tuple(d for d in INDUSTRIAL if d not in EXTENDED)
CORE_FEW_SHOT = tuple(d for d in FEW_SHOT_DATASETS if d not in EXTENDED)
TUNED = ("mvtec", "visa")  # the add-on's settings were chosen on these two (EXP-S1, 2026-12-25)
UNTUNED = tuple(d for d in CORE_FEW_SHOT if d not in TUNED)
UNTUNED_NAME = f"Core without MVTec AD, VisA ({len(UNTUNED)})"
GROUPS = {f"Industrial, core ({len(CORE_INDUSTRIAL)})": CORE_INDUSTRIAL, UNTUNED_NAME: UNTUNED,
          f"Industrial ({len(INDUSTRIAL)})": INDUSTRIAL,
          f"Few-shot sets, core ({len(CORE_FEW_SHOT)})": CORE_FEW_SHOT,
          f"Few-shot sets ({len(FEW_SHOT_DATASETS)})": FEW_SHOT_DATASETS,
          f"Medical, image-level ({len(MED_IMAGE)})": MED_IMAGE, f"Medical, pixel-level ({len(MED_PIXEL)})": MED_PIXEL}


def cross(target_mvtec: str, elsewhere: str):
    """The cross-dataset protocol: one variant on MVTec AD (trained on VisA), the other on every other set."""
    return lambda ds: target_mvtec if ds == "mvtec" else elsewhere


def same(variant: str):
    return lambda ds: variant


# (column, source, [variant chooser, ...] in order of preference: re-run with maps first, recorded run second)
ZERO_SHOT = [
    ("AdaptCLIP", "adaptclip", [cross("retrain-b2-seed10-aux-visa", "retrain-b2-seed10-aux-mvtec")]),
    ("AnomalyVFM (released)", "anomalyvfm", [same("released-radio")]),
    ("AnomalyVFM (our retrain)", "anomalyvfm", [same("retrain-code-seed12")]),
    *[(f"MRAD-{h.upper()}", "mrad", [same(f"stage1-models-{h}-rerun"), same(f"stage1-models-{h}")])
      for h in ("tf", "ft", "clip")],
    *[(f"MRAD-{h.upper()}+", "mrad", [same(f"stage3-{h}-plus-rerun"), same(f"stage3-{h}-plus")])
      for h in ("ft", "clip")],
    ("V1", "enhancements", [same("V1-k0")]),
]
FEW_SHOT = [
    ("AdaptCLIP", "adaptclip", [cross("retrain-b2-seed10-aux-visa", "retrain-b2-seed10-aux-mvtec")]),
    ("SubspaceAD", "subspacead", [same("R-standard-draws-ownkey"), same("R-standard-draws")]),  # own key first
    ("V1", "enhancements", [same("V1-standard-draws")]),
    ("V1 + add-on", "enhancements", [same("V1+addon-standard-draws")]),
]
TRANSDUCTIVE = [
    ("SubspaceAD (batch)", "subspacead", [same("T-batch-zero-shot-rerun"), same("T-batch-zero-shot")]),
    ("V1 (8 test images)", "enhancements", [same("V1-transductive-k8")]),
    ("V1 + add-on (8 test images)", "enhancements", [same("V1+addon-transductive-k8")]),
]


def num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def seed_means(rows: list[dict]) -> dict[tuple, dict]:
    """(source, variant, dataset, shots, seed) -> {metric: mean over classes (NaN classes left out), "_canonical":
    every class on the canonical test set}. The first stage of score.aggregate."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["source"], r["variant"], r["dataset"], int(r["shots"]), str(r["seed"]))].append(r)
    out = {}
    for key, rs in groups.items():
        means = {}
        for m in METRICS:
            vals = [num(r[m]) for r in rs if not math.isnan(num(r[m]))]
            means[m] = sum(vals) / len(vals) if vals else math.nan
        means["_canonical"] = all(r["testset"] == "canonical" for r in rs)
        out[key] = means
    return out


def pick(sm: dict, source: str, choosers: list, ds: str, shots: int, seeds: tuple[str, ...] | None):
    """The first variant (in order of preference) with results for (dataset, shots): (rank, {seed: means}) or None.
    seeds: the seeds a few-shot cell needs (all of them; a partial set is not the standard draws)."""
    for rank, choose in enumerate(choosers):
        v = choose(ds)
        got = {k[4]: m for k, m in sm.items() if k[:4] == (source, v, ds, shots)}
        if seeds is not None:
            got = {s: m for s, m in got.items() if s in seeds}
            if set(got) != set(seeds):
                continue
        if got:
            return rank, got
    return None


def fmt(vals: list[float], spread: bool) -> str:
    if not vals or any(math.isnan(v) for v in vals):
        return "–"
    mean = sum(vals) / len(vals)
    return f"{mean:.2f} ± {statistics.stdev(vals):.2f}" if spread and len(vals) > 1 else f"{mean:.2f}"


def load_significance(path: Path = ROOT / "benchmark" / "BOOTSTRAP.csv") -> dict:
    """(regime, shots, dataset, column a, column b) -> (a, b, diff, significant) of BOOTSTRAP.csv's computed pairs."""
    out: dict = {}
    if not path.exists():
        return out
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if not r["note"]:
                out[(r["regime"], int(r["shots"]), r["dataset"], r["method_a"], r["method_b"])] = (
                    float(r["a"]), float(r["b"]), float(r["diff"]), r["significant"] == "True")
    return out


def best_mark(values: dict[str, float], sig: dict, regime: str, shots: int, ds: str,
              method: dict[str, str] | None = None) -> str | None:
    """The column to mark ◆ in one row (see the module docstring), or None. values: column -> the cell's value;
    method: column -> its method (source); columns of the best cell's own method do not block the mark."""
    method = method or {}
    best = max(values, key=lambda c: values[c]) if values else None
    own = {c for c in values if c in method and method[c] == method.get(best)}  # the best column's own method
    rivals = {c: v for c, v in values.items() if c != best and c not in own}
    if not rivals:
        return None
    for other, v in rivals.items():
        fwd, rev = sig.get((regime, shots, ds, best, other)), sig.get((regime, shots, ds, other, best))
        if fwd is None and rev is None:
            return None
        a, b, diff, significant = fwd if fwd is not None else (rev[1], rev[0], -rev[2], rev[3])
        if not significant or diff <= 0 or abs(a - values[best]) > 1e-3 or abs(b - v) > 1e-3:
            return None
    return best


def defines(metric: str, ds: str) -> bool:
    """Whether a dataset can have the metric at all: pixel metrics need masks, image metrics normal test images."""
    spec = DATASETS[ds]
    return spec.has_masks if metric in PIXEL_METRICS else spec.has_normal_test


def table(sm: dict, methods: list, metric: str, shots: int, seeds: tuple[str, ...] | None,
          datasets: tuple[str, ...], regime: str = "", sig: dict | None = None) -> list[str]:
    """One markdown table: dataset rows (+ group rows), one column per method. sig (I-AUROC tables): the
    computed bootstrap pairs (load_significance); regime: their regime name."""
    head = "| Dataset | " + " | ".join(c for c, _, _ in methods) + " |"
    lines = [head, "|---|" + "---|" * len(methods)]
    per_seed: dict[str, dict[str, dict[str, float]]] = {c: {} for c, _, _ in methods}  # canonical cells only
    for ds in datasets:
        cells, values = [], {}
        for col, source, choosers in methods:
            hit = pick(sm, source, choosers, ds, shots, seeds)
            if hit is None or all(math.isnan(m[metric]) for m in hit[1].values()):
                cells.append("–")
                continue
            rank, by_seed = hit
            canonical = all(m["_canonical"] for m in by_seed.values())
            text = fmt([m[metric] for m in by_seed.values()], seeds is not None)
            cells.append(text + ("†" if rank > 0 else "") + ("" if canonical else "‡"))
            if canonical and text != "–":
                per_seed[col][ds] = {s: m[metric] for s, m in by_seed.items()}
                values[col] = sum(per_seed[col][ds].values()) / len(by_seed)
        mark = best_mark(values, sig, regime, shots, ds, {c: src for c, src, _ in methods}) if sig else None
        if mark is not None:
            j = [c for c, _, _ in methods].index(mark)
            cells[j] += " ◆"
        name = DATASETS[ds].name + (" §" if ds in EXTENDED else "")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    shown: list[set] = []
    for g, members in GROUPS.items():
        if not set(members) <= set(datasets) or set(members) in shown:  # only whole groups, each set of sets once
            continue
        if g == UNTUNED_NAME and regime == "zero-shot":  # no add-on without references: nothing was chosen
            continue
        if not all(defines(metric, d) for d in members):  # a member can never have this metric: never complete
            continue
        shown.append(set(members))
        cells = []
        for col, _, _ in methods:
            have = [d for d in members if d in per_seed[col]]
            if len(have) < len(members):
                cells.append(f"– ({len(have)}/{len(members)})")
                continue
            seed_sets = [set(per_seed[col][d]) for d in members]
            common = sorted(set.intersection(*seed_sets))
            group = [sum(per_seed[col][d][s] for d in members) / len(members) for s in common]
            cells.append(fmt(group, seeds is not None))
        if any(not c.startswith("– (0/") for c in cells):
            lines.append(f"| **{g}** | " + " | ".join(cells) + " |")
    return lines


TRAINING_SEEDS = [  # (title, source, [(column, variant) per training seed]): models with several training seeds
    ("MRAD-FT+ (zero-shot; MRAD trained 3 seeds, its own evaluation used seed 111)", "mrad",
     [("seed 111", "stage3-ft-plus-rerun"), ("seed 222", "stage3-ft-plus-s222"), ("seed 333", "stage3-ft-plus-s333")]),
]


def seed_spread(sm: dict, metric: str) -> list[str]:
    """One table per model of TRAINING_SEEDS: its value per training seed and mean +- SD over them, per dataset."""
    out = []
    for title, source, cols in TRAINING_SEEDS:
        lines = [f"### {title}", "", "| Dataset | " + " | ".join(c for c, _ in cols) + " | mean ± SD |",
                 "|---|" + "---|" * (len(cols) + 1)]
        for ds in DATASETS:
            vals = []
            for _, variant in cols:
                hit = [m for k, m in sm.items() if k[:4] == (source, variant, ds, 0)]
                vals.append(hit[0][metric] if hit and hit[0]["_canonical"] else math.nan)
            if all(math.isnan(v) for v in vals):
                continue
            cells = [f"{v:.2f}" if not math.isnan(v) else "–" for v in vals]
            lines.append(f"| {DATASETS[ds].name} | " + " | ".join(cells) + f" | {fmt(vals, True)} |")
        if len(lines) > 4:
            out += lines + [""]
    return out


def render(rows: list[dict], significance: dict | None = None, pixel_significance: dict | None = None) -> str:
    sm = seed_means(rows)
    out = ["# Benchmark results (generated by benchmark/make_results.py; do not edit)", "",
           f"Evaluator {EVALUATOR_VERSION} (rows may carry older versions where scoring is unchanged; see "
           "summary.csv). Percent. Rules, regimes and markers: the docstring of make_results.py and "
           "benchmark/README.md. † recorded run (no re-run with maps); ‡ test set differs from the canonical one "
           "(not in group means); – no result or undefined; \"– (n/N)\" group incomplete. ◆ (I-AUROC tables; P-AUROC "
           "zero-shot and transductive tables, from BOOTSTRAP_PIXEL.csv) best "
           "canonical cell of its row and above every other method's canonical cell there, paired bootstrap 95 % "
           "interval excluding 0 (BOOTSTRAP.csv; image sampling noise only; variants of the same method and ‡ cells "
           "do not block it). § extended set: scored "
           "like every other set here, but not the way papers score it; the core groups leave these out:", "",
           *[f"- {DATASETS[d].name}: {why}" for d, why in EXTENDED.items()], ""]
    all_ds = tuple(DATASETS)
    for metric in METRICS:
        sig = significance if metric == "I-AUROC" else (pixel_significance if metric == "P-AUROC" else None)
        out += [f"## {metric}", "", "### Zero-shot", ""]
        out += table(sm, ZERO_SHOT, metric, 0, None, all_ds, "zero-shot", sig) + [""]
        for k in SHOTS:
            out += [f"### Few-shot, k = {k} (standard draws, mean ± SD over seeds {', '.join(STANDARD_SEEDS)})", ""]
            out += table(sm, FEW_SHOT, metric, k, STANDARD_SEEDS, FEW_SHOT_DATASETS, "few-shot", sig) + [""]
        out += ["### Transductive (unlabelled test images used)", ""]
        out += table(sm, TRANSDUCTIVE, metric, 0, None, all_ds, "transductive", sig) + [""]
        if metric in ("I-AUROC", "P-AUROC", "AUPRO@30"):  # training-seed spread, where a model has several seeds
            out += seed_spread(sm, metric)
    return "\n".join(out)


def main() -> None:
    text = render(load_rows(), load_significance(), load_significance(ROOT / "benchmark" / "BOOTSTRAP_PIXEL.csv"))
    (ROOT / "benchmark/RESULTS.md").write_text(text)
    print(f"benchmark/RESULTS.md: {len(text.splitlines())} lines")


if __name__ == "__main__":
    main()
