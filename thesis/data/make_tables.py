"""Write the thesis tables (LaTeX) from the repository's result files; no number in a table is typed by hand.

Why: the thesis must show exactly the numbers of benchmark/RESULTS.md and the method folders. This script reuses
benchmark/make_results.py (the same cell values, the same ◆ significance rule and the same group rows) and only
changes the presentation: LaTeX instead of markdown, thesis names for our model, and the owner's column choices
(2026-12-15: MRAD's FT+ / CLIP+ left out of the thesis; AnomalyVFM's own retrain only in the appendix).
Outputs (thesis/tables/, all generated; the chapters \\input them inside their own table environments):
  bench_<metric>_<regime>[_k<k>].tex  one tabular per metric and regime (main text and appendix use the same files)
  appendix_tables.tex                 Appendix A: every metric of RESULTS.md, every regime, with captions
  datasets.tex                        the 18 test sets (ledgers/DATASETS.csv + the protocol's flags)
  repro_<method>.tex                  reproduction vs paper, from each method README's section 3 table (as recorded)
  experiments.tex                     the enhancement experiments shown (EXPERIMENTS; numbers checked against
                                      enhancements/README.md)
  bootstrap_counts.tex                how many paired I-AUROC differences were computed and significant
  ablation.tex, ablation_maps.tex     one design choice changed at a time (benchmark/ABLATION.csv, ABLATION_MAPS.csv)
  seeds.tex, seeds_sets.tex           our model trained with three seeds (benchmark/SEEDS.csv)
  perclass_<mvtec|visa>.tex           image AUROC of every class at k = 0, 1, 4
  cost.tex                            time, memory and parameters at test time (benchmark/SPEED.csv)
  contamination.tex                   defective photos among the transductive references (benchmark/CONTAMINATION.csv)
Usage (repo root): PYTHONPATH=src uv run --no-project --python 3.12 --with numpy --with scipy --with scikit-learn
  python thesis/data/make_tables.py
"""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmark"))
import make_results as mr  # noqa: E402  (also puts src/ on the path)

OUT = ROOT / "thesis" / "tables"
MODEL = "AnomalyVFM-Ref"  # owner 2026-12-15: the thesis name of the repository's "V1"
# benchmark column -> thesis header (\\makecell lines); the column names stay the benchmark's for the ◆ rule
HEAD = {"AdaptCLIP": "AdaptCLIP", "AnomalyVFM (released)": "AnomalyVFM",
        "AnomalyVFM (our retrain)": "\\makecell{AnomalyVFM\\\\(our retrain)}", "MRAD-TF": "MRAD-TF",
        "MRAD-FT": "MRAD-FT", "MRAD-CLIP": "MRAD-CLIP", "SubspaceAD": "SubspaceAD",
        "SubspaceAD (batch)": "\\makecell{SubspaceAD\\\\(batch)}", "V1": "\\makecell{AnomalyVFM-\\\\Ref}",
        "V1 + add-on": "\\makecell{AnomalyVFM-\\\\Ref + add-on}",
        "V1 (8 test images)": "\\makecell{AnomalyVFM-\\\\Ref}",
        "V1 + add-on (8 test images)": "\\makecell{AnomalyVFM-\\\\Ref + add-on}"}
DROP = {"MRAD-FT+", "MRAD-CLIP+"}  # owner 2026-12-15: left out of the thesis
MAIN_DROP = DROP | {"AnomalyVFM (our retrain)"}  # main-text zero-shot tables


def cols(methods: list, drop: set[str]) -> list:
    return [m for m in methods if m[0] not in drop]


def latex_cell(text: str) -> str:
    """One RESULTS.md cell in LaTeX: ± spread small, markers as symbols, dashes as en dashes."""
    t = text.strip()
    t = re.sub(r"^\*\*(.*)\*\*$", r"\1", t)
    best = " ◆" in t
    t = t.replace(" ◆", "")
    t = t.replace("†", "$^\\dagger$").replace("‡", "$^\\ddagger$").replace("–", "--")
    t = re.sub(r"(\d+\.\d+) ± (\d+\.\d+)", r"\1{\\,\\scriptsize$\\pm$\\,\2}", t)
    return t + ("\\,\\best" if best else "")


def value(text: str) -> float:
    """The mean of a cell, for bolding the row's highest canonical value (NaN for –, ‡ and group gaps)."""
    if "‡" in text:
        return math.nan
    m = re.match(r"\s*(?:\*\*)?(\d+\.\d+)", text)
    return float(m.group(1)) if m else math.nan


def to_latex(lines: list[str], methods: list, name_col: str = "Dataset") -> str:
    """mr.table's markdown lines -> a LaTeX tabular. Rows whose cells are all empty (a metric the dataset cannot
    have, e.g. image AUROC on a set without normal test images) are dropped; the row's highest canonical value is
    bold (ties: every one); group rows follow a rule."""
    heads = [HEAD.get(c, c) for c, _, _ in methods]
    body, group_started = [], False
    for line in lines[2:]:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        name, vals = cells[0], cells[1:]
        if all(v.strip() == "–" for v in vals):
            continue
        is_group = name.startswith("**")
        if is_group and not group_started:
            body.append("\\midrule")
            group_started = True
        nums = [value(v) for v in vals]
        top = max((n for n in nums if not math.isnan(n)), default=math.nan)
        out = []
        for v, n in zip(vals, nums, strict=True):
            c = latex_cell(v)
            if not math.isnan(n) and f"{n:.2f}" == f"{top:.2f}" and sum(not math.isnan(x) for x in nums) > 1:
                c = re.sub(r"^(\d+\.\d+)", r"\\textbf{\1}", c)
            out.append(c)
        label = name.strip("*").replace(" §", "\\,\\S")
        body.append((f"\\textit{{{label}}}" if is_group else label) + " & " + " & ".join(out) + " \\\\")
    spec = "l" + "r" * len(methods)
    return "\n".join([f"\\begin{{tabular}}{{{spec}}}", "\\toprule", f"{name_col} & " + " & ".join(heads) + " \\\\",
                      "\\midrule", *body, "\\bottomrule", "\\end{tabular}", ""])


def bench_tables(sm: dict, sig: dict, psig: dict) -> list[tuple[str, str, str]]:
    """Write every bench_* tabular; return (file stem, metric, regime label) for the appendix."""
    made = []
    all_ds = tuple(mr.DATASETS)
    for metric in mr.METRICS:
        s = sig if metric == "I-AUROC" else (psig if metric == "P-AUROC" else None)
        slug = metric.lower().replace("@", "").replace("-", "")
        jobs = [("zeroshot", "zero-shot", 0, None, all_ds, cols(mr.ZERO_SHOT, DROP), "Zero-shot"),
                *[(f"fewshot_k{k}", "few-shot", k, mr.STANDARD_SEEDS, mr.FEW_SHOT_DATASETS, mr.FEW_SHOT,
                   f"Few-shot, $k = {k}$ (mean {{\\scriptsize$\\pm$}} SD over the draw seeds 10, 20, 30)")
                  for k in mr.SHOTS],
                ("transductive", "transductive", 0, None, all_ds, mr.TRANSDUCTIVE, "Transductive")]
        for tag, regime, k, seeds, dss, methods, label in jobs:
            lines = mr.table(sm, methods, metric, k, seeds, dss, regime, s)
            stem = f"bench_{slug}_{tag}"
            (OUT / f"{stem}.tex").write_text(to_latex(lines, methods))
            made.append((stem, metric, label))
        if metric in ("I-AUROC", "P-AUROC"):  # main-text zero-shot tables without the retrain column
            methods = cols(mr.ZERO_SHOT, MAIN_DROP)
            lines = mr.table(sm, methods, metric, 0, None, all_ds, "zero-shot", s)
            (OUT / f"bench_{slug}_zeroshot_main.tex").write_text(to_latex(lines, methods))
    return made


def appendix(made: list[tuple[str, str, str]]) -> None:
    out = ["% generated by thesis/data/make_tables.py; do not edit"]
    current = None
    for stem, metric, label in made:
        if metric != current:
            out += [f"\\section{{{metric}}}", f"\\label{{app:{stem.split('_')[1]}}}"]
            current = metric
        short = (label[0].lower() + label[1:]).split(" (mean")[0]  # list-of-tables entry
        sig = (" \\best: significantly above every other method in its row (paired bootstrap, 95\\,\\%)."
               if metric == "I-AUROC" or (metric == "P-AUROC" and "fewshot" not in stem) else "")
        out += ["\\begin{table}[H]", "\\centering", "\\footnotesize",
                f"\\caption[{metric}, {short}]{{{metric} (\\%), {label[0].lower() + label[1:]}. Bold: highest value of "
                f"the row.{sig}}}",
                f"\\label{{tab:app_{stem}}}",
                # zero-shot tables have 8 model columns: scaled to the text width
                f"\\resizebox{{\\textwidth}}{{!}}{{\\input{{tables/{stem}}}}}" if "zeroshot" in stem
                else f"\\input{{tables/{stem}}}", "\\end{table}", ""]
    (OUT / "appendix_tables.tex").write_text("\n".join(out))


def datasets() -> None:
    with open(ROOT / "ledgers" / "DATASETS.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = ["\\begin{tabular}{llrrrcc}", "\\toprule",
           "Dataset & What is inspected & Classes & Normal & Defective & Masks & \\makecell{Normal training\\\\"
           "images (few-shot)} \\\\", "\\midrule"]
    for domain in ("industrial", "medical"):
        out.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{domain.capitalize()}}}}} \\\\")
        for r in rows:
            if not r["domain"].startswith(domain):
                continue
            spec = mr.DATASETS[r["dataset"]]
            what = re.sub(r"^[a-z/]+ \((.*)\)$", r"\1", r["domain"])
            name = spec.name
            out.append(f"{name} & {what} & {r['categories']} & {int(r['test_normal']):,} & "
                       f"{int(r['test_anomalous']):,} & {'yes' if spec.has_masks else 'no'} & "
                       f"{'yes' if spec.has_train_normals else 'no'} \\\\")
    total_n = sum(int(r["test_normal"]) for r in rows)
    total_a = sum(int(r["test_anomalous"]) for r in rows)
    n_cls = sum(int(r["categories"]) for r in rows)
    out += ["\\midrule", f"Total (18) & & {n_cls} & {total_n:,} & {total_a:,} & & \\\\",
            "\\bottomrule", "\\end{tabular}", ""]
    (OUT / "datasets.tex").write_text("\n".join(out))


def md_table(path: Path, heading: str) -> list[list[str]]:
    """The first markdown table after a heading (rows of cells, header first, separator dropped)."""
    text = path.read_text().splitlines()
    start = next(i for i, line in enumerate(text) if line.startswith(heading))
    rows, inside = [], False
    for line in text[start + 1:]:
        if line.startswith("|"):
            inside = True
            if not re.match(r"^\|[-| ]+\|$", line):
                rows.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif inside:
            break
    return rows


def tex_text(s: str) -> str:
    for a, b in (("≥", "$\\geq$"), ("λ", "$\\lambda$"), ("→", "$\\rightarrow$"), ("±", "$\\pm$"), ("−", "$-$"),
                 ("%", "\\%")):
        s = s.replace(a, b)
    return re.sub(r"\*\*(.*?)\*\*", r"\\textbf{\1}", s)


def repro_tables() -> None:
    """Each reproduced method's headline table, exactly as its README records it (the README's section 3)."""
    specs = {
        "adaptclip": (["Direction", "Shots", "Paper (reported)", "\\makecell{Authors' checkpoint,\\\\our run}",
                       "\\makecell{Our retrain\\\\(seed 10)}"], None),
        "anomalyvfm": (["Dataset", "Metric", "\\makecell{Paper\\\\(reported)}", "\\makecell{Authors' result\\\\files}",
                        "\\makecell{Released checkp.,\\\\our run}", "\\makecell{Our retrain,\\\\code config}",
                        "\\makecell{Our retrain,\\\\paper config}"], None),
        "mrad": (["Test set (trained on)", "Head", "Metric", "Paper (reported)", "Ours"], [0, 1, 2, 3, 4]),
        "subspacead": (["Dataset", "", "1-shot", "2-shot", "4-shot", "Batch (T)"], None),
    }
    for method, (heads, keep) in specs.items():
        rows = md_table(ROOT / "methods" / method / "README.md", "## 3.")[1:]
        if keep is not None:
            rows = [[r[i] for i in keep] for r in rows]
        if method == "adaptclip":  # "trained on MVTec AD → tested on VisA" -> "MVTec AD → VisA"
            rows = [[re.sub(r"trained on (.*) → tested on (.*)", r"\1 → \2", r[0]), *r[1:]] for r in rows]
        if method == "subspacead":
            rows = [[r[0], {"ours (measured)": "ours", "official (reported)": "official README"}.get(r[1], r[1]),
                     *r[2:]] for r in rows]
        n_text = 3 if method == "mrad" else 2
        spec = "l" * n_text + "r" * (len(heads) - n_text)
        out = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", " & ".join(heads) + " \\\\", "\\midrule"]
        out += [" & ".join(tex_text(c) for c in r) + " \\\\" for r in rows]
        out += ["\\bottomrule", "\\end{tabular}", ""]
        (OUT / f"repro_{method}.tex").write_text("\n".join(out))


# The enhancement experiments shown in the thesis and the slides (owner 2026-12-17: only the line that worked and the
# simple failures that explain it; the complex or unfinished ones are left out). (README row id, experiment, outcome,
# result). Every number in a result must appear in that row's verdict in enhancements/README.md (checked below).
EXPERIMENTS = [
    ("EXP-T0-fusion", "Fixed-weight fusion of AnomalyVFM (zero-shot) and SubspaceAD (1-shot)", "Failed",
     "MPDD −11.42 points against the better single model"),
    ("EXP-V1-goodphoto", f"Compare block ({MODEL}), MPDD and VisA", "Passed",
     "k = 1: MPDD +2.51, VisA +1.08 points"),
    ("EXP-V1b-confirm", "Compare block, MVTec AD and BTAD", "Failed",
     "MVTec AD +0.17 points (target +1.0); BTAD −2.43 points against SubspaceAD"),
    ("EXP-V2-maps", "Sharper zero-shot maps (more RADIO layers, an edge branch, refined masks, a Dice loss)", "Failed",
     "No variant reached its target; refined masks came closest"),
    ("EXP-V1c-pack", "Test-time augmentation (12 views, two image sizes)", "Failed",
     "No gain; using test images as references was kept as the transductive setting"),
    ("EXP-V1f-cal", "First residual add-on (layer 12, λ = 0.5), MPDD, VisA, MVTec AD and BTAD", "Passed",
     f"The add-on lifts {MODEL} from 93.74 to 94.46 (mean of the four datasets and of k = 1, 2, 4)"),
    ("EXP-V1j-zt-addon", "Residual add-on with transductive references", "Passed",
     "+0.46 points (95 % CI +0.07 to +0.77)"),
    ("EXP-S1-heldout-selection", "Add-on settings chosen again on MVTec AD and VisA only (layer 18, λ = 4)", "Adopted",
     "97.02 on these two datasets, against 96.39 with the first settings"),
]


def check_experiments() -> None:
    """Each number of EXPERIMENTS' results must occur in the README verdict of its row (no typed result)."""
    verdict = {r[0]: r[2] for r in md_table(ROOT / "enhancements" / "README.md", "## 2.")[1:]}
    for rid, _, _, result in EXPERIMENTS:
        for n in re.findall(r"\d+\.\d+", result):
            if n not in verdict[rid]:
                raise ValueError(f"{rid}: {n} is not in its README verdict {verdict[rid]!r}")


def experiments() -> None:
    check_experiments()
    left = ">{\\raggedright\\arraybackslash}"
    out = [f"\\begin{{tabularx}}{{\\textwidth}}{{@{{}}{left}X{left}p{{1.6cm}}{left}X@{{}}}}",
           "\\toprule", "Experiment & Outcome & Result (image AUROC) \\\\", "\\midrule"]
    for _, name, outcome, result in EXPERIMENTS:
        res = re.sub(r"\bk = (\d(?:, \d)*)", r"$k = \1$", tex_text(result)).replace("k $\\geq$ 2", "$k \\geq 2$")
        out.append(f"{tex_text(name)} & {outcome} & {res} \\\\")
    out += ["\\bottomrule", "\\end{tabularx}", ""]
    (OUT / "experiments.tex").write_text("\n".join(out))


def bootstrap_counts() -> None:
    """Computed / significant paired I-AUROC differences per regime (thesis columns only) and skipped pairs."""
    with open(ROOT / "benchmark" / "BOOTSTRAP.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    keep = [r for r in rows if r["method_a"] not in DROP and r["method_b"] not in DROP]
    done = Counter(r["regime"] for r in keep if not r["note"])
    sig = Counter(r["regime"] for r in keep if not r["note"] and r["significant"] == "True")
    skipped = Counter(r["regime"] for r in keep if r["note"])
    out = ["\\begin{tabular}{lrrr}", "\\toprule",
           "Setting & Pairs computed & Significant (95\\,\\% interval excludes 0) & Not computable \\\\", "\\midrule"]
    for reg in ("zero-shot", "few-shot", "transductive"):
        out.append(f"{reg.capitalize()} & {done[reg]} & {sig[reg]} & {skipped[reg]} \\\\")
    out += ["\\midrule", f"Total & {sum(done.values())} & {sum(sig.values())} & {sum(skipped.values())} \\\\",
            "\\bottomrule", "\\end{tabular}", ""]
    (OUT / "bootstrap_counts.tex").write_text("\n".join(out))


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


ABLATION_ROWS = [  # (heading, [(group, row of benchmark/ABLATION.csv, text in the thesis)])
    ("Parts of the model (with the add-on unless stated)", [
        ("model", "full model", f"{MODEL} (full model)"),
        ("model", "without the add-on", "without the add-on"),
        ("model", "our AnomalyVFM retrain + add-on", "no compare block (our AnomalyVFM retrain)"),
        ("model", "original AnomalyVFM + add-on", "original AnomalyVFM")]),
    ("Compare block (with the add-on)", [
        ("compare block", "one view per reference (no rotations)", "one view per good photo instead of four"),
        ("compare block", "no median / MAD normalisation", "no median/MAD normalisation"),
        ("compare block", "every training photo with a reference", "a good photo in every training sample")]),
    ("Residual map of the add-on", [
        ("add-on map", "block 18, top 1% mean (used)", "layer 18, mean of the top 1\\,\\% (used)"),
        ("add-on map", "block 18, maximum", "layer 18, maximum"),
        ("add-on map", "block 12, top 1% mean", "layer 12, mean of the top 1\\,\\%"),
        ("add-on map", "block 12, maximum", "layer 12, maximum"),
        ("add-on map", "final layer, top 1% mean", "last layer, mean of the top 1\\,\\%"),
        ("add-on map", "final layer, maximum", "last layer, maximum")]),
    ("Weight of the add-on", [
        ("add-on weight", "weight 1", "$\\lambda = 1$"), ("add-on weight", "weight 2", "$\\lambda = 2$"),
        ("add-on weight", "weight 4 (used)", "$\\lambda = 4$ (used)"),
        ("add-on weight", "weight 8", "$\\lambda = 8$"), ("add-on weight", "weight 16", "$\\lambda = 16$")]),
]


def ablation() -> None:
    """ablation.tex: image AUROC, mean of the six core sets and of the four that no setting was chosen on."""
    rows = {(r["group"], r["row"]): r for r in read_csv(ROOT / "benchmark" / "ABLATION.csv")}
    cells_of = ("core_k1", "core_k2", "core_k4", "unseen_k1", "unseen_k2", "unseen_k4")
    out = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
           " & \\multicolumn{3}{c}{Six core sets} & "
           "\\multicolumn{3}{c}{\\makecell{Four sets not\\\\used for choosing}} \\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}", "Variant" + " & $k = 1$ & $k = 2$ & $k = 4$" * 2 + " \\\\"]
    for heading, members in ABLATION_ROWS:
        out += ["\\midrule", f"\\multicolumn{{7}}{{l}}{{\\textit{{{heading}}}}} \\\\"]
        for group, name, text in members:
            r = rows[(group, name)]  # a missing run stops the script: no half table
            out.append(f"{text} & " + " & ".join(f"{float(r[c]):.2f}" for c in cells_of) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", ""]
    (OUT / "ablation.tex").write_text("\n".join(out))


MAP_ROWS = [("vfm", "original AnomalyVFM"), ("vfm-code", "our AnomalyVFM retrain"), ("ref", MODEL),
            ("rot1", "one view per good photo"),
            ("nomad", "no median/MAD normalisation"),
            ("nodrop", "good photo in every sample")]


def ablation_maps() -> None:
    """ablation_maps.tex: the model without the add-on, image AUROC and map metrics at k = 0, 1, 4 (core mean)."""
    rows = {(r["run"], r["metric"]): r for r in read_csv(ROOT / "benchmark" / "ABLATION_MAPS.csv")}
    metrics = (("I-AUROC", "Image AUROC"), ("P-AP", "Pixel AP"), ("AUPRO@30", "AUPRO"))
    out = ["\\begin{tabular}{lrrrrrrrrr}", "\\toprule",
           "".join(f" & \\multicolumn{{3}}{{c}}{{{name}}}" for _, name in metrics) + " \\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}",
           "Model (no add-on)" + " & $k = 0$ & $k = 1$ & $k = 4$" * 3 + " \\\\", "\\midrule"]
    for run, text in MAP_ROWS:
        cells = [rows[(run, m)][k] for m, _ in metrics for k in ("k0", "k1", "k4")]  # a missing run stops the script
        out.append(f"{text} & " + " & ".join(f"{float(c):.2f}" if c else "--" for c in cells) + " \\\\")
        if run in ("vfm-code", "ref"):
            out.append("\\midrule")
    out += ["\\bottomrule", "\\end{tabular}", ""]
    (OUT / "ablation_maps.tex").write_text("\n".join(out))


# (heading, metric, [(row, regime, k, our model, the method it is compared with)]); None: AnomalyVFM's k = 0
SEED_ROWS = [
    ("Image AUROC", "I-AUROC", [
        ("Zero-shot", "zero-shot", 0, MODEL, "AnomalyVFM (released)"),
        ("$k = 1$", "few-shot", 1, f"{MODEL} + add-on", "AdaptCLIP"),
        ("$k = 2$", "few-shot", 2, f"{MODEL} + add-on", "AdaptCLIP"),
        ("$k = 4$", "few-shot", 4, f"{MODEL} + add-on", "AdaptCLIP"),
        ("Transductive", "transductive", 8, f"{MODEL} + add-on", "SubspaceAD (batch)")]),
    ("AUPRO", "AUPRO@30", [("Zero-shot", "zero-shot", 0, MODEL, "AnomalyVFM (released)"),
                           ("$k = 1$", "few-shot", 1, MODEL, None), ("$k = 4$", "few-shot", 4, MODEL, None)]),
    ("Pixel AP", "P-AP", [("Zero-shot", "zero-shot", 0, MODEL, "AnomalyVFM (released)"),
                          ("$k = 1$", "few-shot", 1, MODEL, None), ("$k = 4$", "few-shot", 4, MODEL, None)]),
]


def seed_rows() -> dict:
    """(regime, k, model, metric, dataset, other method) -> row of benchmark/SEEDS.csv."""
    return {(r["regime"], int(r["k"]), r["model"], r["metric"], r["dataset"], r["other"]): r
            for r in read_csv(ROOT / "benchmark" / "SEEDS.csv")}


def seeds() -> None:
    """seeds.tex: core means of our model trained with three seeds; image AUROC next to the best other method of each
    setting, the maps next to AnomalyVFM, on which the model is built. seeds_sets.tex: per dataset, mean and
    SD over the three seeds with the add-on; a dagger where all three are above AdaptCLIP and SubspaceAD."""
    by = seed_rows()
    pm = "{\\,\\scriptsize$\\pm$\\,"
    out = ["\\begin{tabular}{lrrrrlr}", "\\toprule",
           " & \\multicolumn{3}{c}{Training seed} & & & \\\\", "\\cmidrule(lr){2-4}",
           "Setting & 12 & 13 & 14 & Mean $\\pm$ SD & Compared with & \\makecell[r]{Seeds\\\\above it} \\\\"]
    for heading, metric, lines in SEED_ROWS:
        out += ["\\midrule", f"\\multicolumn{{7}}{{l}}{{\\textit{{{heading}}}}} \\\\"]
        for label, regime, k, model, other in lines:
            r = next(v for key, v in by.items() if key[:5] == (regime, k, model, metric, "core")
                     and (other is None or key[5] == other))
            name = "AnomalyVFM" if other is None else other.replace(" (released)", "")
            ref = by[("zero-shot", 0, MODEL, metric, "core", "AnomalyVFM (released)")] if other is None else r
            v = [float(r[c]) for c in ("s12", "s13", "s14")]
            w = float(ref["other_value"])
            rivals = [float(x["other_value"]) for key, x in by.items() if key[:5] == (regime, k, model, metric, "core")]
            if metric == "I-AUROC" and w < max(rivals):
                raise ValueError(f"{label}: {other} is not the best other method")
            out.append(f"{label} & " + " & ".join(f"{x:.2f}" for x in v)
                       + f" & {float(r['mean']):.2f}{pm}{float(r['sd']):.2f}}} & {name} {w:.2f} & "
                       f"{sum(x > w for x in v)} of 3 \\\\")
    out += ["\\bottomrule", "\\end{tabular}", ""]
    (OUT / "seeds.tex").write_text("\n".join(out))
    out = ["\\begin{tabular}{lrrr}", "\\toprule", "Dataset & $k = 1$ & $k = 2$ & $k = 4$ \\\\", "\\midrule"]
    for ds in (*mr.CORE_INDUSTRIAL, "core"):
        cells = []
        for k in mr.SHOTS:
            rs = [by[("few-shot", k, f"{MODEL} + add-on", "I-AUROC", ds, m)] for m in ("AdaptCLIP", "SubspaceAD")]
            mark = "$^\\dagger$" if all(r["stable"] == "True" for r in rs) else "\\phantom{$^\\dagger$}"
            cells.append(f"{float(rs[0]['mean']):.2f}{pm}{float(rs[0]['sd']):.2f}}}{mark}")
        if ds == "core":
            out.append("\\midrule")
        out.append(("\\textit{Mean}" if ds == "core" else mr.DATASETS[ds].name) + " & " + " & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", ""]
    (OUT / "seeds_sets.tex").write_text("\n".join(out))


PER_CLASS = [("AdaptCLIP", 0), ("AnomalyVFM (released)", 0), ("V1", 0), ("AdaptCLIP", 1), ("SubspaceAD", 1),
             ("V1 + add-on", 1), ("AdaptCLIP", 4), ("SubspaceAD", 4), ("V1 + add-on", 4)]


PER_CLASS_HEAD = {"AdaptCLIP": "\\makecell[r]{Adapt-\\\\CLIP}", "SubspaceAD": "\\makecell[r]{Subspace-\\\\AD}",
                  "AnomalyVFM (released)": "\\makecell[r]{Anomaly-\\\\VFM}", "V1": "\\makecell[r]{Anomaly-\\\\VFM-Ref}",
                  "V1 + add-on": "\\makecell[r]{Anomaly-\\\\VFM-Ref\\\\+ add-on}"}


def per_class() -> None:
    """perclass_<dataset>.tex: image AUROC of every class of MVTec AD and VisA (few-shot: mean over the three draws)."""
    by = {}
    for r in mr.load_rows():
        by.setdefault((r["source"], r["variant"], r["dataset"], int(r["shots"])), []).append(r)
    chooser = {**{c: (s, v) for c, s, v in mr.ZERO_SHOT}, **{c + "|few": (s, v) for c, s, v in mr.FEW_SHOT}}
    for ds in ("mvtec", "visa"):
        cols_ = []
        for col, k in PER_CLASS:
            source, variants = chooser[col + ("|few" if k else "")]
            keys = [(source, v(ds), ds, k) for v in variants]
            rs = next(by[key] for key in keys if key in by)
            rs = [r for r in rs if not k or str(r["seed"]) in mr.STANDARD_SEEDS]
            vals = {}
            for r in rs:
                vals.setdefault(r["class"], []).append(float(r["I-AUROC"]))
            if any(len(v) != (len(mr.STANDARD_SEEDS) if k else 1) for v in vals.values()):
                raise ValueError(f"{ds} {col} k = {k}: {({c: len(v) for c, v in vals.items()})}")
            cols_.append({c: statistics.mean(v) for c, v in vals.items()})
        heads = [PER_CLASS_HEAD[c] for c, _ in PER_CLASS]
        out = ["\\begin{tabular}{l" + "r" * len(PER_CLASS) + "}", "\\toprule",
               " & \\multicolumn{3}{c}{$k = 0$} & \\multicolumn{3}{c}{$k = 1$} & \\multicolumn{3}{c}{$k = 4$} \\\\",
               "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}", "Class & " + " & ".join(heads) + " \\\\",
               "\\midrule"]
        body = [(c.replace("_", " "), [m[c] for m in cols_]) for c in sorted(cols_[0])]
        mean = ("\\textit{Mean}", [statistics.mean(m.values()) for m in cols_])
        for i, (name, vals) in enumerate([*body, mean]):
            if i == len(body):
                out.append("\\midrule")
            cells = []
            for g in range(0, len(vals), 3):
                top = f"{max(vals[g:g + 3]):.2f}"
                cells += [f"\\textbf{{{v:.2f}}}" if f"{v:.2f}" == top else f"{v:.2f}" for v in vals[g:g + 3]]
            out.append(f"{name} & " + " & ".join(cells) + " \\\\")
        out += ["\\bottomrule", "\\end{tabular}", ""]
        (OUT / f"perclass_{ds}.tex").write_text("\n".join(out))


def cost() -> None:
    """cost.tex: one row per method and number of good photos; stops if a method is missing."""
    rows = read_csv(ROOT / "benchmark" / "SPEED.csv")
    order = ["AdaptCLIP, k = 0", "AdaptCLIP, k = 1", "AdaptCLIP, k = 4", "MRAD-FT, zero-shot", "MRAD-CLIP, zero-shot",
             "SubspaceAD, k = 1", "SubspaceAD, k = 4", "AnomalyVFM / AnomalyVFM-Ref, k = 0",
             "AnomalyVFM-Ref + add-on, k = 1", "AnomalyVFM-Ref + add-on, k = 4"]
    by = {r["method"]: r for r in rows}
    out = ["\\begin{tabular}{lcrrrrr}", "\\toprule",
           "Method & $k$ & \\makecell[r]{Parameters\\\\(M)} & \\makecell[r]{Trained\\\\(M)} & "
           "\\makecell[r]{Time per\\\\image (ms)} & \\makecell[r]{GPU memory\\\\(GB)} & "
           "\\makecell[r]{Reading the\\\\good photos (s)} \\\\", "\\midrule"]
    for name in order:
        r = by[name]
        label = name.split(", ")[0].replace("AnomalyVFM / AnomalyVFM-Ref", "AnomalyVFM, AnomalyVFM-Ref")
        label += "$^*$" if r["precision"] == "fp32" else ""
        trained = "0" if float(r["trained_m"]) == 0 else f"{float(r['trained_m']):.1f}"
        refs = f"{float(r['refs_s']):.1f}" if r["refs_s"] else "--"
        out.append(f"{label} & {r['k']} & {float(r['params_m']):.0f} & {trained} & {float(r['model_ms']):.0f} & "
                   f"{float(r['peak_gb']):.1f} & {refs} \\\\")
    out += ["\\bottomrule", "\\end{tabular}", ""]
    (OUT / "cost.tex").write_text("\n".join(out))


def contamination() -> None:
    """contamination.tex: per dataset, the defective photos among the 8 transductive references of each class, and how
    well the distance to these references alone finds the defective photos."""
    rows = read_csv(ROOT / "benchmark" / "CONTAMINATION.csv")
    out = ["\\begin{tabular}{lrrrrr}", "\\toprule",
           " & & & \\multicolumn{3}{c}{Image AUROC (\\%)} \\\\", "\\cmidrule(lr){4-6}",
           "Dataset & \\makecell[r]{Defective test\\\\photos (\\%)} & \\makecell[r]{Defective photos\\\\"
           "among references} & \\makecell[r]{No\\\\reference} & \\makecell[r]{Residual\\\\alone} & "
           "\\makecell[r]{Transductive\\\\+ add-on} \\\\", "\\midrule"]
    only_bad = []
    for ds, spec in mr.DATASETS.items():
        mine = [r for r in rows if r["dataset"] == ds]
        bad, n = sum(int(r["defective"]) for r in mine), sum(int(r["test_photos"]) for r in mine)
        if bad == n:
            only_bad.append(spec.name)
            continue
        means = [statistics.mean(float(r[c]) for r in mine) for c in ("k0_auroc", "comparison_auroc", "both_auroc")]
        out.append(f"{spec.name} & {100 * bad / n:.0f} & {sum(int(r['defective_refs']) for r in mine)} of "
                   f"{sum(int(r['refs']) for r in mine)} & " + " & ".join(f"{v:.2f}" for v in means) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", ""]
    (OUT / "contamination.tex").write_text("\n".join(out))
    if len(only_bad) != 6:
        raise ValueError(f"the text says six sets have defective test photos only: {only_bad}")


def values(sm: dict, sig: dict, psig: dict) -> None:
    """tables/values.tex: every cell of the benchmark tables and every bootstrap pair as a lookup for the prose
    (\\val{metric|regime|column|row}, \\valsd{...}, \\boot{regime|a|b|dataset}), so no number in the text is typed.
    regime: zs, fs1, fs2, fs4, td; column: the benchmark's column name; row: the dataset or group name of RESULTS.md."""
    defs = ["% generated by thesis/data/make_tables.py; do not edit"]

    def put(key: str, text: str) -> None:
        defs.append(f"\\expandafter\\def\\csname dlv@{key}\\endcsname{{{text}}}")

    all_ds = tuple(mr.DATASETS)
    for metric in mr.METRICS:
        jobs = [("zs", 0, None, all_ds, mr.ZERO_SHOT),
                *[(f"fs{k}", k, mr.STANDARD_SEEDS, mr.FEW_SHOT_DATASETS, mr.FEW_SHOT) for k in mr.SHOTS],
                ("td", 0, None, all_ds, mr.TRANSDUCTIVE)]
        for tag, k, seeds, dss, methods in jobs:
            names = [c for c, _, _ in methods]
            for line in mr.table(sm, methods, metric, k, seeds, dss)[2:]:
                parts = [c.strip() for c in line.strip().strip("|").split("|")]
                row = parts[0].strip("*").replace(" §", "")
                for col, cell in zip(names, parts[1:], strict=True):
                    m = re.match(r"(\d+\.\d+)(?: ± (\d+\.\d+))?", cell.strip("*"))
                    if m:
                        put(f"{metric}|{tag}|{col}|{row}", m.group(1))
                        if m.group(2):
                            put(f"{metric}|{tag}|{col}|{row}|sd", m.group(2))
    for table_sig, metric in ((sig, "I-AUROC"), (psig, "P-AUROC")):
        for (regime, k, ds, a, b), (_, _, diff, _) in table_sig.items():
            tag = {"zero-shot": "zs", "few-shot": f"fs{k}", "transductive": "td"}[regime]
            put(f"{metric}|boot|{tag}|{a}|{b}|{ds}", f"{diff:+.2f}")
            put(f"{metric}|boot|{tag}|{b}|{a}|{ds}", f"{-diff:+.2f}")
    with open(ROOT / "benchmark" / "BOOTSTRAP.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        if r["note"]:
            continue
        tag = {"zero-shot": "zs", "few-shot": f"fs{r['shots']}", "transductive": "td"}[r["regime"]]
        lo, hi = float(r["lo"]), float(r["hi"])
        put(f"I-AUROC|ci|{tag}|{r['method_a']}|{r['method_b']}|{r['dataset']}", f"[{lo:+.2f}, {hi:+.2f}]")
        put(f"I-AUROC|ci|{tag}|{r['method_b']}|{r['method_a']}|{r['dataset']}", f"[{-hi:+.2f}, {-lo:+.2f}]")
    s1 = json.loads((ROOT / "enhancements/outputs/enhance/s1/decision.json").read_text())["transductive"]
    for m, v in s1["best_per_m"].items():  # EXP-S1: MVTec AD + VisA, m transductive references, add-on included
        put(f"S1|m|{m}", f"{v:.2f}")
    for r in read_csv(ROOT / "benchmark" / "COMPARE_BLOCK.csv"):  # the compare-block figure and its paragraph
        for key, digits in (("s_defect", 2), ("s_rest", 2), ("s_normal_photos", 2), ("auroc_s", 1), ("auroc_z", 1)):
            if r[key]:
                put(f"CB|{key}|{r['class'].replace('_', ' ')}", f"{float(r[key]):.{digits}f}")
    for r in read_csv(ROOT / "benchmark" / "ABLATION.csv"):
        for c in ("core_k1", "core_k2", "core_k4", "unseen_k1", "unseen_k2", "unseen_k4"):
            put(f"AB|{r['group']}|{r['row'].replace('%', ' percent')}|{c}", f"{float(r[c]):.2f}")  # % would comment
    classes: dict[tuple, list] = {}
    for r in mr.load_rows():  # image AUROC per class of our model, quoted in the ablation section
        if r["variant"] in ("V1-k0", "V1+addon-standard-draws") and r["dataset"] in ("mvtec", "visa", "mpdd"):
            classes.setdefault((r["shots"], r["class"]), []).append(float(r["I-AUROC"]))
    for (k, c), vals in classes.items():
        put(f"CLS|k{k}|{c.replace('_', ' ')}", f"{statistics.mean(vals):.2f}")
    for end in ("-standard-draws", "+addon-standard-draws"):  # four views of a reference minus one, per class
        four, one = ({}, {})
        for folder, label, into in (("enhance", "V1", four), ("ablation_ref-rot1", "V1rot1", one)):
            for r in read_csv(ROOT / "benchmark" / "results" / folder / "per_class.csv"):
                if r["variant"] == label + end and r["class"] in ("pcb1", "pcb3", "screw"):
                    into.setdefault(r["class"], []).append(float(r["I-AUROC"]))
        for c in four:
            put(f"ROT|{'add-on' if end[0] == '+' else 'none'}|{c}",
                f"{abs(statistics.mean(four[c]) - statistics.mean(one[c])):.1f}")  # the text says gain or loss
    for r in read_csv(ROOT / "benchmark" / "ABLATION_MAPS.csv"):
        for c in ("k0", "k1", "k2", "k4"):
            if r[c]:
                put(f"ABM|{r['run']}|{r['metric']}|{c}", f"{float(r[c]):.2f}")
                put(f"ABM|{r['run']}|{r['metric']}|above|{c}", r[f"above_{c}"])
    ours = {key[:5]: r for key, r in seed_rows().items()}  # one row per setting: the other methods share our values
    for (regime, k, model, metric, ds), r in ours.items():  # our three training seeds
        key = f"SEED|{regime}|{k}|{'add-on' if model.endswith('add-on') else 'none'}|{metric}|{ds}"
        for c in ("s12", "s13", "s14", "mean", "sd"):
            put(f"{key}|{c}", f"{float(r[c]):.2f}")
    for r in read_csv(ROOT / "benchmark" / "ABLATION_BOOTSTRAP.csv"):
        key = f"{r['changed']}|{'add-on' if r['add_on'] == 'yes' else 'none'}|{r['k']}"
        put(f"ABB|{key}", f"{float(r['diff']):+.2f}")
        put(f"ABB|{key}|ci", f"[{float(r['lo']):+.2f}, {float(r['hi']):+.2f}]")
        put(f"ABB|{key}|full", f"{float(r['full']):.2f}")
        put(f"ABB|{key}|changed", f"{float(r['changed_value']):.2f}")
    for r in read_csv(ROOT / "benchmark" / "SPEED.csv"):
        name = r["method"].split(",")[0].split(" / ")[-1].replace(" + add-on", "")
        for key, digits in (("model_ms", 0), ("peak_gb", 1), ("refs_s", 1), ("params_m", 0)):
            if r[key]:
                put(f"SPEED|{key}|{name}|{r['k']}", f"{float(r[key]):.{digits}f}")
    (OUT / "values.tex").write_text("\n".join(defs) + "\n")


def main() -> None:
    if "--overwrite-approved" not in sys.argv:
        raise SystemExit(
            "thesis/tables/ contains the approved first-term final tables (83-page delivery).\n"
            "Pass --overwrite-approved only if you intentionally want to regenerate them from benchmark files."
        )
    OUT.mkdir(exist_ok=True)
    sm = mr.seed_means(mr.load_rows())
    sig = mr.load_significance()
    psig = mr.load_significance(ROOT / "benchmark" / "BOOTSTRAP_PIXEL.csv")
    appendix(bench_tables(sm, sig, psig))
    datasets()
    repro_tables()
    experiments()
    bootstrap_counts()
    per_class()
    contamination()
    cost()
    ablation()
    ablation_maps()
    seeds()
    values(sm, sig, psig)
    print(f"thesis/tables: {len(list(OUT.glob('*.tex')))} files")


if __name__ == "__main__":
    main()
