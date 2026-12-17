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
  experiments.tex                     every enhancement experiment with its verdict (enhancements/README.md section 2)
  bootstrap_counts.tex                how many paired I-AUROC differences were computed and significant
Usage (repo root): PYTHONPATH=src uv run --no-project --python 3.12 --with numpy --with scipy --with scikit-learn
  python thesis/data/make_tables.py
"""

from __future__ import annotations

import csv
import math
import re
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
    for a, b in (("≥", "$\\geq$"), ("→", "$\\rightarrow$"), ("±", "$\\pm$"), ("−", "$-$"), ("%", "\\%")):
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


# enhancement experiments: plain idea text (ours) and the verdict class; the verdict text is the README's
IDEAS = {
    "EXP-T0-fusion": ("Add AnomalyVFM's zero-shot score and SubspaceAD's 1-shot score with fixed weights", "Fail"),
    "EXP-T0b-gated": ("Trust the 1-shot score only where it agrees with the zero-shot one", "Fail"),
    "EXP-V1-goodphoto": (f"{MODEL}: AnomalyVFM reads good photos through a trained compare block", "Pass (dev.)"),
    "EXP-V1b-confirm": (f"{MODEL} on held-out sets (MVTec AD, BTAD)", "Fail"),
    "EXP-V2-maps": ("Sharper zero-shot maps (more RADIO layers, edge branch, refined masks, Dice loss)", "Fail"),
    "EXP-V1c-pack": ("Test-time pack (12 views, two sizes); test photos as good photos", "Fail / led on"),
    "EXP-V1p-probe": ("Measure which unused evidence sees the defects the model misses", "Measured"),
    "EXP-V1d-rawhead, EXP-V1e-w1b": ("Learn an image head on the raw residuals", "Fail"),
    "EXP-W0-flownomaly": ("Re-run Flownomaly under our protocol as a referee", "Not finished"),
    "EXP-V1f-cal": ("Residual add-on with leave-one-out calibration", "Pass (small)"),
    "EXP-V1g-scorers": ("Other training-free scorers instead of nearest match", "Fail"),
    "EXP-V1h-extra-scores": ("Two more scores on top (LocalSubspaceAD, PCA residual)", "Pass (tiny)"),
    "EXP-V1j-zt-addon": ("Residual add-on in the transductive setting", "Pass"),
}


def experiments() -> None:
    rows = md_table(ROOT / "enhancements" / "README.md", "## 2.")[1:]
    left = ">{\\raggedright\\arraybackslash}"
    out = [f"\\begin{{tabularx}}{{\\textwidth}}{{@{{}}{left}p{{2.6cm}}{left}X{left}p{{1.5cm}}{left}X@{{}}}}",
           "\\toprule", "Experiment & Idea & Outcome & Result by its pre-written rule \\\\", "\\midrule"]
    for rid, _, verdict in rows:
        idea, outcome = IDEAS[rid]
        verdict = re.sub(r"\bV1\b", MODEL, verdict).replace("`", "")
        name = rid.replace("EXP-", "").replace(", EXP-", ", ")
        out.append(f"{tex_text(name)} & {tex_text(idea)} & {outcome} & {tex_text(verdict)} \\\\")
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
    (OUT / "values.tex").write_text("\n".join(defs) + "\n")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    sm = mr.seed_means(mr.load_rows())
    sig = mr.load_significance()
    psig = mr.load_significance(ROOT / "benchmark" / "BOOTSTRAP_PIXEL.csv")
    appendix(bench_tables(sm, sig, psig))
    datasets()
    repro_tables()
    experiments()
    bootstrap_counts()
    values(sm, sig, psig)
    print(f"thesis/tables: {len(list(OUT.glob('*.tex')))} files")


if __name__ == "__main__":
    main()
