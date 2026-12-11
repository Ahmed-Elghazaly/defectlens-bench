"""Write docs/REPORT.md sections A and B from ledgers/RESULTS.csv (every number comes from a recorded run).

Why generated: hand-copied numbers drift; this regenerates the tables from the ledger, so the report can only show
what a run measured, each next to the paper's value. Run: python -m adaptclip_repro.report
"""

import argparse
from pathlib import Path

import pandas as pd

from . import compare

# Step A verdict.json of each direction (written by compare on the Kaggle run; outputs/ is in the repo)
VERDICTS = {"gpu1-v2-A2-mvtec2visa": Path("outputs/gpu1-v2/A2/mvtec2visa/verdict.json"),
            "gpu2-v1-A2-visa2mvtec": Path("outputs/gpu2-v1/A2/visa2mvtec/verdict.json")}
DIRECTIONS = {  # run id in RESULTS.csv -> (title, paper per-class table)
    "gpu1-v2-A2-mvtec2visa": ("Trained on MVTec AD (authors' checkpoint) → tested on VisA", "14"),
    "gpu2-v1-A2-visa2mvtec": ("Trained on VisA (authors' checkpoint) → tested on MVTec AD", "13"),
}
RETRAINED = {  # run id in RESULTS.csv -> (title, run id of the authors' checkpoint on the same direction)
    "gpu2-v1-B3-mvtec2visa": ("Retrained on MVTec AD (ours, seed 10) → tested on VisA", "gpu1-v2-A2-mvtec2visa"),
    "gpu3-v1-B3-visa2mvtec": ("Retrained on VisA (ours, seed 10) → tested on MVTec AD", "gpu2-v1-A2-visa2mvtec"),
}
METRICS = ["I-AUROC", "I-AUPR", "I-F1max", "P-AUROC", "P-AUPR", "P-F1max"]


def fmt(x: float) -> str:
    return f"{x:.1f}"


def delta(x: float) -> str:
    return f"{x:+.1f}"


def direction_section(df: pd.DataFrame, run_id: str, title: str) -> list[str]:
    """Markdown for one direction: pass-rule table, six-metric means, per-class I-AUROC / P-AUPR per shot."""
    d = df[df["run_id"] == run_id]
    if d.empty:
        return [f"### {title}", "", "Not measured yet.", ""]
    lines = [f"### {title}", "", f"Run `{run_id}`; checkpoint `{d['checkpoint'].iloc[0]}`.", ""]
    means = d[d["category"] == "mean"]
    lines += ["Dataset means, all six metrics (ours / paper, Δ = ours − paper; few-shot = mean over seeds "
              "10/20/30, unrounded):", "",
              "| Shots | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for k in sorted(means["shots"].unique()):
        row = means[means["shots"] == k].set_index("metric")
        cells = [f"{fmt(row.loc[m, 'value'])} / {fmt(row.loc[m, 'paper_mean'])} ({delta(row.loc[m, 'delta'])})"
                 for m in METRICS]
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    lines.append("")
    for metric in ("I-AUROC", "P-AUPR"):
        per = d[(d["metric"] == metric) & (d["category"] != "mean")]
        lines += [f"Per class, {metric} (ours / paper, Δ):", "",
                  "| Class | " + " | ".join(f"{k}-shot" for k in sorted(per["shots"].unique())) + " |",
                  "|---|" + "---|" * per["shots"].nunique()]
        for cls in dict.fromkeys(per["category"]):
            cells = []
            for k in sorted(per["shots"].unique()):
                r = per[(per["category"] == cls) & (per["shots"] == k)].iloc[0]
                cells.append(f"{fmt(r['value'])} / {fmt(r['paper_mean'])} ({delta(r['delta'])})")
            lines.append(f"| {cls} | " + " | ".join(cells) + " |")
        lines.append("")
    per = d[d["category"] != "mean"].copy()
    per["abs"] = per["delta"].abs()
    big = per.sort_values("abs", ascending=False).head(5)
    lines += ["Largest per-class differences (any metric): " + "; ".join(
        f"{r['category']} {r['metric']} {r['shots']}-shot {delta(r['delta'])}" for _, r in big.iterrows()) + ".", ""]
    return lines


def build(results_csv: Path, verdicts: dict[str, Path]) -> str:
    """The full section A text."""
    df = pd.read_csv(results_csv)
    df = df[df["run_id"].isin(DIRECTIONS)]
    lines = ["## A. The authors' released checkpoints (Step A)", "",
             "Pass rule, fixed before running (experiments/registry.yaml, A2-official-checkpoints): for each "
             "direction and shot count, the dataset mean I-AUROC and P-AUPR within "
             f"{compare.TOLERANCE:.1f} point of Tables 1-2, using the authors' own arithmetic (mean of the "
             "1-decimal per-seed values). Labels: ours = measured (run id given); paper = reported by the paper.", ""]
    lines += ["| Direction | Shots | I-AUROC ours / paper (Δ) | P-AUPR ours / paper (Δ) | Verdict |",
              "|---|---|---|---|---|"]
    for run_id, path in verdicts.items():
        if not path.is_file():
            lines.append(f"| {DIRECTIONS[run_id][0]} | – | not measured yet | | |")
            continue
        import json  # noqa: PLC0415

        v = json.loads(path.read_text())
        for k in ("0", "1", "2", "4"):
            i, p = v[k]["I-AUROC"], v[k]["P-AUPR"]
            note = f" (Table 5 prints {i['table5']} / {p['table5']})" if "table5" in i else ""
            ok = "pass" if i["pass"] and p["pass"] else "FAIL"
            lines.append(f"| {DIRECTIONS[run_id][0]} | {k} | {fmt(i['ours'])} / {fmt(i['paper'])} ({delta(i['delta'])})"
                         f" | {fmt(p['ours'])} / {fmt(p['paper'])} ({delta(p['delta'])}){note} | {ok} |")
    lines.append("")
    for run_id, (title, _) in DIRECTIONS.items():
        lines += direction_section(df, run_id, title)
    return "\n".join(lines) + "\n"


def build_b(results_csv: Path) -> str:
    """Section B: each retrained checkpoint next to the authors' checkpoint (same direction) and the paper."""
    df = pd.read_csv(results_csv)
    lines = ["## B. Our retraining with the official recipe (Step B)", "",
             "Procedure (experiments/registry.yaml, B2-B3-retrain-seed10): the released train.py (patch 0004 adds only "
             "resume and logging), 15 epochs, batch 8, seed 10, one training run per dataset, evaluated exactly as in "
             "Step A. No pass rule: gaps are reported, not tuned away. Values are unrounded means over the shot seeds. "
             "Labels: retrained and authors' = measured (run ids below); paper = reported by the paper.", "",
             "| Direction | Shots | I-AUROC retrained / authors' / paper | P-AUPR retrained / authors' / paper |",
             "|---|---|---|---|"]
    found = []
    for run_id, (title, authors_run) in RETRAINED.items():
        d, a = df[df["run_id"] == run_id], df[df["run_id"] == authors_run]
        if d.empty:
            lines.append(f"| {title} | – | not measured yet | |")
            continue
        found.append((run_id, title, d, a))
        for k in sorted(d["shots"].unique()):
            cells = []
            for metric in ("I-AUROC", "P-AUPR"):
                r = d[(d["shots"] == k) & (d["category"] == "mean") & (d["metric"] == metric)].iloc[0]
                o = a[(a["shots"] == k) & (a["category"] == "mean") & (a["metric"] == metric)]
                authors = fmt(o.iloc[0]["value"]) if len(o) else "–"
                cells.append(f"{fmt(r['value'])} / {authors} / {fmt(r['paper_mean'])}")
            lines.append(f"| {title} | {k} | " + " | ".join(cells) + " |")
    lines.append("")
    for run_id, title, d, a in found:
        lines += direction_section(df, run_id, title)
        if a.empty:
            continue
        m = d.merge(a, on=["shots", "category", "metric"], suffixes=("", "_authors"))
        m = m[m["category"] != "mean"].assign(gap=lambda x: x["value"] - x["value_authors"])
        big = m.reindex(m["gap"].abs().sort_values(ascending=False).index).head(6)
        lines += ["Largest per-class differences to the authors' checkpoint (retrained − authors'): " + "; ".join(
            f"{r['category']} {r['metric']} {r['shots']}-shot {delta(r['gap'])}" for _, r in big.iterrows()) + ".", ""]
    return "\n".join(lines) + "\n"


def main() -> None:
    """CLI: rewrite docs/REPORT.md sections A and B (the rest of the file is kept)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("ledgers/RESULTS.csv"))
    parser.add_argument("--report", type=Path, default=Path("docs/REPORT.md"))
    parser.add_argument("--verdict", action="append", default=[], metavar="RUN_ID=PATH",
                        help="verdict.json written by compare for each run id")
    args = parser.parse_args()
    verdicts = dict(VERDICTS)  # recorded Step A verdicts: without them section A would read "not measured yet"
    verdicts.update({v.split("=", 1)[0]: Path(v.split("=", 1)[1]) for v in args.verdict})
    missing = [str(v) for v in verdicts.values() if not v.exists()]
    if missing:
        raise SystemExit(f"verdict file(s) not found: {missing}; run from the repo root or pass --verdict")
    sections = build(args.results, verdicts) + "\n" + build_b(args.results)
    text = args.report.read_text() if args.report.exists() else ""
    start = text.find("## A. ")
    end = text.find("\n## C. ")  # sections after B (none yet) are kept
    head = text[:start] if start >= 0 else text
    tail = text[end:] if end >= 0 else ""
    args.report.write_text(head + sections + tail)
    print(f"wrote sections A and B of {args.report}")


if __name__ == "__main__":
    main()
