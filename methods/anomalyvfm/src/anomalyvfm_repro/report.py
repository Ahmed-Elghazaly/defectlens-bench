"""Write docs/REPORT.md sections A and B from ledgers/RESULTS.csv; the hand-written section C below MARK is kept.

Why generated: hand-copied numbers drift. The tables are rebuilt from the ledger, so the report can show only what a
recorded run measured, each value next to its reference (AdaptCLIP-Repro's report.py pattern, K§6); a test checks
that the committed docs/REPORT.md is what this module writes.
Run: uv run python -m anomalyvfm_repro.report
"""

import argparse
import csv
from pathlib import Path

from . import compare
from .upstream import REPO_ROOT

LEDGER = REPO_ROOT / "ledgers" / "RESULTS.csv"
REPORT = REPO_ROOT / "docs" / "REPORT.md"
PHASE7_PREFIX = "P7-"  # p7ledger run ids (Phase 7, owner 2026-12-07); many rows carry no reference value
MARK = "<!-- Everything below this line is hand-written and kept when the file is regenerated. -->"
CORE = {"mvtec_ad": "MVTec AD", "visa": "VisA"}  # always listed ("not measured" if absent)
MORE = {"btad": "BTAD", "mpdd": "MPDD", "ksdd": "KSDD", "dtd": "DTD-Synthetic"}  # Phase 4: listed once measured
MEDICAL = {"headct": "HeadCT", "brainmri": "BrainMRI", "br35h": "Br35H", "isic": "ISIC", "cvc_clinicdb": "ClinicDB",
           "cvc_colondb": "ColonDB", "kvasir": "Kvasir", "endo": "Endo", "thyro": "TN3K"}  # idem; one metric group each
DATASETS = {**CORE, **MORE, **MEDICAL}
SHORT = {"AUROC-IMG": "I-AUROC", "F1-IMG": "I-F1", "AP-IMG": "I-AP", "AUROC-PIXEL": "P-AUROC", "F1-PIXEL": "P-F1",
         "AP-PIXEL": "P-AP", "AUPRO-0.3": "AUPRO-0.3"}
CLASS_METRICS = ["AUROC-IMG", "F1-IMG", "AUROC-PIXEL", "F1-PIXEL"]  # the paper's four, in the per-class tables
STEP_A = {"RADIO": ["A1-gpu1-v2-radio", "P4-gpu4-v1-released", "M-gpu5-v1-released", "M-gpu6-v1-released"],
          "DINOv2": ["A1-gpu1-v2-dinov2"],
          "CLIP": ["A1-gpu1-v2-clip"], "SigLIP2": ["A1-gpu1-v2-siglip2"]}  # backbone -> its runs (any datasets)
A1_RADIO = "outputs/G1-gpu1/v2/A1/radio_official/results.csv"  # our runs of the released RADIO checkpoint
P4_RELEASED = "outputs/P4-gpu4/v1/released/results.csv"
M_RELEASED = "outputs/M-gpu5/v1/released/results.csv"
M6_RELEASED = "outputs/M-gpu6/v1/released/results.csv"
OUR_RELEASED_RUNS = {A1_RADIO: "A1-gpu1-v2-radio", P4_RELEASED: "P4-gpu4-v1-released", M_RELEASED: "M-gpu5-v1-released",
                     M6_RELEASED: "M-gpu6-v1-released"}
# (run, dataset) -> the later run that replaces it once that run has rows for the dataset: GPU session 5 scored
# PraNet's test subsets of ClinicDB and Kvasir, session 6 the whole sets (DECISIONS 2026-12-01, REPORT C.5). The
# replaced rows stay in RESULTS.csv; the report lists the replacement under the tables.
SUPERSEDED = {(f"M-gpu5-v1-{m}", ds): f"M-gpu6-v1-{m}" for m in ("released", "code", "paper")
              for ds in ("cvc_clinicdb", "kvasir")}
STEP_B = [  # (title, its runs in RESULTS.csv (each a set of datasets), settings)
    ("B.1 Code config (the released code's defaults)",
     ["B3-gpu2-v1-code", "P4-gpu4-v1-code", "M-gpu5-v1-code", "M-gpu6-v1-code"],
     "Settings: the README command, `--model radio --image-size 768 --train-steps 200 --seed 12`, with train.py's "
     "defaults (DoRA rank 64, 1 up layer, L1 on the clipped map, batch 32 = 4 × 8, AdamW lr 1e-4, weight decay "
     "1e-2), on the exact 6,400 samples that command draws (sampler replay, K§2.2). References: the authors' results "
     "files and our run of the released checkpoint (A1)."),
    ("B.2 Paper config (the paper's stated settings)",
     ["B3-gpu3-v1-paper", "P4-gpu4-v1-paper", "M-gpu5-v1-paper", "M-gpu6-v1-paper"],
     "Settings: as the code config except LoRA rank 64, 2 up layers, L1 without the clip and 500 steps (K§1.2), on "
     "the exact 16,000 samples this config draws. The data are the released ones: the paper's 10,000 training "
     "images are not among the released files (K§1.2). Evaluated with the model flags it was trained with (GPU session 3; "
     "session 2's attempt used test.py's defaults and could not load it); with 2 up layers test.py scores the "
     "masks at 192 × 192 instead of 96 × 96 (test.py:414, as train.py:187). References: the paper's Table 2 and "
     "the authors' results files."),
]

HEADER = """# REPORT — AnomalyVFM reproduction results

Purpose: the results of this reproduction, each number from a recorded run (ledgers/RUNS.csv → ledgers/RESULTS.csv)
next to its reference. Sections A and B are written by `uv run python -m anomalyvfm_repro.report` from
ledgers/RESULTS.csv: do not edit them by hand. Setting: official code at 4da96b4 with our patches (patches/; each
number-neutral or a named change, DECISIONS.md), Kaggle Tesla T4, torch 2.10.0+cu128, Python 3.10.22, test.py's
evaluation (fp16, mean kernel 5; K§2.1). Not the authors' hardware.

Labels: ours = measured (run id given; how each run was made is in ledgers/RUNS.csv); authors' results files =
reported by the authors' results files (third_party/AnomalyVFM/results/); paper = reported by the paper (arXiv
2601.20524v2). Values in percent; Δ = ours − reference.
"""

SECTION_C = """
## C. What the gaps may mean (hand-written; hypotheses, not findings)

Not written yet: Step B has not been measured.
"""


def load(path: Path) -> tuple[dict, dict]:
    """(run_id, reference, dataset) -> category -> metric -> (ours, reference value); run_id -> checkpoint text."""
    table: dict = {}
    checkpoint: dict = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["run_id"].startswith(PHASE7_PREFIX):
                continue  # shared-metric rows: reported in AdaptCLIP-Repro docs/PHASE7_TABLE.md, not compared here
            cell = table.setdefault((r["run_id"], r["reference"], r["dataset"]), {}).setdefault(r["category"], {})
            if r["metric"] in cell:
                raise ValueError(f"{path}: {r['run_id']} {r['reference']} {r['dataset']} {r['category']} "
                                 f"{r['metric']} appears twice")
            cell[r["metric"]] = (float(r["value"]), float(r["reference_value"]))
            checkpoint.setdefault(r["run_id"], r["checkpoint_or_config"])
    return table, checkpoint


def pct(x: float, nd: int = 2) -> str:
    return f"{100 * x:.{nd}f}"


def signed(d_pp: float, nd: int = 2) -> str:
    """A delta in points with its sign; a value that rounds to zero prints as +0.00, never -0.00."""
    s = f"{d_pp:+.{nd}f}"
    return "+" + s[1:] if s.startswith("-") and float(s) == 0 else s


def delta_cell(ours: float, ref: float, nd: int = 2, band: float | None = None) -> str:
    d = 100 * (ours - ref)
    # 1e-9: a difference of exactly the band (e.g. 0.79 vs 0.80, float error 1e-15) is not beyond it
    return f"({signed(d, nd)})" + ("*" if band is not None and abs(d) > band + 1e-9 else "")


PAPER_REFS = {compare.PAPER_REFERENCE: "paper, Table 2 (reported)", compare.PAPER_REFERENCE_T3: "paper, Table 3 (reported)"}


def ref_label(ref: str) -> str:
    if ref in PAPER_REFS:
        return PAPER_REFS[ref]
    if ref.startswith("results/"):
        return "authors' results files (reported)"
    if ref in OUR_RELEASED_RUNS:
        return f"released checkpoint, our run {OUR_RELEASED_RUNS[ref]} (measured)"
    return ref


def ref_order(ref: str) -> int:
    return 0 if ref in PAPER_REFS else 1 if ref.startswith("results/") else 2


def row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def authors_key(table: dict, run: str, ds: str):
    keys = [k for k in table if k[0] == run and k[2] == ds and k[1].startswith("results/")]
    if len(keys) > 1:
        raise ValueError(f"{run} {ds}: more than one authors' results file: {keys}")
    return keys[0] if keys else None


def replaced(table: dict, run: str, ds: str) -> bool:
    """True if a later run replaces `run` on `ds` (SUPERSEDED) and that run has rows for `ds`."""
    new = SUPERSEDED.get((run, ds))
    return new is not None and any(k[0] == new and k[2] == ds for k in table)


def replacement_notes(table: dict, runs: list[str]) -> list[str]:
    return [f"- {DATASETS[ds]}: run `{r}` is replaced by `{SUPERSEDED[(r, ds)]}` (the whole set; the replaced rows "
            "used PraNet's test subset and stay in ledgers/RESULTS.csv; REPORT C.5)."
            for r in runs for ds in DATASETS if replaced(table, r, ds)]


def run_for(table: dict, runs: list[str], ds: str, key) -> str | None:
    """The one run among `runs` with rows for dataset `ds` (key(table, run, ds) finds them), skipping a run that a
    measured later run replaces (SUPERSEDED); None if none has."""
    hits = [r for r in runs if key(table, r, ds) and not replaced(table, r, ds)]
    if len(hits) > 1:
        raise ValueError(f"{ds}: measured by more than one run of the same model: {hits}")
    return hits[0] if hits else None


def section_a(table: dict, checkpoint: dict) -> list[str]:
    lines = ["## A. The authors' released checkpoints (Step A)", "",
             "Rule fixed before the runs (experiments/registry.yaml, A1-released): \"matches\" if every dataset-mean "
             "metric is within 0.2 points of the authors' results files (results/<backbone>/industrial/<dataset>/"
             "result.csv). On the Phase 4 datasets the same rule checks our copy of the data (P4-data-check). Cells: "
             "our class mean (Δ).", "",
             row(["Backbone", "Dataset", *(SHORT[m] for m in compare.METRICS), "Largest class gap", "Rule", "Run"]),
             row(["---"] * (len(compare.METRICS) + 5))]
    for name, runs in STEP_A.items():
        for ds, label in DATASETS.items():
            run = run_for(table, runs, ds, authors_key)
            if run is None:
                if ds in CORE:
                    lines.append(row([name, label, "not measured", *[""] * (len(compare.METRICS) + 2)]))
                continue
            key = authors_key(table, run, ds)
            t = table[key]
            rows = [{"category": c, "metric": m, "delta": v - r} for c, ms in t.items() for m, (v, r) in ms.items()]
            v = compare.verdict(rows)
            gap = v["largest_class_gap"]
            lines.append(row([name, label, *(f"{pct(t['mean'][m][0])} {delta_cell(*t['mean'][m])}"
                                             if m in t["mean"] else "–" for m in compare.METRICS),
                              f"{gap['category']} {SHORT[gap['metric']]} {signed(gap['delta_pp'])}", v["verdict"],
                              run]))
    notes = [n for runs in STEP_A.values() for n in replacement_notes(table, runs)]
    lines += ["", "Replaced rows:", *notes] if notes else []
    lines += ["", "Checkpoints:"]
    lines += [f"- {name}, {run}: `{checkpoint[run]}`" for name, runs in STEP_A.items() for run in runs
              if run in checkpoint]
    return lines + [""]


def means_table(table: dict, run: str, ds: str, label: str) -> list[str]:
    keys = sorted((k for k in table if k[0] == run and k[2] == ds), key=lambda k: ref_order(k[1]))
    ours = {}
    for k in keys:
        for m, (v, _) in table[k]["mean"].items():
            if m in ours and abs(ours[m] - v) > 1e-12:
                raise ValueError(f"{run} {ds}: ours differs between references for {m}: {ours[m]} vs {v}")
            ours[m] = v
    lines = [f"Dataset means, {label} (reference rows: value (Δ); * = Δ beyond the {compare.B3_BAND_PP:.1f}-point "
             "band, orientation only):", "",
             row(["", *(SHORT[m] for m in compare.METRICS)]), row(["---"] * (len(compare.METRICS) + 1)),
             row(["ours (measured)", *(pct(ours[m]) if m in ours else "–" for m in compare.METRICS)])]
    for k in keys:
        nd = 1 if k[1] in PAPER_REFS else 2  # the paper prints one decimal
        mean = table[k]["mean"]
        lines.append(row([ref_label(k[1]), *(f"{pct(mean[m][1], nd)} {delta_cell(*mean[m], band=compare.B3_BAND_PP)}"
                                             if m in mean else "–" for m in compare.METRICS)]))
    return lines + [""]


def class_table(table: dict, run: str, ds: str, label: str) -> list[str]:
    key = authors_key(table, run, ds)
    if key is None or len(table[key]) <= 2:  # one class: its row would repeat the dataset means above
        return []
    t = table[key]
    lines = [f"Per class, {label}, against the authors' results files (ours / theirs (Δ), one decimal; * as above):",
             "", row(["Class", *(SHORT[m] for m in CLASS_METRICS)]), row(["---"] * (len(CLASS_METRICS) + 1))]
    for c in sorted(c for c in t if c != "mean"):
        lines.append(row([c, *(f"{pct(t[c][m][0], 1)} / {pct(t[c][m][1], 1)} "
                               f"{delta_cell(*t[c][m], nd=1, band=compare.B3_BAND_PP)}" if m in t[c] else "–"
                               for m in CLASS_METRICS)]))
    return lines + [""]


def section_b(table: dict, checkpoint: dict) -> list[str]:
    lines = ["## B. RADIO retrained by us (Step B)", "",
             "No pass rule (experiments/registry.yaml, B3-eval: a measurement). One training run per config, seed "
             "12, on Kaggle T4s (ledgers/RUNS.csv says how each run was made: split over two T4s by patch 0009 if "
             "the B1 gate passed, DECISIONS 2026-11-30). The band is for orientation only: one training run on "
             "other hardware is not expected to equal the authors' run. Gaps get hypotheses (section C), never "
             "retuning.", ""]
    def has(t: dict, run: str, ds: str) -> bool:
        return any(k[0] == run and k[2] == ds for k in t)

    for title, runs, settings in STEP_B:
        lines += [f"### {title}", "", settings, ""]
        measured = [r for r in runs if r in checkpoint]
        if not measured:
            lines += ["Not measured yet.", ""]
            continue
        def shown(r: str) -> str:  # the datasets this run's tables show (not those a later run replaces)
            return ", ".join(lab for ds, lab in DATASETS.items() if has(table, r, ds) and not replaced(table, r, ds))

        sets = [f"`{r}` ({shown(r)})" for r in measured if shown(r)]
        models = sorted({checkpoint[r] for r in measured if shown(r)})
        lines += [f"{'Run' if len(sets) == 1 else 'Runs'} {', '.join(sets)}; model "
                  f"{'; '.join(f'`{m}`' for m in models)}.", ""]
        for ds, label in DATASETS.items():
            run = run_for(table, measured, ds, has)
            if run is None:
                if ds in CORE:
                    lines += [f"{label}: not measured yet.", ""]
                continue
            lines += means_table(table, run, ds, label) + class_table(table, run, ds, label)
        notes = replacement_notes(table, measured)
        lines += ["Replaced rows:", *notes, ""] if notes else []
    return lines


def build(ledger: Path = LEDGER, existing: str | None = None) -> str:
    """The whole report: generated sections A and B, then MARK and the hand-written rest of `existing` (if any)."""
    table, checkpoint = load(ledger)
    generated = "\n".join([HEADER, *section_a(table, checkpoint), *section_b(table, checkpoint)])
    tail = existing.split(MARK, 1)[1] if existing and MARK in existing else SECTION_C
    return generated + "\n" + MARK + tail


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--out", type=Path, default=REPORT)
    args = parser.parse_args()
    args.out.write_text(build(args.ledger, args.out.read_text() if args.out.exists() else None))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
