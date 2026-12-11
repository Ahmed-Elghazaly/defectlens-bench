"""A3: compare one direction's evaluation outputs with the paper, per class and metric, and apply the pass rule.

Why: every number we report must sit next to the paper's value with its difference (AGENTS.md §1), and the
pass/fail rule was fixed before running (experiments/registry.yaml, A2-official-checkpoints): for each shot count
the dataset mean I-AUROC and P-AUPR within 1.0 point of Tables 1-2. The verdict uses the authors' own arithmetic
(mean over seeds of the 1-decimal per-seed values, as compute_fs_mean_std.py), i.e. like for like with the printed
numbers; unrounded values are kept alongside.
Paper names: our I-AP = paper I-AUPR, P-AP = P-AUPR, our 'Avg' row = paper 'mean' (KNOWLEDGE §2.3).
"""

import argparse
import csv
from pathlib import Path

import pandas as pd

from . import protocol

PAPER_METRIC = {"I-AUROC": "I-AUROC", "I-AP": "I-AUPR", "I-F1max": "I-F1max", "P-AUROC": "P-AUROC",
                "P-AP": "P-AUPR", "P-F1max": "P-F1max"}
PAPER_DATASET = {"mvtec": "MVTec", "visa": "VisA", "btad": "BTAD", "mpdd": "MPDD", "ksdd": "KSDD", "dtd": "DTD",
                 "br35h": "Br35H", "kvasir": "Kvasir", "endo": "Endo"}
# Supplementary per-class tables (reference/paper_numbers.csv): 13 MVTec, 14 VisA, 16 DTD, 17 MPDD, 20 BTAD, 21 KSDD.
PER_CLASS_TABLE = {"mvtec": "13", "visa": "14", "dtd": "16", "mpdd": "17", "btad": "20", "ksdd": "21",
                   "br35h": "22", "kvasir": "22", "endo": "22"}
# Table 22 lists each medical set as one row named "mean" (the set is its own only class)
CLASS_IS_MEAN = ("br35h", "kvasir", "endo")
TOLERANCE = 1.0  # points, registry A2-official-checkpoints
RESULT_COLUMNS = ["run_id", "checkpoint", "train_dataset", "test_dataset", "shots", "seed", "category", "metric",
                  "value", "paper_table", "paper_mean", "paper_pm", "delta", "notes"]


def our_values(root: Path, direction: str) -> pd.DataFrame:
    """Per (shots, category, metric): authors-way mean (of 1-decimal values), unrounded mean, sample std, seeds."""
    dataset = protocol.DIRECTIONS[direction].test
    rows = []
    for k, seeds in protocol.SHOT_SEEDS.items():
        for s in seeds:
            folder = root / direction / f"{k}shot_seed{s}"
            full = pd.read_csv(folder / f"{protocol.log_stem(dataset, s, k)}_metrics_full.csv")
            rounded = pd.read_csv(folder / f"{dataset}_{s}seed_{k}shot.csv")
            for (_, f), (_, r) in zip(full.iterrows(), rounded.iterrows()):
                for metric in PAPER_METRIC:
                    if metric in full.columns:
                        rows.append({"shots": k, "seed": s, "category": "mean" if f["Name"] == "Avg" else f["Name"],
                                     "metric": metric, "full": f[metric], "rounded": r[metric]})
    df = pd.DataFrame(rows)
    return (df.groupby(["shots", "category", "metric"], sort=False)
              .agg(authors_mean=("rounded", "mean"), full_mean=("full", "mean"), full_std=("full", "std"),
                   n_seeds=("seed", "count")).reset_index())


def paper_values(paper_csv: Path, dataset: str) -> pd.DataFrame:
    """AdaptCLIP rows of Tables 1-2 (dataset means), 13/14 (per class) and 5 (ablation one-shot) for `dataset`."""
    p = pd.read_csv(paper_csv, dtype=str)
    p = p[(p["dataset"] == PAPER_DATASET[dataset]) & p["method"].isin(["AdaptCLIP", "AdaptCLIP-Zero"])
          & p["table"].isin(["1", "2", "5", PER_CLASS_TABLE[dataset]])].copy()
    p["shots"] = p["shots"].astype(int)
    p["mean"] = p["mean"].astype(float)
    return p


def compare(root: Path, direction: str, paper_csv: Path, run_id: str, checkpoint: str) -> tuple[list[dict], dict]:
    """RESULTS.csv rows (ours next to the paper) and the pass-rule verdict per shot count."""
    d = protocol.DIRECTIONS[direction]
    ours = our_values(root, direction)
    if d.test in CLASS_IS_MEAN:
        ours["category"] = "mean"
    paper = paper_values(paper_csv, d.test)
    rows, verdict = [], {}
    for _, o in ours.iterrows():
        pm = PAPER_METRIC[o["metric"]]
        match = paper[(paper["table"] == PER_CLASS_TABLE[d.test]) & (paper["shots"] == o["shots"])
                      & (paper["category"] == o["category"]) & (paper["metric"] == pm)]
        ref = match.iloc[0] if len(match) == 1 else None
        rows.append({"run_id": run_id, "checkpoint": checkpoint, "train_dataset": d.train, "test_dataset": d.test,
                     "shots": o["shots"], "seed": "mean" if o["n_seeds"] > 1 else "10", "category": o["category"],
                     "metric": pm, "value": round(o["full_mean"], 4),
                     "paper_table": PER_CLASS_TABLE[d.test] if ref is not None else "",
                     "paper_mean": ref["mean"] if ref is not None else "",
                     "paper_pm": ref["pm"] if ref is not None and isinstance(ref["pm"], str) else "",
                     "delta": round(o["full_mean"] - ref["mean"], 4) if ref is not None else "",
                     "notes": f"authors-way mean {o['authors_mean']:.2f}; full std {o['full_std']:.3f}; "
                              f"{o['n_seeds']} seed(s)"})
    # a one-class dataset (KSDD) has no 'Avg' row: its dataset mean is that class (Tables 1-2 = Table 21)
    classes = set(ours["category"]) - {"mean"}
    mean_name = "mean" if "mean" in set(ours["category"]) or len(classes) != 1 else classes.pop()
    for k in protocol.SHOT_SEEDS:
        verdict[k] = {}
        for metric, table in (("I-AUROC", "1"), ("P-AP", "2")):
            if metric not in set(ours["metric"]):  # medical sets: only image or only pixel metrics are defined
                continue
            o = ours[(ours["shots"] == k) & (ours["category"] == mean_name) & (ours["metric"] == metric)].iloc[0]
            ref = paper[(paper["table"] == table) & (paper["shots"] == k) & (paper["category"] == "mean")
                        & (paper["metric"] == PAPER_METRIC[metric])].iloc[0]
            delta = round(o["authors_mean"], 1) - ref["mean"]
            verdict[k][PAPER_METRIC[metric]] = {"ours": round(float(o["authors_mean"]), 1), "paper": float(ref["mean"]),
                                                "delta": round(float(delta), 1),
                                                "pass": bool(abs(delta) <= TOLERANCE + 1e-9)}
        if k == 1:  # the ablation tables print other one-shot values (KNOWLEDGE §1.3): report which we are near
            for metric in ("I-AUROC", "P-AP"):
                ref5 = paper[(paper["table"] == "5") & (paper["shots"] == 1) & (paper["metric"] == PAPER_METRIC[metric])]
                if len(ref5):
                    verdict[k][PAPER_METRIC[metric]]["table5"] = float(ref5.iloc[0]["mean"])
    verdict["pass"] = all(v["pass"] for k in protocol.SHOT_SEEDS for v in verdict[k].values())
    return rows, verdict


def append_results(rows: list[dict], results_csv: Path) -> None:
    """Append rows to ledgers/RESULTS.csv in its column order."""
    with open(results_csv, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=RESULT_COLUMNS).writerows(rows)


def main() -> None:
    """CLI: python -m adaptclip_repro.compare --root outputs/<run>/A2 --direction mvtec2visa --run-id ..."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--direction", required=True, choices=sorted(protocol.DIRECTIONS))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--paper", type=Path, default=Path("reference/paper_numbers.csv"))
    parser.add_argument("--results", type=Path, help="append the rows to this RESULTS.csv")
    args = parser.parse_args()
    rows, verdict = compare(args.root, args.direction, args.paper, args.run_id, args.checkpoint)
    if args.results:
        append_results(rows, args.results)
    import json  # noqa: PLC0415

    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()
