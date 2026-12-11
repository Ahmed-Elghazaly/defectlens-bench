"""Turn test.py outputs into the authors' CSVs and mean ± std, using the authors' own (patched) helper code.

Why: the paper's tables come from the logged 1-decimal table -> tools/parse_results_log.py -> per-seed CSV ->
tools/compute_fs_mean_std.py (mean and sample std of ROUNDED values; KNOWLEDGE §2.4 item 14). Running those exact
functions reproduces the authors' arithmetic; the full-precision path (patch 0002 CSVs) is kept alongside.
"""

import importlib.util
from pathlib import Path

import pandas as pd


def load_upstream_tool(upstream: Path, name: str):
    """Import upstream tools/<name>.py by file path (the tools package __init__ pulls in cv2, torch, metrics)."""
    spec = importlib.util.spec_from_file_location(f"upstream_tools_{name}", upstream / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def official_csv(upstream: Path, log_file: Path, out_csv: Path) -> None:
    """The authors' log -> CSV step (1-decimal values, their 'Avg' row kept), exactly as parse_results_log does it."""
    parser = load_upstream_tool(upstream, "parse_results_log")
    headers, rows = parser.parse_log_file(str(log_file))
    if not headers:
        raise ValueError(f"no result table found in {log_file}")
    if not parser.write_to_csv(headers, rows, str(out_csv)):
        raise OSError(f"could not write {out_csv}")


def official_mean_std(upstream: Path, csv_files: list[Path]) -> pd.DataFrame:
    """The authors' aggregation over seeds: 'mean ± std' strings, both rounded to 1 decimal (needs patch 0003)."""
    tool = load_upstream_tool(upstream, "compute_fs_mean_std")
    common = {p.parent for p in csv_files}
    if len(common) != 1:
        raise ValueError("aggregate_csv_metrics takes one folder; copy the per-seed CSVs into one folder first")
    return tool.aggregate_csv_metrics(common.pop(), [p.name for p in csv_files], preserve_order=True)


def full_mean_std(csv_files: list[Path]) -> pd.DataFrame:
    """Unrounded mean and sample std (ddof=1, as pandas and the authors use) of the full-precision CSVs."""
    combined = pd.concat([pd.read_csv(p) for p in csv_files], ignore_index=True)
    order = combined["Name"].drop_duplicates().tolist()
    grouped = combined.groupby("Name", sort=False)
    out = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=1).add_suffix("_std"))
    return out.reindex(order).reset_index()


def compare_runs(a: Path, b: Path, dataset: str, shots: int, seed: int) -> list[str]:
    """Differences between two evaluations of the same setting (empty list = identical where it matters).

    Compared byte for byte: the unrounded metric table, the per-image scores (paths excepted only if the two runs
    used different data roots: they must not) and the reference list; and the official 1-decimal table lines of the
    logs. Used by the G2 gate: single-pass vs official test.py, patched vs unpatched evaluator.
    """
    stem = f"{dataset}_{seed}seed_{shots}shot_test"
    names = [f"{stem}_metrics_full.csv", f"{stem}_image_scores.csv"] + ([f"{stem}_prompts.txt"] if shots else [])
    problems = []
    for name in names:
        fa, fb = a / name, b / name
        if not (fa.is_file() and fb.is_file()):
            problems.append(f"missing {name} in {'first' if not fa.is_file() else 'second'} run")
        elif fa.read_bytes() != fb.read_bytes():
            problems.append(f"{name} differs")
    def table(path: Path) -> list[str]:  # the result rows of the logged table, without timestamps
        return [line for line in path.read_text().splitlines() if line.startswith("|")]
    la, lb = a / f"{stem}_log.txt", b / f"{stem}_log.txt"
    if la.is_file() and lb.is_file() and table(la) != table(lb):
        problems.append("logged tables differ")
    return problems
