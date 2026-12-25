"""Import the arms of a finished ablation notebook (benchmark/kaggle/ablation) and check them against known results.

What: DOWNLOAD/ablation/ holds one folder per arm (per_class.csv, summary.csv, raw/<dataset>__<class>.npz; trained arms
also train_log.csv and v1_trainable.pt) and one RUN.json. For each arm this script
  1. checks the run: the arm is in RUN.json with its row count; every core class has its rows; a trained arm's losses
     are finite, and at the first step equal V1's unless the arm has its own training seed (EXP-A2's stop rule);
  2. checks its k = 0 rows where they are known: ref-rot1 = the benchmark's V1 rows (same weights, no reference), vfm
     and vfm-code within 0.1 image AUROC per dataset of the P7 rows of the same checkpoint (EXP-A1's stop rule);
  3. imports it with import_run.py as benchmark/results/ablation_<arm>/.
The raw files are imported without their maps (about 1 GB per arm; the pixel metrics are already in per_class.csv, and
the maps stay in the Kaggle output). build_table.py leaves the ablation_ folders out of the benchmark's own tables.
Usage: PYTHONPATH=src python benchmark/import_ablation.py DOWNLOAD --kernel OWNER/SLUG --version N
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark"))
import import_run  # noqa: E402

CORE = {"mvtec": 15, "visa": 12, "mpdd": 6, "btad": 3, "dtd_synthetic": 12, "ksdd2": 1}
FIRST_LOSS = 2.256040334701538  # V1's (benchmark/kaggle/ablation/main.py)
P7 = {"vfm": "released-radio", "vfm-code": "retrain-code-seed12"}  # results/p7_maps: the same checkpoints at k = 0
SILENT = ("vfm", "vfm-code")
METRICS = ("I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "AUPRO@30")


def read(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def expected_rows(arm: str) -> int:
    """Rows per class: k = 0; per standard draw the add-on's row and, unless the compare block is silent, the model's
    own; the seed arms also the transductive pair."""
    return 1 + 9 * (1 if arm in SILENT else 2) + (2 if arm in ("ref-s13", "ref-s14") else 0)


def check_rows(arm: str, rows: list[dict], stated: int) -> None:
    n = expected_rows(arm)
    if len(rows) != stated or len(rows) != n * sum(CORE.values()):
        raise SystemExit(f"{arm}: {len(rows)} rows, RUN.json says {stated}, {n * sum(CORE.values())} expected")
    per: dict[tuple, int] = {}
    for r in rows:
        per[(r["dataset"], r["class"])] = per.get((r["dataset"], r["class"]), 0) + 1
    got = {d: sum(k[0] == d for k in per) for d in CORE}
    if got != CORE or set(per.values()) != {n}:
        raise SystemExit(f"{arm}: classes {got}, rows per class {sorted(set(per.values()))}")


def check_training(arm: str, log: Path) -> float:
    rows = read(log)
    losses = [float(r["loss"]) for r in rows]
    if len(losses) != 200 or not all(map(math.isfinite, losses)):
        raise SystemExit(f"{arm}: {len(losses)} steps, or a loss that is not finite")
    if arm not in ("ref-s13", "ref-s14") and abs(losses[0] - FIRST_LOSS) > 1e-6:
        raise SystemExit(f"{arm}: first loss {losses[0]}, V1's {FIRST_LOSS}")
    return losses[0]


def check_k0(arm: str, rows: list[dict], known: list[dict], per_class: float | None, per_dataset: float) -> str:
    """Compare k = 0 image and pixel rows with known ones; per_class None: only the dataset means are compared."""
    mine = {(r["dataset"], r["class"]): r for r in rows if r["shots"] == "0" and "transductive" not in r["variant"]}
    want = {(r["dataset"], r["class"]): r for r in known if (r["dataset"], r["class"]) in mine}
    if set(mine) != set(want):
        raise SystemExit(f"{arm}: {len(set(mine) - set(want))} classes without a known k = 0 row")
    worst = {}
    for m in METRICS:
        d = {k: float(mine[k][m]) - float(want[k][m]) for k in mine}
        if per_class is not None and max(map(abs, d.values())) > per_class:
            k = max(d, key=lambda k: abs(d[k]))
            raise SystemExit(f"{arm}: {m} of {k} differs by {d[k]:+.4f} from the known row")
        worst[m] = max((np.mean([v for k, v in d.items() if k[0] == ds]) for ds in CORE), key=abs)
    if abs(worst["I-AUROC"]) > per_dataset:
        raise SystemExit(f"{arm}: image AUROC of a dataset differs by {worst['I-AUROC']:+.3f} at k = 0 (stop rule)")
    return ", ".join(f"{m} {v:+.4f}" for m, v in worst.items())


def slim(src: Path, dest: Path) -> None:
    """The arm's folder without the maps inside its raw files."""
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("raw"))
    (dest / "raw").mkdir()
    for f in sorted((src / "raw").glob("*.npz")):
        with np.load(f, allow_pickle=False) as z:
            np.savez_compressed(dest / "raw" / f.name, **{k: z[k] for k in z.files if k not in ("maps", "zt_maps")})


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("download", type=Path)
    ap.add_argument("--kernel", required=True)
    ap.add_argument("--version", required=True, type=int)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    src = a.download.expanduser().resolve() / "ablation"
    run = json.loads((src / "RUN.json").read_text())
    if run["smoke"] or set(run["results"]) != set(run["arms"]):
        raise SystemExit(f"a smoke run, or arms without results: {sorted(run['arms'])} / {sorted(run['results'])}")
    results = ROOT / "benchmark/results"
    for arm in run["arms"]:
        rows = read(src / arm / "per_class.csv")
        check_rows(arm, rows, run["results"][arm]["rows"])
        if "train" in run["arms"][arm]:
            print(f"{arm}: 200 finite losses, the first {check_training(arm, src / arm / 'train_log.csv'):.6f}")
        if arm == "ref-rot1":
            known = [r for r in read(results / "enhance/per_class.csv") if r["variant"] == "V1-k0"]
            print(f"{arm}: k = 0 against V1: {check_k0(arm, rows, known, 1e-3, 1e-3)}")
        elif arm in SILENT:
            known = [r for r in read(results / "p7_maps/per_class.csv")
                     if (r["source"], r["variant"], r["shots"]) == ("anomalyvfm", P7[arm], "0")]
            print(f"{arm}: k = 0 against P7, largest dataset difference: {check_k0(arm, rows, known, None, 0.1)}")
        if a.check_only:
            continue
        with tempfile.TemporaryDirectory(prefix="ablation_") as tmp:
            folder = Path(tmp) / arm
            slim(src / arm, folder)
            shutil.copy2(src / "RUN.json", folder / "RUN.json")
            import_run.main([f"ablation_{arm}", str(folder), "--kernel", a.kernel, "--version", str(a.version)])


if __name__ == "__main__":
    main(sys.argv[1:])
