"""Recompute the add-on rows of the saved V1 runs with the add-on's current settings (no GPU, no maps needed).

What: the enhancement runs keep every test photo's logit parts and residual features (raw/<dataset>__<class>.npz), so a
new choice of the add-on's signal and weight needs no new run. For each results folder in FOLDERS this script takes the
imported run (kaggle_v*/per_class.csv, never changed), rebuilds every add-on row's image score with the settings of
benchmark/kaggle/enhance/main.py (SIGNAL, LAM, ZT_SIGNAL, LAM_ZT), scores it with the shared evaluator and writes the
folder's per_class.csv. The pixel metrics stay: the add-on changes the image score only.
Check before writing: the same code with the settings of the original run must give back that run's own image metrics
(all of them, to 1e-6) and class-file SHA-256; otherwise nothing is written.
Usage: PYTHONPATH=src python benchmark/reapply_addon.py
"""

from __future__ import annotations

import csv
import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmark"))
from import_run import locate, staged_dir  # noqa: E402

from defectlens_bench.eval import compact  # noqa: E402
from defectlens_bench.eval.metrics import IMAGE_METRICS  # noqa: E402
from defectlens_bench.eval.score import ROW_FIELDS, load_testsets, score_file, write_csv  # noqa: E402

FOLDERS = ("enhance", "enhance_zeroshot", "enhance_liver")
FEW, ZT = "V1+addon-standard-draws", "V1+addon-transductive-k8"


def load_runner():
    spec = importlib.util.spec_from_file_location("bench_enhance_settings", ROOT / "benchmark/kaggle/enhance/main.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def column(raw: dict, feats: str, names: str, name: str, col=None) -> np.ndarray:
    """One residual feature (N,) as float64; col = the setting's column (few-shot)."""
    x = raw[feats] if col is None else raw[feats][:, col]
    return x[:, [str(n) for n in raw[names]].index(name)].astype(np.float64)


def base_logit(raw: dict, row: dict) -> tuple[np.ndarray, int | None]:
    """(V1's logit (N,), the setting's column in the few-shot arrays or None for the transductive setting)."""
    if row["variant"] == ZT:
        return raw["zt_parts"][:, 0] + raw["zt_parts"][:, 1], None
    col = [str(k) for k in raw["keys"]].index(f"{row['shots']}|{row['seed']}")
    return raw["parts"][:, col, 0].astype(np.float64) + raw["parts"][:, col, 1].astype(np.float64), col


def old_scores(raw: dict, row: dict) -> np.ndarray:
    """The settings of the imported runs (block 12; 0.5, or 0.25 / leave-one-out mean at k >= 2; transductive 0.5)."""
    logit, col = base_logit(raw, row)
    if col is None:
        return logit + 0.5 * column(raw, "zt_feats", "zt_names", "b12_top1")
    s = column(raw, "feats", "feat_names", "block12_top1", col)
    if row["shots"] == "1":
        return logit + 0.5 * s
    mu = dict(zip([str(x) for x in raw["mu_keys"]], [float(x) for x in raw["mu"]], strict=True))
    return logit + 0.25 * s / mu[f"{row['seed']}|{row['shots']}"]


def new_scores(raw: dict, row: dict, enh) -> tuple[np.ndarray, str]:
    logit, col = base_logit(raw, row)
    if col is None:
        return (logit + enh.LAM_ZT * column(raw, "zt_feats", "zt_names", enh.ZT_SIGNAL),
                f"V1 transductive logit + {enh.LAM_ZT} x {enh.ZT_SIGNAL}; pixel metrics = V1's (same maps)")
    return (logit + enh.LAM * column(raw, "feats", "feat_names", enh.SIGNAL, col),
            f"V1's logit + {enh.LAM} x {enh.SIGNAL}; pixel metrics = V1's (same maps)")


def rescore(raw: dict, row: dict, scores: np.ndarray, note: str, testsets, tmp: Path) -> dict:
    path = tmp / "class.npz"
    compact.save(path, [str(i) for i in raw["ids"]], np.asarray(scores, dtype=np.float64),
                 [int(x) for x in raw["labels"]], None)
    got = score_file(path, source=row["source"], variant=row["variant"], dataset=row["dataset"], cls=row["class"],
                     shots=int(row["shots"]), seed=row["seed"], note=note, testsets=testsets)
    return {**row, **{m: got[m] for m in IMAGE_METRICS}, "file_sha256": got["file_sha256"], "note": note}


def main() -> None:
    enh, testsets = load_runner(), load_testsets(ROOT / "benchmark/testsets")
    out: dict[str, list[dict]] = {}
    for name in FOLDERS:
        run = sorted((ROOT / "benchmark/results" / name).glob("kaggle_v*"))[-1]
        with open(ROOT / "benchmark/results" / name / "per_class.csv", newline="") as fh:
            current = list(csv.DictReader(fh))
        with open(run / "per_class.csv", newline="") as fh:
            key = ("variant", "dataset", "class", "shots", "seed")
            imported = {tuple(r[k] for k in key): r for r in csv.DictReader(fh)}
        cache: dict[str, dict] = {}
        rows = []
        with tempfile.TemporaryDirectory(prefix="reapply_") as tmp:
            for row in current:
                if row["variant"] not in (FEW, ZT):
                    rows.append(row)
                    continue
                if row["file"] not in cache:
                    f = locate(run, row["file"], staged_dir(run))
                    if f is None:
                        raise SystemExit(f"{name}: {row['file']} is not on this machine")
                    with np.load(f, allow_pickle=False) as z:
                        cache = {row["file"]: {k: z[k] for k in z.files if k not in ("maps", "zt_maps")}}
                raw, was = cache[row["file"]], imported[tuple(row[k] for k in key)]
                again = rescore(raw, was, old_scores(raw, was), was["note"], testsets, Path(tmp))
                off = [m for m in IMAGE_METRICS if was[m] and abs(float(again[m]) - float(was[m])) > 1e-6]
                if off or again["file_sha256"] != was["file_sha256"]:
                    raise SystemExit(f"{name} {row['variant']} {row['file']} {row['shots']}|{row['seed']}: the "
                                     f"original settings do not give back the run's row ({off})")
                rows.append(rescore(raw, row, *new_scores(raw, row, enh), testsets, Path(tmp)))
        out[name] = rows
        print(f"{name}: {sum(r['variant'] in (FEW, ZT) for r in rows)} add-on rows recomputed, {len(rows)} rows")
    for name, rows in out.items():
        write_csv(ROOT / "benchmark/results" / name / "per_class.csv", rows, ROW_FIELDS)


if __name__ == "__main__":
    main()
