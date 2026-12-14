"""Turn the image scores each method saved (no maps) into compact class files plus a jobs list for score.py.

What: reads
  AdaptCLIP  methods/adaptclip/outputs/gpu9-v2/P7/<aux>2<target>/<k>shot_seed<s>/*_test_image_scores.csv
             (only few-shot seeds 20 and 30: 0-shot and seed 10 have saved maps and are scored by rescore_p7)
  MRAD       stage 2: results/2_benchmark_18datasets/eval_all_heads_consolidated/datasets/<ds>/scores_mrad_*.json
             stage 3: results/3_improvements/final_eval/datasets/<ds>/scores_mrad_{ft,clip}.json
  SubspaceAD results/<run>/results_full*/per_item_all.parquet (a big file: fetched from the artifact store)
and writes OUT/<source>/<variant>/<dataset>/<k>shot_seed<s>/<class>.npz (ids, scores, labels; no maps) and
OUT/jobs.csv. Pixel metrics of these rows are left empty with the reason "maps not saved".
Why: image metrics of every saved run can be re-scored at once; maps are needed only for pixel metrics.
Usage: PYTHONPATH=src python benchmark/adapters/image_scores.py OUT
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STAGING = ROOT.parent / "defectlens-bench-artifacts"
sys.path.insert(0, str(ROOT / "src"))
from defectlens_bench.eval import compact  # noqa: E402

JOB_FIELDS = ["path", "source", "variant", "dataset", "class", "shots", "seed", "note"]
TEST_SET_REFS = {"headct", "brainmri", "br35h"}


def repo_or_staging(rel: str) -> Path:
    p = ROOT / rel
    return p if p.exists() else STAGING / rel


def adaptclip() -> list[dict]:
    out = []
    p7 = ROOT / "methods/adaptclip/outputs/gpu9-v2/P7"
    for f in sorted(p7.glob("*2*/*shot_seed*/*_test_image_scores.csv")):
        aux, target = f.parent.parent.name.split("2", 1)
        shots, seed = map(int, re.fullmatch(r"(\d+)shot_seed(\d+)", f.parent.name).groups())
        if shots == 0 or seed == 10:
            continue
        note = f"our B2 checkpoint (seed 10, epoch 15) trained on {aux}"
        if target in TEST_SET_REFS:
            note += "; references from the test set (no train split)"
        if target == "ksdd":
            note += "; KSDD as 340 strips (AdaCLIP's sdd-pre.py, its paper's protocol)"
        with open(f, newline="") as fh:
            rows = list(csv.DictReader(fh))
        for cls, rs in _by(rows, "cls_name").items():
            strips = "-340strips" if target == "ksdd" else ""  # not the canonical 399 images: its own variant
            out.append({"source": "adaptclip", "variant": f"retrain-b2-seed10-aux-{aux}{strips}", "dataset": target,
                        "class": cls, "shots": shots, "seed": str(seed), "note": note,
                        "ids": [r["img_path"] for r in rs], "scores": [float(r["score"]) for r in rs],
                        "labels": [int(r["label"]) for r in rs]})
    return out


def mrad() -> list[dict]:
    out = []
    base = ROOT / "methods/mrad/results"
    stages = [("2_benchmark_18datasets/eval_all_heads_consolidated/datasets", "stage1-models-{head}",
               "stage-1 models (seed 111) re-scored in stage 2; trained on MVTec AD for VisA, on VisA otherwise"),
              ("3_improvements/final_eval/datasets", "stage3-{head}-plus",
               "stage-3 improved model (paper protocol + horizontal-flip test-time augmentation)")]
    for folder, variant, note in stages:
        for f in sorted((base / folder).glob("*/scores_mrad_*.json")):
            head = f.stem.split("_")[-1]
            if folder.startswith("3_") and head == "tf":
                continue
            rows = json.loads(f.read_text())
            for cls, rs in _by(rows, "cls").items():
                out.append({"source": "mrad", "variant": variant.format(head=head), "dataset": f.parent.name,
                            "class": cls, "shots": 0, "seed": "0", "note": note,
                            "ids": [r["img_path"] for r in rs], "scores": [float(r["score"]) for r in rs],
                            "labels": [int(r["label"]) for r in rs]})
    return out


def subspacead() -> list[dict]:
    import pandas as pd

    out = []
    runs = {"industrial_6datasets/results_full": "", "medical_9datasets/results_other_full": "",
            "ksdd2_dagm/results_full": "ksdd2_dagm run"}
    for run, tag in runs.items():
        df = pd.read_parquet(repo_or_staging(f"methods/subspacead/results/{run}/per_item_all.parquet"))
        for (ds, cls, regime, shot, seed), g in df.groupby(["dataset", "category", "regime", "shot", "seed"]):
            if regime == "R":
                variant = "R-own-draws"
                note = "few-shot with its own reference draws (seeds 0-4), not the standard draws"
                if ds in TEST_SET_REFS:
                    note += "; references from the test set (no train split)"
            else:
                variant, note = "T-batch-zero-shot", "batch zero-shot: PCA fitted on the unlabeled test set"
            if ds == "ksdd2" and tag:  # the second KSDD2 run: same test ids, resized copy -> its own variant
                variant += "-512px-copy"
                note += "; KSDD2 512-px resized copy (official split), not the official release"
            out.append({"source": "subspacead", "variant": variant, "dataset": ds, "class": cls,
                        "shots": int(shot), "seed": str(seed), "note": note,
                        "ids": g["rel_path"].tolist(), "scores": g["image_score"].astype(float).tolist(),
                        "labels": g["label"].astype(int).tolist()})
    return out


def _by(rows: list[dict], key: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        out[str(r[key])].append(r)
    return out


def main(out_dir: Path) -> None:
    jobs = []
    for rec in adaptclip() + mrad() + subspacead():
        path = (out_dir / rec["source"] / rec["variant"] / rec["dataset"] / f"{rec['shots']}shot_seed{rec['seed']}"
                / f"{rec['class'].replace('/', '_').replace(' ', '_')}.npz")
        if path.exists():
            raise SystemExit(f"two groups write {path}")
        compact.save(path, rec["ids"], np.asarray(rec["scores"]), np.asarray(rec["labels"]))
        jobs.append({"path": str(path), **{k: rec[k] for k in JOB_FIELDS if k != "path"}})
    with open(out_dir / "jobs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=JOB_FIELDS)
        w.writeheader()
        w.writerows(jobs)
    from collections import Counter

    print(len(jobs), "class files;", dict(Counter((j["source"], j["variant"]) for j in jobs)))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
