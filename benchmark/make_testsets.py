"""Write benchmark/testsets/<dataset>.csv: the canonical test set of every dataset (class, image id, label).

Sources:
  - default: AnomalyVFM's released-checkpoint run (benchmark/results/p7_maps/kaggle_v3/ids.csv), whose loaders read
    the authors' data copies with the expected counts on 17 sets (methods/anomalyvfm/docs/REPORT.md C.4-C.5);
  - KSDD labels: the dataset's own (52 defective of 399, as MRAD has them). AnomalyVFM derives a label from the mask
    after resizing it to 96 x 96, which turns 2 small defects 'normal' (REPORT C.4); its ids are kept;
  - Liver CT: MRAD's stage-2 scores (the only method that ran it).
Every list is checked against the normal / anomalous counts of ledgers/DATASETS.csv before it is written.
Usage: PYTHONPATH=src python benchmark/make_testsets.py
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from defectlens_bench.eval.protocol import canonical, norm_id  # noqa: E402
from defectlens_bench.eval.score import write_csv  # noqa: E402

IDS = ROOT / "benchmark/results/p7_maps/kaggle_v3/ids.csv"
MRAD = ROOT / "methods/mrad/results/2_benchmark_18datasets/eval_all_heads_consolidated/datasets"


def mrad_labels(folder: str) -> dict[str, int]:
    rows = json.loads((MRAD / folder / "scores_mrad_clip.json").read_text())
    ds, _ = canonical(folder, rows[0]["cls"])
    return {norm_id(r["img_path"], ds): int(r["label"]) for r in rows}


def main() -> None:
    path = IDS if IDS.exists() else ROOT.parent / "defectlens-bench-artifacts" / IDS.relative_to(ROOT)
    sets: dict[str, dict[str, dict[str, int]]] = defaultdict(dict)
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if (r["source"], r["variant"]) == ("anomalyvfm", "released-radio"):
                ds, cls = canonical(r["dataset"], r["class"])
                cid = norm_id(r["id"], ds)
                if cid in sets[ds].setdefault(cls, {}):
                    raise SystemExit(f"{ds}/{cls}: id {cid} twice under the id rule")
                sets[ds][cls][cid] = int(r["label"])
    true = mrad_labels("sdd")
    if set(true) != set(sets["ksdd"]["ksdd"]):
        raise SystemExit("KSDD: MRAD's and AnomalyVFM's image ids differ")
    sets["ksdd"]["ksdd"] = true
    sets["liver_ct"] = {"liver_ct": mrad_labels("liver_ct")}
    with open(ROOT / "ledgers/DATASETS.csv", newline="") as fh:
        expect = {r["dataset"]: r for r in csv.DictReader(fh)}
    for ds, classes in sorted(sets.items()):
        n_anom = sum(sum(c.values()) for c in classes.values())
        n_norm = sum(len(c) for c in classes.values()) - n_anom
        e = expect[ds]
        if e["test_normal"].isdigit() and (n_norm, n_anom) != (int(e["test_normal"]), int(e["test_anomalous"])):
            raise SystemExit(f"{ds}: {n_norm} normal / {n_anom} anomalous, ledger says {e['test_normal']} / "
                             f"{e['test_anomalous']}")
        rows = [{"class": cls, "id": i, "label": lab}
                for cls in sorted(classes) for i, lab in sorted(classes[cls].items())]
        write_csv(ROOT / "benchmark/testsets" / f"{ds}.csv", rows, ["class", "id", "label"])
        print(f"{ds}: {len(classes)} classes, {n_norm} normal + {n_anom} anomalous (ledger agrees)")


if __name__ == "__main__":
    main()
