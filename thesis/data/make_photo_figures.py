"""Draw the thesis figures that show real photos and anomaly maps (examples chosen by pick_examples.py).

Figures (thesis/figures/):
  comparison_grid.pdf   one typical photo of five datasets, every method's map (few-shot at k = 1, draw seed 10)
  comparison_fail.pdf   two clear failures of our model, same columns
  shots_progress.pdf    our model at k = 0, 1, 4 next to SubspaceAD at k = 1, 4
  compare_block.pdf     what the compare block sees on the typical photos (traces of the ablation notebook "views")
  brain_references.pdf  a defective BrainMRI photo and its 8 transductive references
How a map is drawn: the photo in grey, the map as red on top (more red = higher score). Scores of different methods have
different ranges, so each method's maps of a class are scaled once for the whole class, never per photo: 0 = the median
over the class's normal test photos, 1 = the 99.5th percentile over all its test photos. The number under a map is its
pixel AP on that photo against the 256 px mask; the blue outline is the mask.
Check before drawing: the pixel AUROC of every map file used here must equal the benchmark's row of that class (1e-3
points). SubspaceAD's saved maps come from the run with AdaptCLIP's rotation key (R-standard-draws); its rows are used.
Photos: STAGING/thesis/figure_pack (benchmark/kaggle/figure_pack; dataset photos are not in git).
Usage: PYTHONPATH=src python thesis/data/make_photo_figures.py [--check]
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "thesis/data")]
import pick_examples as pe  # noqa: E402

from defectlens_bench.eval import compact  # noqa: E402
from defectlens_bench.eval.metrics import pixel_metrics  # noqa: E402
from defectlens_bench.eval.score import norm_id  # noqa: E402

STAGING = ROOT.parent / "defectlens-bench-artifacts"
MAPS = STAGING / "thesis/maps"
PACK = STAGING / "thesis/figure_pack"
TRACE = STAGING / "benchmark/results/ablation_views/trace"
RED, BLUE = (0.80, 0.12, 0.10), "#1f5fbf"
ADAPT = {"mvtec": "visa2mvtec", "visa": "mvtec2visa", "mpdd": "mvtec2mpdd", "btad": "mvtec2btad"}
RESULTS = STAGING / "benchmark/results"


def source(method: str, ds: str, c: str, k: int) -> tuple[Path, str, str]:
    """(map file, the benchmark results folder, the variant) of a method at k references (draw seed 10)."""
    if method == "adaptclip":
        v = "retrain-b2-seed10-aux-" + ("visa" if ds == "mvtec" else "mvtec")
        if ds == "liver_ct":
            return RESULTS / f"adaptclip_gap/kaggle_v1/mvtec2liver_ct/maps/{k}shot_seed10/{c}.npz", "adaptclip", v
        return MAPS / f"adaptclip/P7/{ADAPT[ds]}/maps/{k}shot_seed10/{c}.npz", "adaptclip", v
    if method == "subspacead":
        if ds == "liver_ct":
            return (RESULTS / f"subspacead_liver/kaggle_v1/maps/R-standard-draws/{ds}/{k}shot_seed10/{c}.npz",
                    "subspacead", "R-standard-draws")
        return (MAPS / f"subspacead/subspacead/maps/R-standard-draws/{ds}/{k}shot_seed10/{c}.npz", "subspacead",
                "R-standard-draws")
    if method == "vfm":
        if ds == "liver_ct":
            return RESULTS / f"anomalyvfm_liver/kaggle_v1/maps/released/{ds}/{c}.npz", "anomalyvfm", "released-radio"
        folder = {"mvtec": "mvtec_ad"}.get(ds, ds)
        return (STAGING / f"enhancements/outputs/enhance/p7maps/maps/released/{folder}/{c}.npz", "anomalyvfm",
                "released-radio")
    raise ValueError(method)


def class_maps(method: str, ds: str, c: str, k: int) -> tuple[np.ndarray, list[str], np.ndarray, str, str]:
    """(maps (N, 256, 256) float16 as the evaluator scored them, normalized ids, labels, benchmark source, variant)."""
    if method == "ref":
        z = pe.raw_file(ds, c)
        maps = pe.upsample(z["maps"][[str(x) for x in z["maps_keys"]].index("0|" if k == 0 else f"{k}|10")])
        return compact.to_float16(maps)[0], [norm_id(str(i), ds) for i in z["ids"]], z["labels"], "enhancements", \
            "V1-k0" if k == 0 else "V1-standard-draws"
    path, src, variant = source(method, ds, c, k)
    d = compact.load(path)
    return d["maps"], [norm_id(str(i), ds) for i in d["ids"]], d["labels"], src, variant


def bench_rows() -> dict:
    out = {}
    for f in sorted((ROOT / "benchmark/results").glob("*/per_class.csv")):
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                out[(r["source"], r["variant"], r["dataset"], r["class"], int(r["shots"]), str(r["seed"]))] = r
    return out


class Panels:
    """The maps of the chosen photos, scaled per class; every map file is checked once against its benchmark row."""

    def __init__(self, wanted: dict[tuple[str, str], list[str]]):
        """wanted: (dataset, class) -> the photos to keep (whole classes would not fit in memory)."""
        self.store, self.rows, self.cache, self.report = pe.mask_store(), bench_rows(), {}, []
        self.wanted = wanted

    def load(self, method: str, ds: str, c: str, k: int) -> dict:
        """{photo id: (map in [0, 1], pixel AP, mask)} of one map file."""
        key = (method, ds, c, k)
        if key not in self.cache:
            maps, ids, labels, src, variant = class_maps(*key)
            masks = self.store.masks_for(ds, c, ids)
            seeds = {s for (a, v, d, cl, sh, s) in self.rows if (a, v, d, cl, sh) == (src, variant, ds, c, k)}
            row = self.rows.get((src, variant, ds, c, k, "10" if "10" in seeds else next(iter(seeds), "")))
            self.report.append((*key, variant, pixel_metrics(maps, masks)["P-AUROC"] if row else math.nan,
                                float(row["P-AUROC"]) if row else math.nan))
            lo = float(np.median(maps[np.asarray(labels) == 0].astype(np.float32)))
            hi = float(np.percentile(maps.astype(np.float32), 99.5))
            self.cache[key] = {}
            for image in self.wanted[(ds, c)]:
                i = ids.index(norm_id(image, ds))
                m = maps[i].astype(np.float32)
                self.cache[key][image] = (np.clip((m - lo) / (hi - lo), 0, 1), pe.average_precision(m, masks[i]),
                                          masks[i])
        return self.cache[key]

    def get(self, method: str, ds: str, c: str, k: int, image: str):
        return self.load(method, ds, c, k)[image]


COLUMNS = [("adaptclip", 1), ("subspacead", 1), ("vfm", 0), ("ref", 0), ("ref", 1)]


def check(panels: Panels, examples: list[dict], only: tuple = ()) -> bool:
    """Load every map of the figures and compare its pixel AUROC with the benchmark; prints one line per file."""
    for g in [g for g in examples if not only or g["class"] in only]:
        for method, k in [*COLUMNS, ("ref", 4), ("subspacead", 4)]:
            if g["what"] == "failure" and k == 4:
                continue
            panels.load(method, g["dataset"], g["class"], k)
    ok = True
    for method, ds, c, k, variant, got, want in panels.report:
        good = abs(got - want) <= 1e-3
        ok &= good
        print(f"{'ok ' if good else 'BAD'} {method:10s} {ds:9s} {c:14s} k={k} {variant:28s} {got:.4f} {want:.4f}")
    return ok


def main() -> None:
    ex = json.loads((ROOT / "thesis/data/examples.json").read_text())
    panels = Panels({(g["dataset"], g["class"]): [g["id"]] for g in ex["grid"]})
    if not check(panels, ex["grid"]):
        raise SystemExit("a map file does not match the benchmark row")
    if "--check" in sys.argv:
        return
    import photo_layout

    photo_layout.draw_all(panels, ex, PACK, TRACE, ROOT / "thesis/figures", COLUMNS, RED, BLUE)


if __name__ == "__main__":
    main()
