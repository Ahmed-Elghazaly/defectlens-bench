"""Prepare the MVTec AD and VisA test sets in the layout AnomalyVFM's loaders read, and prove the loaders read them.

Why: Step A and B evaluate on these two sets (K§3.3). The archives are AdaptCLIP-Repro's hash-checked official
downloads (attached read-only, DECISIONS 2026-11-29). Only the test images and masks are kept (the loaders glob
<cls>/test/*/* and read masks from ground_truth/). Counts are checked against the official numbers, then every test
sample is read through the official dataset classes (labels from the path, masks by the loaders' own str.replace
rule), so a layout or path mistake shows up on CPU, not in a GPU session.
"""

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

from .visa import check_data_root

MVTEC_CLASSES = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill", "screw",
                 "tile", "toothbrush", "transistor", "wood", "zipper"]  # datasets/dataset.py
MVTEC_TEST = {"good": 467, "defective": 1258}  # official MVTec AD test split (PLAN D3)
# AdaptCLIP-Repro's data notebook output (kind "adaptclip-repro-data"; K§3.3): path, bytes, SHA-256
ARCHIVES = {
    "mvtec": ("mvtec/mvtec_anomaly_detection.tar.xz", 5_264_982_680,
              "cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d"),
    "visa": ("visa/VisA_20220922.tar", 1_929_840_640, "2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362"),
    "visa_split": ("visa/split_csv/1cls.csv", 660_329, "a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995"),
}


def find_root(extracted: Path, marker: str) -> Path:
    """The folder under `extracted` that contains `marker` (e.g. 'bottle/ground_truth'); exactly one must exist."""
    hits = [p for p in extracted.rglob(Path(marker).name) if p.is_dir() and p.as_posix().endswith(marker)]
    if len(hits) != 1:
        raise RuntimeError(f"expected one {marker} under {extracted}, found {hits}")
    return Path(str(hits[0])[: -len(marker)].rstrip("/"))


def mvtec_test_counts(root: Path) -> dict[str, Counter]:
    """class -> test 'good' / 'defective' counts; raises if a defective image has no mask."""
    out = {}
    for cls in MVTEC_CLASSES:
        c = Counter()
        for img in sorted((root / cls / "test").glob("*/*.png")):
            if img.parent.name == "good":
                c["good"] += 1
                continue
            c["defective"] += 1
            mask = root / cls / "ground_truth" / img.parent.name / f"{img.stem}_mask.png"
            if not mask.is_file():
                raise RuntimeError(f"no mask for {img}")
        out[cls] = c
    return out


def copy_test_split(src_root: Path, dst_root: Path, classes: list[str]) -> int:
    """Copy <cls>/test and <cls>/ground_truth of each class; return the number of files copied."""
    check_data_root(dst_root.parent)
    n = 0
    for cls in classes:
        for part in ("test", "ground_truth"):
            src = src_root / cls / part
            if not src.is_dir():
                raise RuntimeError(f"missing {src}")
            shutil.copytree(src, dst_root / cls / part)
            n += sum(1 for p in (dst_root / cls / part).rglob("*") if p.is_file())
    return n


def read_with_official_loaders(tree: Path, data_root: Path, datasets: list[str]) -> dict:
    """Read every test sample of `datasets` through the tree's own dataset classes (run in the venv)."""
    import os

    os.environ["ANOMALYVFM_DATA_ROOT"] = str(data_root)  # patch 0001
    sys.path.insert(0, str(tree))
    import torchvision.transforms as T
    from datasets.dataset import DATASET_RESOURCES

    out = {}
    for props in DATASET_RESOURCES:
        if props.name not in datasets:
            continue
        per_class = {}
        for cls in props.class_names:
            ds = props.init_class(props.path, cls, T.Compose([T.Resize((64, 64)), T.ToTensor()]),
                                  T.Compose([T.Resize((16, 16))]))
            n_anom, n_masked = 0, 0
            for i in range(len(ds)):  # __getitem__ opens the image and, for defects, the mask (path rule inside)
                s = ds[i]
                if s["is_anom"]:
                    n_anom += 1
                    n_masked += int(s["mask"].sum() > 0)
            per_class[cls] = {"n": len(ds), "anomalous": n_anom, "anomalous_with_mask_pixels": n_masked}
        out[props.name] = per_class
    return out


def main() -> None:
    tree, data_root, out, *datasets = sys.argv[1:]
    result = read_with_official_loaders(Path(tree), Path(data_root), datasets)
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({d: {"n": sum(c["n"] for c in v.values()), "anomalous": sum(c["anomalous"] for c in v.values())}
                      for d, v in result.items()}))


if __name__ == "__main__":
    main()
