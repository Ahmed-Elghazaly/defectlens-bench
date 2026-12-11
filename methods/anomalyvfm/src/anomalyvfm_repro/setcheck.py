"""Check, before evaluating a dataset, that the official loader sees every test image of our copy with the expected
labels (Phase 4, registry P4-data-check).

Why: the loaders glob fixed patterns and label samples by words in the path (BTAD: only `.bmp` in classes 01 and 03
and `.png` in 02, anomalous = "ok" not in the path; MPDD and DTD-Synthetic: anomalous = "good" not in the path;
KSDD: anomalous = the mask, after test.py's resize, has a pixel > 0.5). A file the pattern misses is silently left
out and a wrong path word silently mislabels. This runs the patched tree's own loader classes over our extracted
copy and compares what they return with the counts AdaptCLIP-Repro measured on the same archives (its data2 run,
DATA2_MANIFEST.json; KSDD: 399 images, 52 defective, the vicos.si page via AdaptCLIP-Repro K§3.3).
For KSDD the label depends on the mask size test.py resizes to (96 for 1 up layer, 192 for 2), so the anomalous
count is also recorded at those sizes: tiny defects can vanish when a mask is shrunk.
Run with the run environment's Python, cwd = the evaluation folder holding ./data/:
  python -m anomalyvfm_repro.setcheck <patched AnomalyVFM tree> <out.json> <dataset> [<dataset> ...]
"""

import argparse
import json
import sys
from pathlib import Path

# (normal, anomalous) test images per dataset, from the source archives (module docstring); for the pixel-level
# medical sets only the image count: their loaders alternate the image label 0, 1, 0, ... (self.st), which test.py
# does not use (it computes only pixel metrics for them), so labels are not judged there. Medical counts: the
# published file lists (Kaggle, M-data), the ISIC 2016 data page (379), the archives' own listings (Endo 200, TN3K
# 614 test images; outputs/M-data/v1/medical/MEDICAL_MANIFEST.json) and the benchmark's whole polyp sets, ClinicDB
# 612, ColonDB 380, Kvasir 1,000 (AnomalyCLIP / AdaCLIP dataset tables, K§3.4). GPU session 5 (M-gpu5-v1, commit
# f41fe19) checked PraNet's test splits against 62 and 100 instead (DECISIONS 2026-12-01 "ClinicDB and Kvasir").
EXPECTED = {"btad": (451, 290), "mpdd": (176, 282), "dtd": (357, 947), "ksdd": (347, 52),
            "headct": (100, 100), "brainmri": (98, 155), "br35h": (1500, 1500),
            "isic": 379, "cvc_clinicdb": 612, "cvc_colondb": 380, "kvasir": 1000, "endo": 200, "thyro": 614,
            # Phase 7 (owner 2026-12-07): KSDD2 test split (vicos.si page); DAGM test splits from the Kaggle copy's
            # Labels.txt files (AdaptCLIP-Repro data3-v3; per-class totals = the description, 8,050 test images)
            "ksdd2": (894, 110), "dagm": (6996, 1054)}
PIXEL_ONLY = ("isic", "cvc_clinicdb", "cvc_colondb", "kvasir", "endo", "thyro")
IMAGE_SUFFIXES = {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"}
MASK_SIZES = (96, 192)  # test.py's mask size with 1 and 2 up layers at --image-size 768 (K§1.3)
# loaders whose image label comes from the mask after test.py's resize (tiny defects can vanish): counted per size
MASK_LABELLED = ("ksdd", "ksdd2")


def images_on_disk(root: Path, name: str, cls: str) -> int:
    """Image files a complete loader would have to return for one class (whatever their suffix)."""
    def count(pattern: str, base: Path = root) -> int:
        return sum(1 for p in base.glob(pattern) if p.suffix.lower() in IMAGE_SUFFIXES)

    if name == "ksdd":  # kosNN/PartM.jpg next to PartM_label.bmp
        return sum(1 for p in root.glob("*/*") if p.suffix.lower() in IMAGE_SUFFIXES
                   and not p.stem.endswith("_label"))
    if name in ("brainmri", "br35h"):  # the loader globs yes/* and no/*, whatever the suffix
        return sum(1 for d in ("yes", "no") for p in (root / d).glob("*") if p.is_file())
    if name == "headct":
        return count("test/*/*")
    if name == "isic":
        return count(f"{cls}/test/ISBI2016_ISIC_Part1_Test_Data/*")
    if name == "thyro":
        return count(f"{cls}/test-image/*")
    if name in ("cvc_clinicdb", "cvc_colondb", "kvasir", "endo"):
        return count("images/*")
    if name == "ksdd2":  # test/<id>.png next to <id>_GT.png
        return sum(1 for p in (root / "test").glob("*") if p.suffix.lower() in IMAGE_SUFFIXES
                   and not p.stem.endswith("_GT"))
    if name == "dagm":  # <class>/Test/NNNN.PNG; masks in Test/Label/
        return count(f"{cls}/Test/*")
    return count(f"{cls}/test/*/*")


def labels(ds) -> list[int]:
    return [int(ds[i]["is_anom"]) for i in range(len(ds))]


def check(names: list[str], expected: dict = EXPECTED) -> dict:
    """Per dataset: per-class loader counts, images on disk, normal / anomalous totals and the verdict."""
    import torchvision.transforms as T  # noqa: PLC0415  (the run environment's, as test.py imports it)
    from datasets.dataset import DATASET_RESOURCES  # noqa: PLC0415  (the patched tree, first on sys.path)

    small = T.Compose([T.Resize((16, 16)), T.ToTensor()])  # images are decoded (readable) but kept tiny
    out = {}
    for name in names:
        prop = next(d for d in DATASET_RESOURCES if d.name == name)
        classes, problems = {}, []
        for cls in prop.class_names:
            ds = prop.init_class(prop.path, cls, small, T.Compose([]))  # masks at their own size
            try:
                got = labels(ds)  # opens every image and mask the loader would open
            except Exception as e:  # noqa: BLE001  (a missing or unreadable file fails this dataset only)
                problems.append(f"{cls}: the loader failed: {type(e).__name__}: {e}"[:500])
                classes[cls] = {"loader_files": len(ds)}
                continue
            on_disk = images_on_disk(Path(prop.path), name, cls)
            classes[cls] = {"loader_files": len(ds), "on_disk": on_disk, "normal": got.count(0),
                            "anomalous": got.count(1)}
            if len(ds) != on_disk:
                problems.append(f"{cls}: the loader returns {len(ds)} of {on_disk} images")
            if name in MASK_LABELLED:
                for n in MASK_SIZES:
                    resized = prop.init_class(prop.path, cls, small, T.Compose([T.Resize((n, n))]))
                    classes[cls][f"anomalous_at_{n}"] = sum(labels(resized))
        if problems and any("loader failed" in x for x in problems):
            out[name] = {"classes": classes, "normal": None, "anomalous": None, "ok": False, "problems": problems}
            continue
        totals = (sum(c["normal"] for c in classes.values()), sum(c["anomalous"] for c in classes.values()))
        if name in PIXEL_ONLY:
            n = sum(c["loader_files"] for c in classes.values())
            if n != expected[name]:
                problems.append(f"{n} images, expected {expected[name]}")
        elif totals != tuple(expected[name]):
            problems.append(f"(normal, anomalous) = {totals}, expected {tuple(expected[name])}")
        out[name] = {"classes": classes, "normal": totals[0], "anomalous": totals[1], "ok": not problems,
                     "problems": problems}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tree", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("datasets", nargs="+", choices=sorted(EXPECTED))
    args = parser.parse_args()
    sys.path.insert(0, str(args.tree))  # as `python test.py` run from the tree would see it
    result = check(args.datasets)
    args.out.write_text(json.dumps(result, indent=1))
    # Exit 0 either way: the caller reads each dataset's "ok" and evaluates only those that passed.
    print(json.dumps({k: {"ok": v["ok"], "normal": v["normal"], "anomalous": v["anomalous"]}
                      for k, v in result.items()}))


if __name__ == "__main__":
    main()
