"""Write meta.json with the OFFICIAL dataset writers, then check counts and mask pairing before anything trusts it.

Why: test.py/train.py read only `<root>/meta.json`. The official MVTec writer pairs each anomalous image with the
mask at the same index of a sorted listing; a missing or extra mask file would silently mis-pair every later
image. Counts must equal the paper's Table 7 (KNOWLEDGE §3).
The official repo has writers for MVTec AD and VisA only. For the Phase 5 industrial datasets (MVTec-style folders)
we use `write_folder_meta`, the same algorithm as the official MVTec writer and as AdaCLIP's writers for these datasets
(github.com/caoyunkang/AdaCLIP data_preprocess/, commit b762ac4); species are sorted so the file is the same on
every file system (the order of test images changes no metric). The medical sets use `write_medical_meta`.
"""

import argparse
import importlib.util
import json
from pathlib import Path

# Table 7 of the paper, also checked against the VisA split CSV on 2026-11-22 (KNOWLEDGE §3.1-3.2).
EXPECTED_COUNTS = {
    "mvtec": {"classes": 15, "train_normal": 3629, "test_normal": 467, "test_anomaly": 1258},
    "visa": {"classes": 12, "train_normal": 8659, "test_normal": 962, "test_anomaly": 1200},
    "btad": {"classes": 3, "train_normal": 1799, "test_normal": 451, "test_anomaly": 290},
    "mpdd": {"classes": 6, "train_normal": 888, "test_normal": 176, "test_anomaly": 282},
    "dtd": {"classes": 12, "train_normal": 1200, "test_normal": 357, "test_anomaly": 947},
    "ksdd": {"classes": 1, "train_normal": 857, "test_normal": 286, "test_anomaly": 54},
    "br35h": {"classes": 1, "train_normal": 0, "test_normal": 1500, "test_anomaly": 1500},
    "kvasir": {"classes": 1, "train_normal": 0, "test_normal": 0, "test_anomaly": 1000},
    "endo": {"classes": 1, "train_normal": 0, "test_normal": 0, "test_anomaly": 200},
    # Phase 7 (owner 2026-12-07). Medical counts: AnomalyVFM-Repro K§3.4 (measured there, M-data-v1 / M-gpu6-v1);
    # No train split; with normal_references the pool = their normal test scans (as Br35H in gpu8-v1).
    "headct": {"classes": 1, "train_normal": 0, "test_normal": 100, "test_anomaly": 100},
    "brainmri": {"classes": 1, "train_normal": 0, "test_normal": 98, "test_anomaly": 155},
    "isic": {"classes": 1, "train_normal": 0, "test_normal": 0, "test_anomaly": 379},
    "clinicdb": {"classes": 1, "train_normal": 0, "test_normal": 0, "test_anomaly": 612},
    "colondb": {"classes": 1, "train_normal": 0, "test_normal": 0, "test_anomaly": 380},
    "tn3k": {"classes": 1, "train_normal": 0, "test_normal": 0, "test_anomaly": 614},
    # KSDD2: vicos.si page (DECISIONS 2026-12-07): train 2,085 normal (+246 defective, not used), test 894 + 110.
    "ksdd2": {"classes": 1, "train_normal": 2085, "test_normal": 894, "test_anomaly": 110},
    # DAGM 2007: Kaggle copy's description: classes 1-6 test 500 + 75, classes 7-10 test 1000 + 150; Train the same.
    # DAGM: the split of the Kaggle copy's Labels.txt files (data3-v3); its description gives only per-class totals
    # (DAGM_DESCRIPTION, checked by dagm_label_counts in data3) and a 50/50 image split, not an exact defect split
    "dagm": {"classes": 10, "train_normal": 7004, "test_normal": 6996, "test_anomaly": 1054},
}

# Phase 5 datasets: class folders (= the paper's per-class names, Tables 16/17/20/21) and the normal folder's name.
FOLDER_DATASETS = {
    "btad": (["01", "02", "03"], "ok"),
    "mpdd": (["bracket_black", "bracket_brown", "bracket_white", "connector", "metal_plate", "tubes"], "good"),
    "dtd": (["Blotchy_099", "Fibrous_183", "Marbled_078", "Matted_069", "Mesh_114", "Perforated_037",
             "Stratified_154", "Woven_001", "Woven_068", "Woven_104", "Woven_125", "Woven_127"], "good"),
    "ksdd": (["electrical commutators"], "good"),  # folder written by ksdd.prepare
}
# How a mask file is named from its image (stem + suffix, any extension); BTAD masks keep the image's stem.
MASK_SUFFIX = {"mvtec": "_mask", "mpdd": "_mask", "dtd": "_mask", "ksdd": "_mask", "btad": "", "kvasir": "",
               "endo": "", "clinicdb": "", "colondb": "", "isic": "_Segmentation", "tn3k": "", "ksdd2": "_GT",
               "dagm": "_label"}
# Medical sets as AnomalyVFM-Repro's verified copies hold them (one class each, no train split, see
# write_medical_meta). Br35H has image labels only: its anomalous items have no mask (mask_path "", which dataset.py
# turns into an empty mask, "just for classification").
MEDICAL_DATASETS = ("br35h", "kvasir", "endo", "headct", "brainmri", "isic", "clinicdb", "colondb", "tn3k")
IMAGE_LABELS_ONLY = ("br35h", "headct", "brainmri")
# Pixel-level sets: (image folder, mask folder) under the set's root; a mask has the image's stem + MASK_SUFFIX,
# extension .png except TN3K (its masks are .jpg with the image's own name). Layouts: AnomalyVFM-Repro K§3.4.
PIXEL_FOLDERS = {"kvasir": ("images", "masks"), "endo": ("images", "masks"), "clinicdb": ("images", "masks"),
                 "colondb": ("images", "masks"), "tn3k": ("test-image", "test-mask"),
                 "isic": ("ISBI2016_ISIC_Part1_Test_Data", "ISBI2016_ISIC_Part1_Test_GroundTruth")}


def write_folder_meta(root: Path, classes: list[str], normal: str) -> dict:
    """meta.json for <root>/<class>/{train,test}/<species>/ with masks in <class>/ground_truth/<species>/.

    Pairs the i-th sorted image with the i-th sorted mask, exactly as the official MVTec writer; check_meta then
    verifies every pair by name.
    """
    info = {"train": {}, "test": {}}
    for cls in classes:
        for phase in ("train", "test"):
            items = []
            for species in sorted(p.name for p in (root / cls / phase).iterdir() if p.is_dir()):
                abnormal = species != normal
                images = sorted(p.name for p in (root / cls / phase / species).iterdir())
                masks = sorted(p.name for p in (root / cls / "ground_truth" / species).iterdir()) if abnormal else []
                if abnormal and len(masks) != len(images):
                    raise ValueError(f"{cls}/{phase}/{species}: {len(images)} images but {len(masks)} masks")
                items += [{"img_path": f"{cls}/{phase}/{species}/{name}",
                           "mask_path": f"{cls}/ground_truth/{species}/{masks[i]}" if abnormal else "",
                           "cls_name": cls, "specie_name": species, "anomaly": int(abnormal)}
                          for i, name in enumerate(images)]
            info[phase][cls] = items
    (root / "meta.json").write_text(json.dumps(info, indent=4) + "\n")
    return info


def write_medical_meta(dataset: str, root: Path, normal_references: bool = False) -> dict:
    """meta.json for one medical set, one class named after the dataset, and an empty train split.

    Layouts (the copies used by AnomalyVFM-Repro, K§3.4 there): br35h: <root>/no/*, <root>/yes/* (yes = tumour);
    kvasir, endo: <root>/images/<name>, mask <root>/masks/<stem>.png (Kvasir: .png images, Endo: .jpg). Items are in
    sorted order like AdaCLIP's writers (data_preprocess/br35h.py, endo.py at b762ac4), which also leave "train"
    without images; the empty "train" makes dataset.py draw few-shot references from the test split, as the paper
    states for these sets. Every image of kvasir/endo must have its mask (checked here and in check_meta).
    normal_references (Br35H only; owner 2026-12-01 after gpu7-v2 drew tumour scans as references): "train" lists
    the normal test images in test order, so dataset.py draws references from normal images only. That list equals
    what the filter the authors recommend for mixed pools (issue #14: anomaly == 0) gives from the test fallback, so
    the official sampler picks the same images that filter would; the queries do not change.
    """
    items = []
    if dataset == "headct":  # <root>/head_ct/head_ct/NNN.png + <root>/labels.csv ("id, hemorrhage")
        with open(root / "labels.csv") as f:
            rows = [line.split(",") for line in f.read().splitlines()[1:] if line.strip()]
        for i, label in sorted((int(a), int(b)) for a, b in rows):
            path = f"head_ct/head_ct/{i:03d}.png"
            if not (root / path).is_file():
                raise ValueError(f"headct: labels.csv id {i} has no image {path}")
            items.append({"img_path": path, "mask_path": "", "cls_name": dataset,
                          "specie_name": "hemorrhage" if label else "good", "anomaly": label})
    elif dataset in ("br35h", "brainmri"):
        for species in ("no", "yes"):
            items += [{"img_path": f"{species}/{name}", "mask_path": "", "cls_name": dataset, "specie_name": species,
                       "anomaly": int(species == "yes")}
                      for name in sorted(p.name for p in (root / species).iterdir() if p.is_file())]
    elif dataset in PIXEL_FOLDERS:
        images, masks = PIXEL_FOLDERS[dataset]
        for name in sorted(p.name for p in (root / images).iterdir() if p.is_file()):
            stem = Path(name).stem + MASK_SUFFIX[dataset]
            mask = f"{masks}/{name}" if dataset == "tn3k" else f"{masks}/{stem}.png"
            if not (root / mask).is_file():
                raise ValueError(f"{dataset}: no mask {mask} for {images}/{name}")
            items.append({"img_path": f"{images}/{name}", "mask_path": mask, "cls_name": dataset,
                          "specie_name": "anomaly", "anomaly": 1})
    else:
        raise ValueError(f"{dataset!r} is not a medical set")
    if normal_references and not any(item["anomaly"] == 0 for item in items):
        raise ValueError(f"{dataset}: no normal images, so references cannot be normal (paper: anomalous ones)")
    train = {dataset: [item for item in items if item["anomaly"] == 0]} if normal_references else {}
    info = {"train": train, "test": {dataset: items}}
    (root / "meta.json").write_text(json.dumps(info, indent=4) + "\n")
    return info


# KolektorSDD2.zip (vicos.si, SHA-256 edcdb486...36a8, data3-v1) also holds a byte-identical copy of one training
# pair (same CRC-32 and size as 10301.png / 10301_GT.png, read from the zip's directory 2026-12-07); counting it
# would give 2,332 training images instead of the page's 2,331. The copies are skipped by name; data3 re-checks they
# equal their originals.
KSDD2_DUPLICATES = {"train/10301 (copy).png": "train/10301.png", "train/10301_GT (copy).png": "train/10301_GT.png"}


def write_ksdd2_meta(root: Path) -> dict:
    """meta.json for KolektorSDD2 (<root>/{train,test}/<id>.png with <id>_GT.png masks), one class "ksdd2".

    An image is defective iff its mask has a non-zero pixel (the dataset has no other label file). Test: every
    image, masks only for defective ones. Train: the normal images only (the few-shot reference pool; the 246
    defective training images are not used).
    """
    import numpy as np  # noqa: PLC0415  (Kaggle's Python has numpy and Pillow; the medical writers need neither)
    from PIL import Image  # noqa: PLC0415

    info = {"train": {}, "test": {}}
    for phase in ("train", "test"):
        items = []
        for name in sorted(p.name for p in (root / phase).iterdir() if p.suffix == ".png" and "_GT" not in p.stem
                           and f"{phase}/{p.name}" not in KSDD2_DUPLICATES):
            mask = f"{phase}/{Path(name).stem}_GT.png"
            if not (root / mask).is_file():
                raise ValueError(f"ksdd2: no mask {mask}")
            with Image.open(root / mask) as m:
                defective = int(np.asarray(m.convert("L")).max() > 0)
            if phase == "train" and defective:
                continue
            items.append({"img_path": f"{phase}/{name}", "mask_path": mask if defective else "",
                          "cls_name": "ksdd2", "specie_name": "defect" if defective else "good",
                          "anomaly": defective})
        info[phase]["ksdd2"] = items
    (root / "meta.json").write_text(json.dumps(info, indent=4) + "\n")
    return info


# Kaggle copy's description (DECISIONS 2026-12-07): per class (normal, defective) over Train + Test, split 50/50.
DAGM_DESCRIPTION = {**{f"Class{i}": (1000, 150) for i in range(1, 7)}, **{f"Class{i}": (2000, 300) for i in range(7, 11)}}


def dagm_label_counts(root: Path) -> dict[str, dict[str, list[int]]]:
    """{class: {"Train"/"Test": [normal, defective]}} from each split's Label/Labels.txt."""
    out = {}
    for cls in DAGM_DESCRIPTION:
        out[cls] = {}
        for split in ("Train", "Test"):
            labels = [int(line.split()[1]) for line in
                      (root / cls / split / "Label" / "Labels.txt").read_text().splitlines()[1:] if line.split()]
            out[cls][split] = [labels.count(0), labels.count(1)]
    return out


def check_dagm_description(counts: dict[str, dict[str, list[int]]]) -> None:
    """Raise unless each class's Train + Test totals equal the description and its two splits hold equally many
    images (the stated 50/50 split)."""
    problems = []
    for cls, (normal, defective) in DAGM_DESCRIPTION.items():
        tr, te = counts[cls]["Train"], counts[cls]["Test"]
        if (tr[0] + te[0], tr[1] + te[1]) != (normal, defective) or sum(tr) != sum(te):
            problems.append(f"{cls}: Train {tr}, Test {te}; description {normal} + {defective}, split 50/50")
    if problems:
        raise ValueError("DAGM differs from its description: " + "; ".join(problems))


def write_dagm_meta(root: Path) -> dict:
    """meta.json for DAGM 2007 (<root>/Class<n>/{Train,Test}/NNNN.PNG; defective ones listed in
    <split>/Label/Labels.txt with a mask <split>/Label/NNNN_label.PNG), classes Class1..Class10.

    Labels.txt lines (after a first count line): id, label (0/1), image file, 0, label file or 0 (Kaggle copy's
    description). Test: every image; Train: normal images only (the reference pool).
    """
    info = {"train": {}, "test": {}}
    classes = sorted((p.name for p in root.iterdir() if p.is_dir() and p.name.startswith("Class")),
                     key=lambda c: int(c[5:]))
    for cls in classes:
        for phase, split in (("train", "Train"), ("test", "Test")):
            labels = {}
            for line in (root / cls / split / "Label" / "Labels.txt").read_text().splitlines()[1:]:
                parts = line.split()
                if parts:
                    labels[parts[2]] = (int(parts[1]), parts[4])
            images = sorted(p.name for p in (root / cls / split).iterdir() if p.suffix.upper() == ".PNG")
            if sorted(labels) != images:
                raise ValueError(f"dagm {cls}/{split}: Labels.txt lists {len(labels)} images, folder has {len(images)}")
            items = []
            for name in images:
                defective, mask = labels[name]
                if phase == "train" and defective:
                    continue
                items.append({"img_path": f"{cls}/{split}/{name}",
                              "mask_path": f"{cls}/{split}/Label/{mask}" if defective else "",
                              "cls_name": cls, "specie_name": "defect" if defective else "good",
                              "anomaly": defective})
            info[phase][cls] = items
    (root / "meta.json").write_text(json.dumps(info, indent=4) + "\n")
    return info


def _load_upstream_module(upstream: Path, relpath: str):
    """Import one upstream file by path (avoids importing the upstream `dataset` package, which needs torch)."""
    spec = importlib.util.spec_from_file_location(relpath.replace("/", "_").removesuffix(".py"), upstream / relpath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_meta(dataset: str, root: Path, upstream: Path) -> dict:
    """Run the official writer for `dataset` on `root` (writes root/meta.json) and return the parsed file."""
    if dataset == "mvtec":
        _load_upstream_module(upstream, "dataset/mvtec.py").MVTecSolver(root=str(root)).run()
    elif dataset == "visa":
        _load_upstream_module(upstream, "dataset/visa.py").VisASolver(root=str(root)).run()
    elif dataset in FOLDER_DATASETS:
        return write_folder_meta(root, *FOLDER_DATASETS[dataset])
    elif dataset in MEDICAL_DATASETS:
        return write_medical_meta(dataset, root)
    else:
        raise ValueError(f"no official meta.json writer for {dataset!r}")
    return json.loads((root / "meta.json").read_text())


def count_meta(meta: dict) -> dict[str, int]:
    """Class count and normal/anomalous image counts of a meta.json dict."""
    def n(phase: str, anomaly: int) -> int:
        return sum(item["anomaly"] == anomaly for items in meta[phase].values() for item in items)
    return {"classes": len(meta["test"]), "train_normal": n("train", 0), "test_normal": n("test", 0),
            "test_anomaly": n("test", 1), "train_anomaly": n("train", 1)}


def check_meta(dataset: str, meta: dict, root: Path, normal_references: bool = False) -> dict[str, int]:
    """Raise unless counts match Table 7, every file exists and (MVTec) each mask belongs to its image.

    normal_references: the train split must be exactly the normal test images (write_medical_meta), so its
    expected normal count is the test's and no anomalous image can serve as a reference.
    """
    counts = count_meta(meta)
    expected = dict(EXPECTED_COUNTS[dataset], train_anomaly=0)
    if normal_references:
        expected["train_normal"] = expected["test_normal"]
        normals = {cls: [i for i in items if i["anomaly"] == 0] for cls, items in meta["test"].items()}
        if meta["train"] != normals:
            raise ValueError(f"{dataset}: the reference pool is not the normal test images in test order")
    if counts != expected:
        raise ValueError(f"{dataset} meta.json counts {counts} != expected {expected}")
    problems = []
    for phase in ("train", "test"):
        for items in meta[phase].values():
            for item in items:
                if not (root / item["img_path"]).is_file():
                    problems.append(f"missing image {item['img_path']}")
                if item["anomaly"] == 1 and dataset in IMAGE_LABELS_ONLY:
                    if item["mask_path"]:
                        problems.append(f"{item['img_path']}: image-label set with a mask path")
                elif item["anomaly"] == 1:
                    if not (root / item["mask_path"]).is_file():
                        problems.append(f"missing mask {item['mask_path']}")
                    # the mask must be named after its own image (<stem><suffix>.<ext>); VisA pairs by its split CSV
                    elif dataset in MASK_SUFFIX and (Path(item["mask_path"]).stem
                                                     != Path(item["img_path"]).stem + MASK_SUFFIX[dataset]):
                        problems.append(f"mask {item['mask_path']} does not belong to {item['img_path']}")
    if problems:
        raise ValueError(f"{dataset} meta.json has {len(problems)} problems, first: {problems[:5]}")
    return counts


def main() -> None:
    """CLI used by the D1/D2 data notebooks: write and check meta.json for one dataset root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=sorted(EXPECTED_COUNTS))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    args = parser.parse_args()
    counts = check_meta(args.dataset, write_meta(args.dataset, args.root, args.upstream), args.root)
    print("meta.json OK:", counts)


if __name__ == "__main__":
    main()
