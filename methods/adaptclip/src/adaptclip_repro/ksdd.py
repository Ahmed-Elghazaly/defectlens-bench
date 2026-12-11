"""Turn the original KolektorSDD (KSDD) into the anomaly-detection dataset the paper evaluates on.

Why: the paper's KSDD counts (Table 7: 857 train normal, 286 test normal, 54 test anomalous) are not the published
dataset (399 images, 52 defective). They come from AdaCLIP's preparation script `data_preprocess/sdd-pre.py`
(github.com/caoyunkang/AdaCLIP, commit b762ac4; AdaCLIP's first author is an AdaptCLIP co-author): every image is
cut into three horizontal strips (399 x 3 = 1,197 = 857 + 286 + 54); a strip with any labelled pixel is anomalous;
the normal strips are split 75/25 into train/test with scikit-learn's train_test_split(random_state=42).
This module does the same, with one recorded difference: the script walks folders in os.listdir order, which is
not defined (it depends on the file system), so the authors' exact train/test assignment cannot be recovered. We
walk in sorted order, so our split is the same on every machine. Counts are identical either way.
Output: <dst>/electrical commutators/{train/good, test/good, test/defect, ground_truth/defect}/ (the paper's class
name; the folder layout of AdaCLIP's SDD), PNG files named <folder>_<image>_<strip>.png, masks <name>_mask.png.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

CLASS = "electrical commutators"


def strips(array: np.ndarray) -> list[np.ndarray]:
    """The three horizontal strips the script cuts (row boundaries n//3 and 2n//3, as in sdd-pre.py)."""
    n = array.shape[0]
    return [array[: n // 3], array[n // 3: n * 2 // 3], array[n * 2 // 3:]]


def prepare(src: Path, dst: Path) -> dict[str, int]:
    """Write the prepared dataset under dst from the extracted KolektorSDD root src (holding kos01..kos50)."""
    if dst.exists():
        raise FileExistsError(f"{dst} exists; preparation always writes a fresh folder")
    normal, normal_names, outlier, outlier_masks, outlier_names = [], [], [], [], []
    folders = sorted(p for p in src.iterdir() if p.is_dir())
    if not folders:
        raise FileNotFoundError(f"no KolektorSDD part folders under {src}")
    for folder in folders:
        for image_path in sorted(folder.glob("*.jpg")):  # sdd-pre.py: files whose name ends in 'jpg'
            image = cv2.imread(str(image_path))
            label = cv2.imread(str(folder / f"{image_path.stem}_label.bmp"))
            if image is None or label is None or image.shape != label.shape:
                raise ValueError(f"{image_path}: image or label missing, or shapes differ")
            for i, (im, la) in enumerate(zip(strips(image), strips(label))):
                name = f"{folder.name}_{image_path.stem}_{i}"
                if np.max(la) != 0:
                    outlier.append(im)
                    outlier_masks.append(la)
                    outlier_names.append(name)
                else:
                    normal.append(im)
                    normal_names.append(name)
    # same call as sdd-pre.py: test_size=0.25, random_state=42 over the normal strips in walk order
    train, test, train_names, test_names = train_test_split(normal, normal_names, test_size=0.25, random_state=42)
    root = dst / CLASS
    for sub, images, names, suffix in (("train/good", train, train_names, ""), ("test/good", test, test_names, ""),
                                       ("test/defect", outlier, outlier_names, ""),
                                       ("ground_truth/defect", outlier_masks, outlier_names, "_mask")):
        (root / sub).mkdir(parents=True)
        for im, name in zip(images, names):
            if not cv2.imwrite(str(root / sub / f"{name}{suffix}.png"), im):
                raise OSError(f"could not write {root / sub / name}{suffix}.png")
    return {"source_images": sum(len(list(f.glob("*.jpg"))) for f in folders), "train_normal": len(train),
            "test_normal": len(test), "test_anomaly": len(outlier)}


def main() -> None:
    """CLI used by the data notebook: python -m adaptclip_repro.ksdd --src KolektorSDD --dst prepared/ksdd"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.src, args.dst)))


if __name__ == "__main__":
    main()
