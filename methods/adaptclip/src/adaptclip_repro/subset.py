"""Build a tiny dataset root (a few test images of chosen classes) for rehearsal runs, without copying images.

Why: PLAN principle 3 — every Kaggle run is first rehearsed on a small subset in the same environment. test.py and
train.py read `<root>/meta.json` and open paths relative to `<root>`, so a new folder with a reduced meta.json and
symbolic links to the original class folders is enough; the original (read-only on Kaggle) is never touched.
"""

import json
from pathlib import Path


def make_subset_root(src_root: Path, dst_root: Path, classes: list[str], n_normal: int, n_anomaly: int,
                     n_train: int | None = None) -> dict:
    """Write dst_root/meta.json with the first n_normal + n_anomaly test images of each class; link the folders.

    The train split of each kept class is kept whole by default, because few-shot references are drawn from it with
    the official sampler; n_train keeps only its first n_train images (training rehearsals: train.py draws its
    reference from the whole list, so a short list keeps a feature cache of the subset small). Both labels are
    needed per class, otherwise AUROC/AUPR are undefined.
    """
    if dst_root.exists():
        raise FileExistsError(f"{dst_root} exists; subsets are always built in a fresh folder")
    meta = json.loads((src_root / "meta.json").read_text())
    unknown = [c for c in classes if c not in meta["test"]]
    if unknown:
        raise ValueError(f"classes {unknown} not in {src_root}/meta.json")
    subset = {"train": {}, "test": {}}
    for cls in classes:
        normal = [item for item in meta["test"][cls] if item["anomaly"] == 0][:n_normal]
        anomalous = [item for item in meta["test"][cls] if item["anomaly"] == 1][:n_anomaly]
        if len(normal) < n_normal or len(anomalous) < n_anomaly:
            raise ValueError(f"{cls}: asked {n_normal}+{n_anomaly}, have {len(normal)}+{len(anomalous)}")
        subset["test"][cls] = normal + anomalous
        if meta["train"]:  # an empty train split must stay empty: dataset.py then draws references from test
            subset["train"][cls] = meta["train"].get(cls, [])[:n_train]  # [:None] keeps the whole list
    dst_root.mkdir(parents=True)
    # every path in meta.json starts with its top folder (MVTec/VisA: the class name); link each one once
    tops = {Path(item[key]).parts[0] for phase in subset.values() for items in phase.values()
            for item in items for key in ("img_path", "mask_path") if item[key]}
    for top in sorted(tops):
        (dst_root / top).symlink_to((src_root / top).resolve(), target_is_directory=True)
    (dst_root / "meta.json").write_text(json.dumps(subset, indent=4) + "\n")
    return {cls: len(items) for cls, items in subset["test"].items()}
