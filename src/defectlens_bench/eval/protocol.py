"""The benchmark protocol in code: the 18 test datasets, their canonical class names, each method's names for them,
and the rules for which settings are canonical. The prose version and the reasons are in benchmark/README.md.

What: `canonical(dataset, cls)` maps any method's dataset / class name to the canonical pair; `DATASETS` holds per
dataset whether it has pixel masks (pixel metrics defined), normal test images (image metrics defined) and a pool of
normal training images (few-shot references can be drawn without touching the test set).
Why: the methods name the same data differently (mvtec_ad / mvtec, thyro / tn3k, clinicdb / cvc_clinicdb, one-class
sets as 'brain', 'polyp', 'skin', ...); results can only be joined after one naming.
Rules (owner request 2026-12-13, decisions in DECISIONS.md):
  - KSDD (KolektorSDD) canonical test set = the 399 whole images (AnomalyVFM, MRAD); AdaptCLIP's 340 strips
    (AdaCLIP's sdd-pre.py) are another test set and are labelled so.
  - KSDD2 canonical copy = the official release (the 1,004 test images); a 512-px resized copy is labelled so.
  - Few-shot is canonical only where normal training images exist (FEW_SHOT_DATASETS); HeadCT, BrainMRI and Br35H
    have no train split, so references drawn from their test set are labelled 'references from the test set'.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Dataset:
    name: str
    domain: str
    classes: tuple[str, ...]
    has_masks: bool  # pixel ground truth exists -> pixel metrics defined
    has_normal_test: bool  # normal test images exist -> image metrics defined
    has_train_normals: bool  # a training pool of normal images exists -> canonical few-shot possible


DATASETS: dict[str, Dataset] = {
    "mvtec": Dataset("MVTec AD", "industrial", ("bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
                     "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"),
                     True, True, True),
    "visa": Dataset("VisA", "industrial", ("candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1",
                    "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"), True, True, True),
    "mpdd": Dataset("MPDD", "industrial", ("bracket_black", "bracket_brown", "bracket_white", "connector",
                    "metal_plate", "tubes"), True, True, True),
    "btad": Dataset("BTAD", "industrial", ("01", "02", "03"), True, True, True),
    "dtd_synthetic": Dataset("DTD-Synthetic", "industrial", ("Blotchy_099", "Fibrous_183", "Marbled_078", "Matted_069",
                             "Mesh_114", "Perforated_037", "Stratified_154", "Woven_001", "Woven_068", "Woven_104",
                             "Woven_125", "Woven_127"), True, True, True),
    "ksdd": Dataset("KolektorSDD", "industrial", ("ksdd",), True, True, False),
    "ksdd2": Dataset("KolektorSDD2", "industrial", ("ksdd2",), True, True, True),
    "dagm": Dataset("DAGM 2007", "industrial", tuple(f"Class{i}" for i in range(1, 11)), True, True, True),
    "headct": Dataset("HeadCT", "medical", ("headct",), False, True, False),
    "brainmri": Dataset("BrainMRI", "medical", ("brainmri",), False, True, False),
    "br35h": Dataset("Br35H", "medical", ("br35h",), False, True, False),
    "isic": Dataset("ISIC", "medical", ("isic",), True, False, False),
    "cvc_clinicdb": Dataset("CVC-ClinicDB", "medical", ("cvc_clinicdb",), True, False, False),
    "cvc_colondb": Dataset("CVC-ColonDB", "medical", ("cvc_colondb",), True, False, False),
    "kvasir": Dataset("Kvasir", "medical", ("kvasir",), True, False, False),
    "endo": Dataset("Endo", "medical", ("endo",), True, False, False),
    "tn3k": Dataset("TN3K", "medical", ("tn3k",), True, False, False),
    # masks and 1,542 normal training images in the BMAD copy (benchmark/kaggle/liver_prep; DECISIONS 2026-12-14)
    "liver_ct": Dataset("Liver CT (BMAD)", "medical", ("liver_ct",), True, True, True),
}
FEW_SHOT_DATASETS = tuple(k for k, d in DATASETS.items() if d.has_train_normals)
DATASET_ALIASES = {"mvtec_ad": "mvtec", "mvtec-ad": "mvtec", "dtd": "dtd_synthetic", "clinicdb": "cvc_clinicdb",
                   "colondb": "cvc_colondb", "thyro": "tn3k", "sdd": "ksdd", "kolektorsdd": "ksdd",
                   "kolektorsdd2": "ksdd2", "head_ct": "headct", "brain_mri": "brainmri"}
CLASS_ALIASES = {"metal nut": "metal_nut"}


def canonical(dataset: str, cls: str) -> tuple[str, str]:
    """Any method's (dataset, class) names -> the canonical pair. Raises KeyError for an unknown dataset or class."""
    d = DATASET_ALIASES.get(dataset.lower(), dataset.lower())
    if d not in DATASETS:
        raise KeyError(f"unknown dataset {dataset!r}")
    classes = DATASETS[d].classes
    if len(classes) == 1:  # one-class sets: every method's own class name ('brain', 'polyp', ...) is that class
        return d, classes[0]
    c = CLASS_ALIASES.get(cls, cls)
    by_lower = {k.lower(): k for k in classes}
    if c.lower() not in by_lower:
        raise KeyError(f"unknown class {cls!r} of {d}")
    return d, by_lower[c.lower()]


# How many trailing path parts identify an image in each dataset, the same in every method's copy (checked on the
# saved ids of AnomalyVFM, AdaptCLIP, MRAD and SubspaceAD, 2026-12-13): 3 where the layout is <split>/<defect>/<file>
# or Data/Images/<kind>/<file>; 2 where the folder is the label (yes / no); 1 where the file name alone is unique
# and the copies use different folders (KSDD2 test/ vs images/test/, ISIC, the polyp sets, TN3K, HeadCT).
ID_DEPTH = {"mvtec": 3, "visa": 2, "mpdd": 3, "btad": 3, "dtd_synthetic": 3, "dagm": 3, "br35h": 2, "brainmri": 2}
# VisA comes in its original layout (Data/Images/Anomaly|Normal/<file>) and converted to MVTec style (test/bad|good/
# <file>, same file names); anomaly and normal images can share a file name (capsules 011.JPG), so the folder stays
FOLDER_ALIASES = {"visa": {"Anomaly": "bad", "Normal": "good"}}


DROP_EXTENSION = {"kvasir"}  # the copies store the same Kvasir images as .png and .jpg; elsewhere the extension
# is part of the name (BrainMRI has both yes/Y92.jpg and yes/Y92.png, two different scans)


def norm_id(raw: str, dataset: str | None = None) -> str:
    """Image id comparable across methods: the dataset's trailing path parts (ID_DEPTH, default 1 for a known dataset,
    3 if the dataset is not given), case kept, extension kept except for DROP_EXTENSION.

    'C:/x/01/test/ko/0000.bmp', 'btad' -> 'test/ko/0000.bmp'; '/w/ksdd2/test/21003.png', 'ksdd2' -> '21003.png';
    KSDD: 'kos01/Part0.jpg' and 'sdd/test/good/kos01_Part0.jpg' -> 'kos01_Part0.jpg'; VisA:
    'candle/Data/Images/Anomaly/000.JPG' and 'candle/test/bad/000.JPG' -> 'bad/000.JPG'."""
    parts = [p for p in str(raw).replace("\\", "/").split("/") if p]
    depth = 3 if dataset is None else ID_DEPTH.get(dataset, 1)
    tail = parts[-depth:]
    if tail:
        if dataset in DROP_EXTENSION:
            stem, dot, _ = tail[-1].rpartition(".")
            tail[-1] = stem if dot else tail[-1]
        aliases = FOLDER_ALIASES.get(dataset or "", {})
        tail[:-1] = [aliases.get(x, x) for x in tail[:-1]]
        if dataset == "ksdd" and not tail[-1].lower().startswith("kos") and len(parts) > 1:
            tail[-1] = f"{parts[-2]}_{tail[-1]}"  # KolektorSDD: kos01/Part0.jpg and a flat kos01_Part0.jpg agree
    return "/".join(tail)
