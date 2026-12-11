"""The official AdaptCLIP protocol as data: which checkpoint is tested on which dataset, shots, seeds and flags.

Why: the official shell scripts contain copy-paste bugs (the second test block repeats MVTec->VisA; the MVTec
training run writes to a "-debug" folder; KNOWLEDGE §2.4 items 1-2). Every command we run is built from the
constants below, which were read from scripts/*.sh, test.py and train.py at the pinned commit.
"""

from dataclasses import dataclass

UPSTREAM_URL = "https://github.com/gaobb/AdaptCLIP.git"
UPSTREAM_SHA = "354d9e3332ec5348b3d8e4439111d34f8e94c0a9"

# Hyper-parameters of the official scripts (n_ctx, vl_reduction, pq_mid_dim), also encoded in checkpoint names.
N_CTX = 12
VL_REDUCTION = 4
PQ_MID_DIM = 128
FEATURES_LIST = (6, 12, 18, 24)
IMAGE_SIZE = 518
BATCH_SIZE = 8
EPOCHS = 15
TRAIN_SEED = 10

# Shots and seeds of scripts/test_adaptclip.sh: zero-shot uses seed 10 only, few-shot seeds 10, 20, 30.
SHOT_SEEDS: dict[int, tuple[int, ...]] = {0: (10,), 1: (10, 20, 30), 2: (10, 20, 30), 4: (10, 20, 30)}

# Flags shared by every official test.py / train.py call (adapters on, prompt-query context on: README note).
ADAPTER_FLAGS = ("--visual_learner", "--textual_learner", "--pq_learner", "--pq_context")

DATASETS = ("mvtec", "visa")  # the two training datasets
# Test-only datasets of Phase 5 (owner decision 2026-11-30: small industrial group first). The paper tests every
# dataset other than MVTec AD with the MVTec-trained checkpoint (KNOWLEDGE §1.2). Names are ours: test.py uses the
# dataset name only in file names (and for Real-IAD's camera views), and class names come from meta.json.
EXTRA_TEST_DATASETS = ("btad", "mpdd", "ksdd", "dtd")
# Medical test sets of the paper available as AnomalyVFM-Repro's verified copies (owner 2026-12-01; Covid has none).
# Br35H has image labels only; Kvasir and Endo hold only anomalous images (Table 7), so references come from the
# test split (dataset.py PromptDataset: an empty meta.json "train") and only pixel metrics are defined.
MEDICAL_TEST_DATASETS = ("br35h", "kvasir", "endo")

# Phase 7 (owner 2026-12-07): eight more test sets, scored only by the shared 10-metric evaluator (fullmetrics.py;
# no earlier AdaptCLIP results to match, so the official Evaluator is skipped for them: NEW_DATASETS).
PHASE7_TEST_DATASETS = ("headct", "brainmri", "isic", "clinicdb", "colondb", "tn3k", "ksdd2", "dagm")
NEW_DATASETS = PHASE7_TEST_DATASETS
# Benchmark levels (AnomalyVFM K§3.4, test.py's only_img_level_ds / only_pixel_level_ds)
IMAGE_ONLY = ("br35h", "headct", "brainmri")
PIXEL_ONLY = ("kvasir", "endo", "isic", "clinicdb", "colondb", "tn3k")  # anomalous images only
# Owner 2026-12-07 item 4: few-shot only where normal images exist; the pixel-only sets are zero-shot only.
ZERO_SHOT_ONLY = PIXEL_ONLY

IMAGE_METRICS = ["I-AUROC", "I-AP", "I-F1max"]
PIXEL_METRICS = ["P-AUROC", "P-AP", "P-F1max"]


def metrics_for(dataset: str) -> list[str]:
    """The paper's metrics that are defined for a dataset (Table 22 leaves the others empty for the medical sets)."""
    if dataset in IMAGE_ONLY:
        return list(IMAGE_METRICS)
    if dataset in PIXEL_ONLY:
        return list(PIXEL_METRICS)
    return IMAGE_METRICS + PIXEL_METRICS


# A class with more pixels than this is scored on the CPU (test.py's own cpu_eva path): BTAD class 03 (441 images,
# 118 M pixels at 518 x 518) fitted a 15 GB T4 at 12.6 GB (gpu6-v1); Kvasir (1,000 images, 268 M) cannot.
CPU_METRIC_PIXELS = 150_000_000


@dataclass(frozen=True)
class Direction:
    """One cross-dataset evaluation: a checkpoint trained on `train` is tested on `test`."""

    name: str
    train: str
    test: str


# Paper protocol (KNOWLEDGE §1.2): train on MVTec AD to test everything else; train on VisA to test MVTec AD.
DIRECTIONS: dict[str, Direction] = {
    "mvtec2visa": Direction("mvtec2visa", train="mvtec", test="visa"),
    "visa2mvtec": Direction("visa2mvtec", train="visa", test="mvtec"),
    **{f"mvtec2{d}": Direction(f"mvtec2{d}", train="mvtec", test=d) for d in EXTRA_TEST_DATASETS},
    **{f"mvtec2{d}": Direction(f"mvtec2{d}", train="mvtec", test=d) for d in MEDICAL_TEST_DATASETS},
    **{f"mvtec2{d}": Direction(f"mvtec2{d}", train="mvtec", test=d) for d in PHASE7_TEST_DATASETS},
}


def checkpoint_dirname(train_dataset: str) -> str:
    """Folder name the official scripts and the Hugging Face repo use for a checkpoint trained on `train_dataset`."""
    if train_dataset not in DATASETS:
        raise ValueError(f"unknown training dataset {train_dataset!r}; expected one of {DATASETS}")
    return f"{N_CTX}_{VL_REDUCTION}_{PQ_MID_DIM}_train_on_{train_dataset}_3adapters_batch8"


def log_stem(dataset: str, seed: int, shots: int, mode: str = "test") -> str:
    """File-name stem test.py/train.py use for their log and prompt files (f'{dataset}_{seed}seed_{k}shot_{mode}')."""
    return f"{dataset}_{seed}seed_{shots}shot_{mode}"

# Authors' released adapter checkpoints (Hugging Face, gated; KNOWLEDGE §2.5). SHA-256 = the Hub's LFS hashes.
HF_REPO = "csgaobb/AdaptCLIP"
HF_REVISION = "e9f5c06c9abd4015b73a8bb4e0477e48b7bd7b86"
CHECKPOINT_SHA256 = {
    "mvtec": "90b95703879af490b6ce841e141625516db63d23fdaef4cf86731b3d7bb3b1bb",
    "visa": "777821da141eb57d159acef46868440faf773a2dd0acf5c276ec3f258c27edee",
}


def hf_checkpoint_path(train_dataset: str) -> str:
    """Path of the official epoch-15 checkpoint inside the Hugging Face repo."""
    return f"adaptclip_checkpoints/{checkpoint_dirname(train_dataset)}/epoch_{EPOCHS}.pth"
