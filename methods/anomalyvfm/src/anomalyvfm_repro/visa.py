"""Re-organise the VisA archive into the "1cls" layout AnomalyVFM's loader reads, with spot-diff's own script.

Why: datasets/visa.py globs <root>/visa/<cls>/test/*/*.JPG and reads masks from ground_truth/bad/<id>.png
(K§2.1): spot-diff's `utils/prepare_data.py --split-type 1cls` layout, not the raw archive. We run that script
unchanged (kept byte-identical in reference/spot-diff/, hash-checked) with the pinned split file, then check the
per-class counts against the split file (test: 962 normal + 1,200 anomalous). It copies images byte for byte and
binarises masks (any non-zero -> 255).
Also here: the data-root word check. The official loaders decide labels and mask paths with substring tests on
the whole path ("bad"/"good" in path; str.replace of every "train"/"test"), so a root containing any of those words
silently mislabels or breaks every sample (K§2.1, K§3.3).
"""

import csv
import hashlib
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "reference" / "spot-diff" / "prepare_data.py"
SCRIPT_SHA256 = "bb87854a2cb4713bb47970dec28ebd2e002b2e9e7c2e5b6ff91db700cac89e6f"
SPLIT_SHA256 = "a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995"  # split_csv/1cls.csv @ 2a692ab
CLASSES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3",
           "pcb4", "pipe_fryum"]
UNSAFE_WORDS = ("train", "test", "good", "bad")


def check_data_root(path: Path) -> None:
    """Refuse a data root whose path contains a word the official loaders test for (see module doc).

    The loaders see the path string we pass them, so that string is checked (absolute, symlinks not resolved:
    a Kaggle input mount may resolve to an unrelated real path)."""
    text = str(Path(path).absolute())
    found = [w for w in UNSAFE_WORDS if w in text]
    if found:
        raise ValueError(f"{text} contains {found}: the official loaders would mislabel samples or miss masks; "
                         "use a folder path without these words")


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expected_counts(split_csv: Path) -> dict[str, Counter]:
    """class -> Counter of 'train_good', 'test_good', 'test_bad' (= masks) from the split file."""
    out = {c: Counter() for c in CLASSES}
    with open(split_csv, newline="") as f:
        for row in csv.DictReader(f):
            label = "good" if row["label"] == "normal" else "bad"
            out[row["object"]][f"{row['split']}_{label}"] += 1
    return out


def found_counts(root_1cls: Path) -> dict[str, Counter]:
    out = {}
    for c in CLASSES:
        base = root_1cls / c
        out[c] = Counter({k: v for k, v in {
            "train_good": len(list((base / "train" / "good").glob("*.JPG"))),
            "test_good": len(list((base / "test" / "good").glob("*.JPG"))),
            "test_bad": len(list((base / "test" / "bad").glob("*.JPG"))),
        }.items() if v})
        masks = len(list((base / "ground_truth" / "bad").glob("*.png")))
        if masks != out[c]["test_bad"]:
            raise RuntimeError(f"{c}: {masks} masks for {out[c]['test_bad']} anomalous test images")
    return out


def prepare(visa_root: Path, split_csv: Path, save_folder: Path, split_sha256: str = SPLIT_SHA256) -> Path:
    """Run spot-diff's script into save_folder/1cls and check every count; return that folder (= <data root>/visa)."""
    if _sha256(SCRIPT) != SCRIPT_SHA256:
        raise RuntimeError(f"{SCRIPT} is not the pinned spot-diff script")
    if _sha256(split_csv) != split_sha256:
        raise RuntimeError(f"{split_csv} is not the pinned split file")
    if save_folder.exists():
        raise FileExistsError(f"{save_folder} exists; use a fresh folder")
    check_data_root(save_folder)
    cmd = [sys.executable, "-I", str(SCRIPT), "--split-type", "1cls", "--data-folder", str(visa_root),
           "--save-folder", str(save_folder), "--split-file", str(split_csv)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    root = save_folder / "1cls"
    expected, found = expected_counts(split_csv), found_counts(root)
    if found != expected:
        bad = {c: (dict(found[c]), dict(expected[c])) for c in CLASSES if found[c] != expected[c]}
        raise RuntimeError(f"VisA 1cls counts differ from the split file (found, expected): {bad}")
    return root


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--visa-root", type=Path, required=True, help="extracted archive (contains candle/Data/...)")
    p.add_argument("--split-csv", type=Path, required=True)
    p.add_argument("--save-folder", type=Path, required=True)
    a = p.parse_args()
    root = prepare(a.visa_root, a.split_csv, a.save_folder)
    total = Counter()
    for c in expected_counts(a.split_csv).values():
        total += c
    print(f"ready: {root}  {dict(total)}")


if __name__ == "__main__":
    main()
