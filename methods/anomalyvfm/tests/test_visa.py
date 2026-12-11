"""VisA 1cls re-organisation with spot-diff's own script, checked by counts and by AnomalyVFM's loader (S5)."""

import csv
import importlib.util
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from anomalyvfm_repro import visa

SPLIT = visa.REPO_ROOT / "reference" / "spot-diff" / "1cls.csv"


def safe_tmp() -> Path:
    """A temp folder whose path has none of the loader words (pytest's tmp_path contains 'pytest' -> 'test')."""
    while True:
        d = Path(tempfile.mkdtemp(prefix="vfm_"))
        if not any(w in str(d.resolve()) for w in visa.UNSAFE_WORDS):
            return d


@pytest.fixture()
def tiny_visa():
    """Raw-archive layout for 2 classes (3 normal, 2 anomalous each), a split file for it, a fresh output folder."""
    root = safe_tmp()
    raw, rows = root / "raw", []
    rng = np.random.default_rng(0)
    for cls in ("candle", "pcb1"):
        for sub in ("Images/Normal", "Images/Anomaly", "Masks/Anomaly"):
            (raw / cls / "Data" / sub).mkdir(parents=True)
        for i in range(3):
            Image.fromarray(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)).save(raw / cls / "Data/Images/Normal" / f"{i:04d}.JPG")
            rows.append([cls, "train" if i < 2 else "test", "normal", f"{cls}/Data/Images/Normal/{i:04d}.JPG", ""])
        for i in range(2):
            Image.fromarray(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)).save(raw / cls / "Data/Images/Anomaly" / f"{i:03d}.JPG")
            mask = np.zeros((16, 16), np.uint8)
            mask[2:6, 2:6], mask[8:10, 8:12] = 1, 7  # non-binary values: the script must make them 255
            Image.fromarray(mask).save(raw / cls / "Data/Masks/Anomaly" / f"{i:03d}.png")
            rows.append([cls, "test", "anomaly", f"{cls}/Data/Images/Anomaly/{i:03d}.JPG",
                         f"{cls}/Data/Masks/Anomaly/{i:03d}.png"])
    split = root / "split.csv"
    with open(split, "w", newline="") as f:
        csv.writer(f).writerows([["object", "split", "label", "image", "mask"], *rows])
    return {"raw": raw, "split": split, "out": root / "visa_out"}


def load_visa_class(tree: Path, root: Path, cls: str):
    spec = importlib.util.spec_from_file_location("vfm_visa", tree / "datasets" / "visa.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import torchvision.transforms as T

    # test.py passes the backbone's image transform and a Resize mask transform (the class defaults cannot be used)
    return mod.VisATestDataset(str(root), cls, T.Compose([T.ToTensor()]), T.Compose([T.Resize((16, 16))]))


def test_pinned_split_counts():
    assert visa._sha256(SPLIT) == visa.SPLIT_SHA256
    counts = visa.expected_counts(SPLIT)
    total = sum(counts.values(), start=__import__("collections").Counter())
    assert dict(total) == {"train_good": 8659, "test_good": 962, "test_bad": 1200}  # K§3.3
    assert set(counts) == set(visa.CLASSES)


def test_prepare_runs_spot_diff_and_the_official_loader_reads_it(tiny_visa, anomalyvfm_dir):
    sha = visa._sha256(tiny_visa["split"])
    root = visa.prepare(tiny_visa["raw"], tiny_visa["split"], tiny_visa["out"], split_sha256=sha)
    assert root == tiny_visa["out"] / "1cls"
    src = tiny_visa["raw"] / "pcb1" / "Data/Images/Anomaly/001.JPG"
    assert (root / "pcb1/test/bad/001.JPG").read_bytes() == src.read_bytes()  # copied byte for byte
    assert set(np.unique(np.array(Image.open(root / "pcb1/ground_truth/bad/001.png")))) == {0, 255}
    ds = load_visa_class(anomalyvfm_dir, root, "pcb1")
    assert len(ds) == 3  # 1 normal + 2 anomalous test images
    labels = [ds[i]["is_anom"] for i in range(len(ds))]
    assert labels == [1.0, 1.0, 0.0]  # sorted glob: test/bad before test/good; masks found for both
    assert ds[0]["mask"].sum() > 0 and ds[2]["mask"].sum() == 0


def test_count_mismatch_is_an_error(tiny_visa):
    rows = tiny_visa["split"].read_text().splitlines()
    rows.append(rows[-1])  # the same anomalous image twice: the copy overwrites, the count no longer matches
    tiny_visa["split"].write_text("\n".join(rows) + "\n")
    with pytest.raises(RuntimeError, match="counts differ"):
        visa.prepare(tiny_visa["raw"], tiny_visa["split"], tiny_visa["out"],
                     split_sha256=visa._sha256(tiny_visa["split"]))


def test_wrong_split_file_or_existing_folder_are_refused(tiny_visa):
    with pytest.raises(RuntimeError, match="not the pinned split"):
        visa.prepare(tiny_visa["raw"], tiny_visa["split"], tiny_visa["out"])
    tiny_visa["out"].mkdir()
    with pytest.raises(FileExistsError):
        visa.prepare(tiny_visa["raw"], tiny_visa["split"], tiny_visa["out"],
                     split_sha256=visa._sha256(tiny_visa["split"]))


@pytest.mark.parametrize("word", visa.UNSAFE_WORDS)
def test_data_root_words_are_refused(word):
    with pytest.raises(ValueError, match="contains"):
        visa.check_data_root(Path(f"/kaggle/tmp/my_{word}_sets"))
    visa.check_data_root(Path("/kaggle/tmp/vfm_sets"))
