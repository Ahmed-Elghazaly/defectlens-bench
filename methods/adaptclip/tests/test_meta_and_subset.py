"""meta.json via the official writers on fake folder trees, our count/mask checks, and rehearsal subsets."""

import json
from pathlib import Path

import pytest

from adaptclip_repro import meta
from adaptclip_repro.subset import make_subset_root

MVTEC = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill", "screw",
         "tile", "toothbrush", "transistor", "wood", "zipper"]
VISA = ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3",
        "pcb4", "pipe_fryum"]


def touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def fake_mvtec(root: Path, train: int = 3, good: int = 2, defects: dict[str, int] | None = None) -> None:
    """MVTec layout <cls>/{train/good, test/<defect>, ground_truth/<defect>} with empty files."""
    defects = defects or {"crack": 2, "scratch": 1}
    for c in MVTEC:
        for i in range(train):
            touch(root / c / "train" / "good" / f"{i:03d}.png")
        for i in range(good):
            touch(root / c / "test" / "good" / f"{i:03d}.png")
        for d, n in defects.items():
            for i in range(n):
                touch(root / c / "test" / d / f"{i:03d}.png")
                touch(root / c / "ground_truth" / d / f"{i:03d}_mask.png")


def fake_visa(root: Path) -> None:
    """VisA raw layout plus split_csv/1cls.csv (columns object,split,label,image,mask) with 2+1+1 rows per class."""
    rows = ["object,split,label,image,mask"]
    for c in VISA:
        for split, label, name in (("train", "normal", "0001"), ("train", "normal", "0002"),
                                   ("test", "normal", "0003"), ("test", "anomaly", "0004")):
            kind = "Normal" if label == "normal" else "Anomaly"
            img = f"{c}/Data/Images/{kind}/{name}.JPG"
            mask = f"{c}/Data/Masks/Anomaly/{name}.png" if label == "anomaly" else ""
            touch(root / img)
            if mask:
                touch(root / mask)
            rows.append(f"{c},{split},{label},{img},{mask}")
    touch(root / "split_csv" / "1cls.csv")
    (root / "split_csv" / "1cls.csv").write_text("\n".join(rows) + "\n")


def test_official_mvtec_writer_on_fake_tree(tmp_path, upstream_dir, monkeypatch):
    fake_mvtec(tmp_path)
    data = meta.write_meta("mvtec", tmp_path, upstream_dir)
    assert meta.count_meta(data) == {"classes": 15, "train_normal": 45, "test_normal": 30, "test_anomaly": 45,
                                     "train_anomaly": 0}
    item = next(i for i in data["test"]["bottle"] if i["anomaly"])
    assert item["mask_path"] == item["img_path"].replace("/test/", "/ground_truth/").replace(".png", "_mask.png")
    monkeypatch.setitem(meta.EXPECTED_COUNTS, "mvtec",
                        {"classes": 15, "train_normal": 45, "test_normal": 30, "test_anomaly": 45})
    assert meta.check_meta("mvtec", data, tmp_path)["test_anomaly"] == 45


def test_mask_mispairing_is_caught(tmp_path, upstream_dir, monkeypatch):
    fake_mvtec(tmp_path)
    # one mask file renamed: the official writer pairs by sorted position, silently shifting the masks
    gt = tmp_path / "bottle" / "ground_truth" / "crack"
    (gt / "000_mask.png").rename(gt / "009_mask.png")
    data = meta.write_meta("mvtec", tmp_path, upstream_dir)
    monkeypatch.setitem(meta.EXPECTED_COUNTS, "mvtec",
                        {"classes": 15, "train_normal": 45, "test_normal": 30, "test_anomaly": 45})
    with pytest.raises(ValueError, match="does not belong"):
        meta.check_meta("mvtec", data, tmp_path)


def test_wrong_counts_are_caught(tmp_path, upstream_dir):
    fake_mvtec(tmp_path)
    with pytest.raises(ValueError, match="counts"):
        meta.check_meta("mvtec", meta.write_meta("mvtec", tmp_path, upstream_dir), tmp_path)


def test_official_visa_writer_on_fake_tree(tmp_path, upstream_dir, monkeypatch):
    fake_visa(tmp_path)
    data = meta.write_meta("visa", tmp_path, upstream_dir)
    monkeypatch.setitem(meta.EXPECTED_COUNTS, "visa",
                        {"classes": 12, "train_normal": 24, "test_normal": 12, "test_anomaly": 12})
    assert meta.check_meta("visa", data, tmp_path)["train_normal"] == 24
    assert data["test"]["pcb1"][1]["mask_path"] == "pcb1/Data/Masks/Anomaly/0004.png"


def test_missing_image_is_caught(tmp_path, upstream_dir, monkeypatch):
    fake_visa(tmp_path)
    data = meta.write_meta("visa", tmp_path, upstream_dir)
    (tmp_path / "candle" / "Data" / "Images" / "Normal" / "0003.JPG").unlink()
    monkeypatch.setitem(meta.EXPECTED_COUNTS, "visa",
                        {"classes": 12, "train_normal": 24, "test_normal": 12, "test_anomaly": 12})
    with pytest.raises(ValueError, match="missing image"):
        meta.check_meta("visa", data, tmp_path)


def test_subset_keeps_both_labels_and_links_folders(tmp_path, upstream_dir):
    src = tmp_path / "mvtec"
    fake_mvtec(src)
    meta.write_meta("mvtec", src, upstream_dir)
    dst = tmp_path / "subset"
    assert make_subset_root(src, dst, ["bottle"], n_normal=2, n_anomaly=2) == {"bottle": 4}
    sub = json.loads((dst / "meta.json").read_text())
    assert [i["anomaly"] for i in sub["test"]["bottle"]] == [0, 0, 1, 1]
    assert len(sub["train"]["bottle"]) == 3  # references are drawn from the whole train split
    assert (dst / "bottle").is_symlink()
    assert all((dst / i["img_path"]).is_file() for i in sub["test"]["bottle"])


def test_subset_can_shorten_the_train_split(tmp_path, upstream_dir):
    src = tmp_path / "mvtec"
    fake_mvtec(src)
    meta.write_meta("mvtec", src, upstream_dir)
    make_subset_root(src, tmp_path / "s", ["bottle"], n_normal=1, n_anomaly=1, n_train=2)
    full = json.loads((src / "meta.json").read_text())["train"]["bottle"]
    assert json.loads((tmp_path / "s" / "meta.json").read_text())["train"]["bottle"] == full[:2]


def test_subset_refuses_too_few_images_and_reused_folder(tmp_path, upstream_dir):
    src = tmp_path / "mvtec"
    fake_mvtec(src)
    meta.write_meta("mvtec", src, upstream_dir)
    with pytest.raises(ValueError, match="asked"):
        make_subset_root(src, tmp_path / "a", ["bottle"], n_normal=5, n_anomaly=1)
    (tmp_path / "b").mkdir()
    with pytest.raises(FileExistsError):
        make_subset_root(src, tmp_path / "b", ["bottle"], n_normal=1, n_anomaly=1)
