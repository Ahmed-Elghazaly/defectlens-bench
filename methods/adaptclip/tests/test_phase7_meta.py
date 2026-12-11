"""Phase 7 meta.json writers on toy copies of each layout: HeadCT, BrainMRI, ISIC, ClinicDB/ColonDB, TN3K,
KSDD2, DAGM (labels, masks, reference pools, refusal of a missing mask)."""

import json

import numpy as np
import pytest
from PIL import Image

from adaptclip_repro import meta


def png(path, value=0, size=(8, 8)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full(size, value, np.uint8)).save(path)


def test_headct_labels_and_normal_pool(tmp_path):
    for i in range(4):
        png(tmp_path / "head_ct" / "head_ct" / f"{i:03d}.png")
    (tmp_path / "labels.csv").write_text("id, hemorrhage\n0,1\n1,0\n2,1\n3,0\n")
    info = meta.write_medical_meta("headct", tmp_path, normal_references=True)
    test = info["test"]["headct"]
    assert [(i["img_path"], i["anomaly"]) for i in test] == [
        ("head_ct/head_ct/000.png", 1), ("head_ct/head_ct/001.png", 0), ("head_ct/head_ct/002.png", 1),
        ("head_ct/head_ct/003.png", 0)]
    assert all(i["mask_path"] == "" for i in test)
    assert [i["img_path"] for i in info["train"]["headct"]] == ["head_ct/head_ct/001.png", "head_ct/head_ct/003.png"]
    assert json.loads((tmp_path / "meta.json").read_text()) == info


def test_brainmri_like_br35h(tmp_path):
    png(tmp_path / "no" / "a.jpg")
    png(tmp_path / "yes" / "Y1.jpg")
    info = meta.write_medical_meta("brainmri", tmp_path)
    assert [(i["img_path"], i["anomaly"]) for i in info["test"]["brainmri"]] == [("no/a.jpg", 0), ("yes/Y1.jpg", 1)]
    assert info["train"] == {}


@pytest.mark.parametrize("dataset,images,masks,img,mask", [
    ("isic", "ISBI2016_ISIC_Part1_Test_Data", "ISBI2016_ISIC_Part1_Test_GroundTruth", "ISIC_0000003.jpg",
     "ISIC_0000003_Segmentation.png"),
    ("clinicdb", "images", "masks", "1.png", "1.png"),
    ("colondb", "images", "masks", "10.png", "10.png"),
    ("tn3k", "test-image", "test-mask", "0001.jpg", "0001.jpg"),
])
def test_pixel_sets(tmp_path, dataset, images, masks, img, mask):
    png(tmp_path / images / img)
    png(tmp_path / masks / mask, 255)
    info = meta.write_medical_meta(dataset, tmp_path)
    assert info["test"][dataset] == [{"img_path": f"{images}/{img}", "mask_path": f"{masks}/{mask}",
                                      "cls_name": dataset, "specie_name": "anomaly", "anomaly": 1}]
    (tmp_path / masks / mask).unlink()
    with pytest.raises(ValueError, match="no mask"):
        meta.write_medical_meta(dataset, tmp_path)


def test_ksdd2_labels_from_masks(tmp_path):
    for phase, ids in (("train", (10, 11)), ("test", (20, 21))):
        for i in ids:
            png(tmp_path / phase / f"{i}.png")
            png(tmp_path / phase / f"{i}_GT.png", 255 if i % 2 else 0)
    info = meta.write_ksdd2_meta(tmp_path)
    assert [(i["img_path"], i["anomaly"], i["mask_path"]) for i in info["test"]["ksdd2"]] == [
        ("test/20.png", 0, ""), ("test/21.png", 1, "test/21_GT.png")]
    assert [i["img_path"] for i in info["train"]["ksdd2"]] == ["train/10.png"]  # defective training image left out


def test_dagm_labels_from_labels_txt(tmp_path):
    for cls in ("Class1", "Class10", "Class2"):
        for split in ("Train", "Test"):
            d = tmp_path / cls / split
            png(d / "0001.PNG")
            png(d / "0002.PNG")
            png(d / "Label" / "0002_label.PNG", 255)
            (d / "Label" / "Labels.txt").write_text("1\n1\t0\t0001.PNG\t0\t0\n2\t1\t0002.PNG\t0\t0002_label.PNG\n")
    info = meta.write_dagm_meta(tmp_path)
    assert list(info["test"]) == ["Class1", "Class2", "Class10"]  # numeric order
    assert [(i["img_path"], i["anomaly"], i["mask_path"]) for i in info["test"]["Class2"]] == [
        ("Class2/Test/0001.PNG", 0, ""), ("Class2/Test/0002.PNG", 1, "Class2/Test/Label/0002_label.PNG")]
    assert [i["img_path"] for i in info["train"]["Class1"]] == ["Class1/Train/0001.PNG"]
    png(tmp_path / "Class1" / "Test" / "0003.PNG")  # an image Labels.txt does not list
    with pytest.raises(ValueError, match="Labels.txt"):
        meta.write_dagm_meta(tmp_path)


def test_expected_counts_cover_phase7():
    for d in ("headct", "brainmri", "isic", "clinicdb", "colondb", "tn3k", "ksdd2", "dagm"):
        assert d in meta.EXPECTED_COUNTS
    assert meta.EXPECTED_COUNTS["dagm"]["test_normal"] + meta.EXPECTED_COUNTS["dagm"]["test_anomaly"] == 8050


def test_link_dagm_and_find_root(tmp_path):
    from adaptclip_repro import data

    src = tmp_path / "in" / "DAGM_KaggleUpload"
    for i in range(1, 11):
        (src / f"Class{i}" / "Test").mkdir(parents=True)
    assert data.find_root_with(tmp_path / "in", ("Class1", "Class10")) == src
    linked = data.link_dagm(src, tmp_path / "work" / "dagm")
    assert (linked / "Class7" / "Test").is_dir() and (linked / "Class7").is_symlink()
    with pytest.raises(FileNotFoundError):
        data.find_root_with(tmp_path, ("nothere",))


def test_ksdd2_duplicate_training_pair_is_skipped(tmp_path):
    """The real zip holds 'train/10301 (copy).png' + its mask copy (data3-v1 failed on it); they must not count."""
    import numpy as np
    from PIL import Image

    for split in ("train", "test"):
        (tmp_path / split).mkdir()
    for name in ("train/10301.png", "train/10301 (copy).png", "test/1.png"):
        Image.fromarray(np.zeros((4, 4), np.uint8)).save(tmp_path / name)
    for name in ("train/10301_GT.png", "train/10301_GT (copy).png", "test/1_GT.png"):
        Image.fromarray(np.zeros((4, 4), np.uint8)).save(tmp_path / name)
    info = meta.write_ksdd2_meta(tmp_path)
    assert [i["img_path"] for i in info["train"]["ksdd2"]] == ["train/10301.png"]


def test_dagm_description_check_uses_totals_not_an_exact_defect_split():
    counts = {cls: {"Train": [n // 2 + 2, d // 2 - 2], "Test": [n // 2 - 2, d // 2 + 2]}
              for cls, (n, d) in meta.DAGM_DESCRIPTION.items()}  # 50/50 by images, defects not halved exactly
    meta.check_dagm_description(counts)
    counts["Class7"]["Test"][1] += 1
    with pytest.raises(ValueError, match="Class7"):
        meta.check_dagm_description(counts)
    assert sum(sum(c["Test"]) for c in counts.values()) == 8051  # the broken one only


def test_dagm_label_counts_reads_labels_txt(tmp_path):
    for cls in meta.DAGM_DESCRIPTION:
        for split in ("Train", "Test"):
            d = tmp_path / cls / split / "Label"
            d.mkdir(parents=True)
            d.joinpath("Labels.txt").write_text("No.\n1\t0\t0001.PNG\t0\t0\n2\t1\t0002.PNG\t0\t0002_label.PNG\n")
    assert meta.dagm_label_counts(tmp_path)["Class3"] == {"Train": [1, 1], "Test": [1, 1]}
