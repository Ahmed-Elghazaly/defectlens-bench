"""Phase 5 data: folder-based meta.json, KSDD strips and split, zip extraction, the MPDD SharePoint copy, and the
link between our dataset/class names and the paper's tables."""

import csv
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from adaptclip_repro import compare, data, ksdd, meta, protocol

ROOT = Path(__file__).resolve().parents[1]


def touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def fake_folder_dataset(root: Path, dataset: str, train: int = 3, good: int = 2, bad: int = 2) -> None:
    """<cls>/{train/<normal>, test/<normal>, test/<defect>, ground_truth/<defect>} with empty files."""
    classes, normal = meta.FOLDER_DATASETS[dataset]
    suffix = meta.MASK_SUFFIX[dataset]
    for c in classes:
        for i in range(train):
            touch(root / c / "train" / normal / f"{i:03d}.png")
        for i in range(good):
            touch(root / c / "test" / normal / f"{i:03d}.png")
        for d in ("scratch", "bend"):
            for i in range(bad):
                touch(root / c / "test" / d / f"{i:03d}.bmp")
                touch(root / c / "ground_truth" / d / f"{i:03d}{suffix}.png")


# ---- meta.json for folder datasets ------------------------------------------------------------------------
@pytest.mark.parametrize("dataset", sorted(meta.FOLDER_DATASETS))
def test_folder_meta_counts_and_pairs(tmp_path, dataset):
    fake_folder_dataset(tmp_path, dataset)
    info = meta.write_meta(dataset, tmp_path, upstream=Path("unused"))
    n = len(meta.FOLDER_DATASETS[dataset][0])
    assert meta.count_meta(info) == {"classes": n, "train_normal": 3 * n, "test_normal": 2 * n,
                                     "test_anomaly": 4 * n, "train_anomaly": 0}
    assert json.loads((tmp_path / "meta.json").read_text()) == info
    item = info["test"][meta.FOLDER_DATASETS[dataset][0][0]][0]
    assert set(item) == {"img_path", "mask_path", "cls_name", "specie_name", "anomaly"}  # official MVTec fields
    for items in info["test"].values():  # every anomalous image carries the mask of the same name
        for it in items:
            if it["anomaly"]:
                assert Path(it["mask_path"]).stem == Path(it["img_path"]).stem + meta.MASK_SUFFIX[dataset]
            else:
                assert it["mask_path"] == ""


def test_folder_meta_species_sorted_and_normal_name(tmp_path):
    fake_folder_dataset(tmp_path, "btad")
    info = meta.write_folder_meta(tmp_path, ["01"], "ok")
    species = [it["specie_name"] for it in info["test"]["01"]]
    assert species == sorted(species)  # bend, ok, scratch: independent of the file system's listing order
    assert {it["specie_name"]: it["anomaly"] for it in info["test"]["01"]} == {"bend": 1, "ok": 0, "scratch": 1}


def test_folder_meta_stops_on_missing_mask(tmp_path):
    fake_folder_dataset(tmp_path, "mpdd")
    (tmp_path / "tubes" / "ground_truth" / "bend" / "001_mask.png").unlink()
    with pytest.raises(ValueError, match="images but"):
        meta.write_folder_meta(tmp_path, ["tubes"], "good")


def test_check_meta_catches_mispaired_mask(tmp_path, monkeypatch):
    """Same number of masks but one renamed: the i-th/i-th pairing would be wrong, check_meta must say so."""
    classes, normal = meta.FOLDER_DATASETS["dtd"]
    fake_folder_dataset(tmp_path, "dtd")
    gt = tmp_path / classes[0] / "ground_truth" / "scratch"
    (gt / "000_mask.png").rename(gt / "009_mask.png")
    info = meta.write_folder_meta(tmp_path, classes, normal)
    counts = meta.count_meta(info)
    counts.pop("train_anomaly")
    monkeypatch.setitem(meta.EXPECTED_COUNTS, "dtd", counts)  # counts right, so only the pairing can fail
    with pytest.raises(ValueError, match="does not belong to"):
        meta.check_meta("dtd", info, tmp_path)


def test_check_meta_counts_must_equal_table7(tmp_path):
    fake_folder_dataset(tmp_path, "ksdd")
    info = meta.write_meta("ksdd", tmp_path, upstream=Path("unused"))
    with pytest.raises(ValueError, match="counts"):
        meta.check_meta("ksdd", info, tmp_path)


def test_table7_counts_are_consistent_with_sources():
    """Regression on the numbers themselves: KSDD = 399 images x 3 strips; BTAD/MPDD/DTD = the counts read from the
    published archives on 2026-11-30 (KNOWLEDGE §3.3)."""
    k = meta.EXPECTED_COUNTS["ksdd"]
    assert k["train_normal"] + k["test_normal"] + k["test_anomaly"] == 399 * 3
    assert k["test_normal"] == -(-(k["train_normal"] + k["test_normal"]) * 25 // 100)  # sklearn rounds the test size up
    assert meta.EXPECTED_COUNTS["btad"] == {"classes": 3, "train_normal": 400 + 399 + 1000,
                                            "test_normal": 21 + 30 + 400, "test_anomaly": 49 + 200 + 41}


# ---- names line up with the paper ------------------------------------------------------------------------
@pytest.mark.parametrize("dataset", protocol.EXTRA_TEST_DATASETS)
def test_class_names_match_paper_per_class_table(dataset):
    """compare.py matches our per-class rows to the paper by name: a typo would silently drop the comparison."""
    with open(ROOT / "reference" / "paper_numbers.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["table"] == compare.PER_CLASS_TABLE[dataset]
                and r["dataset"] == compare.PAPER_DATASET[dataset] and r["method"] == "AdaptCLIP"]
    assert {r["category"] for r in rows} - {"mean"} == set(meta.FOLDER_DATASETS[dataset][0])


@pytest.mark.parametrize("dataset", protocol.EXTRA_TEST_DATASETS)
def test_directions_use_the_mvtec_checkpoint(dataset):
    d = protocol.DIRECTIONS[f"mvtec2{dataset}"]
    assert (d.train, d.test) == ("mvtec", dataset)
    assert dataset in meta.EXPECTED_COUNTS and dataset in data.MARKERS


# ---- KSDD preparation ------------------------------------------------------------------------------------
def test_strips_boundaries():
    rows = [s.shape[0] for s in ksdd.strips(np.zeros((1250, 5, 3)))]
    assert rows == [416, 417, 417] and sum(rows) == 1250  # n//3 and 2n//3 as in sdd-pre.py


def fake_kolektor(src: Path, defect_rows: dict[tuple[str, str], slice], parts: int = 3, folders: int = 4) -> None:
    """kosNN/PartM.jpg (grey gradient) + PartM_label.bmp (zeros, ones on `defect_rows`)."""
    for f in range(1, folders + 1):
        d = src / f"kos{f:02d}"
        d.mkdir(parents=True)
        for p in range(parts):
            image = np.full((30, 8, 3), 10 * f + p, np.uint8)
            label = np.zeros_like(image)
            if (d.name, f"Part{p}") in defect_rows:
                label[defect_rows[(d.name, f"Part{p}")]] = 255
            cv2.imwrite(str(d / f"Part{p}.jpg"), image)
            cv2.imwrite(str(d / f"Part{p}_label.bmp"), label)


def test_ksdd_prepare_counts_names_and_split(tmp_path):
    defects = {("kos02", "Part1"): slice(12, 14), ("kos04", "Part0"): slice(0, 30)}  # 1 strip + 3 strips
    fake_kolektor(tmp_path / "src", defects)
    counts = ksdd.prepare(tmp_path / "src", tmp_path / "out")
    assert counts == {"source_images": 12, "train_normal": 24, "test_normal": 8, "test_anomaly": 4}
    root = tmp_path / "out" / ksdd.CLASS
    assert sorted(p.name for p in (root / "test" / "defect").iterdir()) == [
        "kos02_Part1_1.png", "kos04_Part0_0.png", "kos04_Part0_1.png", "kos04_Part0_2.png"]
    assert sorted(p.name for p in (root / "ground_truth" / "defect").iterdir())[0] == "kos02_Part1_1_mask.png"
    # the split is sklearn's, applied to the normal strips in sorted walk order
    names = [f"kos{f:02d}_Part{p}_{i}" for f in range(1, 5) for p in range(3) for i in range(3)]
    normal = [n for n in names if not n.startswith(("kos02_Part1_1", "kos04_Part0_"))]
    _, expected_test = train_test_split(normal, test_size=0.25, random_state=42)
    assert sorted(p.stem for p in (root / "test" / "good").iterdir()) == sorted(expected_test)
    # a strip keeps its pixels (PNG is lossless): strip 1 of kos01/Part2 is rows 10..19 of that image
    strip = cv2.imread(str(next((root).rglob("kos01_Part2_1.png"))))
    assert strip.shape == (10, 8, 3)
    # and the result feeds the meta writer and its checks (except Table 7's full-size counts)
    info = meta.write_meta("ksdd", tmp_path / "out", upstream=Path("unused"))
    assert meta.count_meta(info)["test_anomaly"] == 4


def test_ksdd_prepare_does_not_depend_on_creation_order(tmp_path):
    fake_kolektor(tmp_path / "a", {}, folders=3)
    fake_kolektor(tmp_path / "b", {}, folders=3)
    (tmp_path / "b" / "kos01").rename(tmp_path / "b" / "tmp")  # different inode/creation order, same names
    (tmp_path / "b" / "tmp").rename(tmp_path / "b" / "kos01")
    ksdd.prepare(tmp_path / "a", tmp_path / "out_a")
    ksdd.prepare(tmp_path / "b", tmp_path / "out_b")
    listing = lambda r: sorted(str(p.relative_to(r)) for p in r.rglob("*.png"))  # noqa: E731
    assert listing(tmp_path / "out_a") == listing(tmp_path / "out_b")


def test_ksdd_prepare_stops_on_bad_input(tmp_path):
    fake_kolektor(tmp_path / "src", {}, folders=1)
    (tmp_path / "src" / "kos01" / "Part0_label.bmp").unlink()
    with pytest.raises(ValueError, match="missing"):
        ksdd.prepare(tmp_path / "src", tmp_path / "out")
    (tmp_path / "out2").mkdir()
    with pytest.raises(FileExistsError):
        ksdd.prepare(tmp_path / "src", tmp_path / "out2")


# ---- extraction and the SharePoint copy --------------------------------------------------------------------
def test_extract_zip_finds_root(tmp_path):
    archive = tmp_path / "btad.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("BTech_Dataset_transformed/01/train/ok/0000.bmp", b"x")
        z.writestr("README.txt", b"readme")
    root = data.extract(archive, tmp_path / "x", data.MARKERS["btad"])
    assert root == tmp_path / "x" / "BTech_Dataset_transformed"
    with pytest.raises(FileExistsError):
        data.extract(archive, tmp_path / "x", data.MARKERS["btad"])


class FakeSharePoint:
    """build_opener() stand-in: a share page, folder/file listings, and file contents."""

    def __init__(self, tree: dict[str, bytes], listed_sizes: dict[str, int] | None = None):
        self.tree, self.listed = tree, listed_sizes or {}

    def open(self, request, timeout=None):  # noqa: ARG002
        url = request if isinstance(request, str) else request.full_url
        from urllib.parse import unquote
        url = unquote(url)
        if url == "https://share":
            return io.BytesIO(b"<html>")
        path = url.split("('", 1)[1].split("')", 1)[0]
        if url.endswith("/Folders"):
            subs = {k[len(path) + 1:].split("/")[0] for k in self.tree if k.startswith(path + "/")
                    and "/" in k[len(path) + 1:]}
            return io.BytesIO(json.dumps({"value": [{"Name": s} for s in sorted(subs)]}).encode())
        if url.endswith("/Files"):
            files = [k for k in self.tree if k.startswith(path + "/") and "/" not in k[len(path) + 1:]]
            return io.BytesIO(json.dumps({"value": [{"Name": k.rsplit("/", 1)[1],
                                                      "Length": str(self.listed.get(k, len(self.tree[k])))}
                                                     for k in files]}).encode())
        return io.BytesIO(self.tree[path])


def test_sharepoint_folder_copy(tmp_path, monkeypatch):
    tree = {"/D/MPDD/tubes/train/good/000.png": b"abc", "/D/MPDD/tubes/ground_truth/bad/000_mask.png": b"m",
            "/D/MPDD/readme.txt": b"r"}
    monkeypatch.setattr(data.urllib.request, "build_opener", lambda *a: FakeSharePoint(tree))
    records = data.download_sharepoint_folder("https://share", "https://site", "/D/MPDD", tmp_path / "mpdd")
    assert [r["file"] for r in records] == ["readme.txt", "tubes/ground_truth/bad/000_mask.png",
                                            "tubes/train/good/000.png"]
    assert (tmp_path / "mpdd" / "tubes" / "train" / "good" / "000.png").read_bytes() == b"abc"
    assert records[2]["bytes"] == 3 and len(records[2]["sha256"]) == 64


def test_sharepoint_folder_copy_checks_sizes(tmp_path, monkeypatch):
    tree = {"/D/MPDD/a.png": b"abc"}
    monkeypatch.setattr(data.urllib.request, "build_opener",
                        lambda *a: FakeSharePoint(tree, listed_sizes={"/D/MPDD/a.png": 4}))
    with pytest.raises(ValueError, match="the folder lists 4"):
        data.download_sharepoint_folder("https://share", "https://site", "/D/MPDD", tmp_path / "mpdd")
