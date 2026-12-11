"""Medical test-set sources and records (registry M-data): sizes as read on 2026-12-01, archive listings, copies."""

import json
import zipfile

from anomalyvfm_repro import medsets


def test_sources_are_the_registered_ones():
    by = {a.key: a for a in medsets.ARCHIVES}
    assert sum(a.nbytes for a in medsets.ARCHIVES) == 1_027_219_850  # about 1.0 GB in all
    assert by["endotect_test"].dest.endswith("EndoTect_2020_Segmentation_Test_Dataset.zip")  # the loader's folder
    assert all(a.sha256 is None and a.url.startswith("https://") for a in medsets.ARCHIVES)
    assert all("confirm=t" in a.url for a in medsets.ARCHIVES if "drive.usercontent" in a.url)
    assert set(medsets.KAGGLE_COPIES) == set(medsets.COPY_COUNTS)


def test_zip_listing_counts_folders_and_flags_members_that_escape(tmp_path):
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("Root/images/1.png", b"x")
        f.writestr("Root/images/2.png", b"x")
        f.writestr("Root/masks/1.PNG", b"x")
        f.writestr("Root/", b"")  # a folder entry is not a file
        f.writestr("../evil.txt", b"x")
    got = medsets.zip_listing(z)
    assert got["files"] == 4 and got["unsafe_members"] == ["../evil.txt"]
    assert got["folders"]["Root/images"] == {"files": 2, "suffixes": {".png": 2}}
    assert got["folders"]["Root/masks"] == {"files": 1, "suffixes": {".png": 1}}


def test_copies_are_hashed_and_counted(tmp_path):
    src = tmp_path / "in"
    for name in ("yes/Y1.jpg", "yes/Y2.png", "no/1 no.jpeg"):
        (src / name).parent.mkdir(parents=True, exist_ok=True)
        (src / name).write_bytes(name.encode())
    got = medsets.copy_parts(src, ["yes", "no"], tmp_path / "out")
    assert {k: v["files"] for k, v in got.items()} == {"yes": 2, "no": 1}
    again = medsets.copy_parts(src, ["yes", "no"], tmp_path / "out2")
    assert got == again  # the list hash depends only on names and contents
    assert medsets.check_counts({"brainmri": got}, {"brainmri": {"yes": 2, "no": 2}}) == ["brainmri/no: 1 files, expected 2"]


def test_verify_finds_a_changed_archive_or_copy(tmp_path):
    (tmp_path / "isic").mkdir()
    (tmp_path / "isic" / "a.zip").write_bytes(b"zip")
    src = tmp_path / "src"
    (src / "yes").mkdir(parents=True)
    (src / "yes" / "Y1.jpg").write_bytes(b"1")
    (src / "labels.csv").write_text("id, hemorrhage\n0,1\n")
    manifest = {"archives": {"isic_test_data": {"file": "isic/a.zip", "sha256": medsets.sha256_file(tmp_path / "isic" / "a.zip")}},
                "copies": {"headct": {"parts": medsets.copy_parts(src, ["yes", "labels.csv"], tmp_path / "headct")}}}
    assert medsets.verify(tmp_path, manifest) == []
    (tmp_path / "headct" / "yes" / "Y1.jpg").write_bytes(b"2")
    (tmp_path / "isic" / "a.zip").write_bytes(b"zap")
    assert medsets.verify(tmp_path, manifest) == ["isic_test_data: SHA-256 differs", "headct/yes: list hash differs"]


def test_extract_archive_unpacks_and_refuses_escaping_members(tmp_path):
    import pytest

    from anomalyvfm_repro import notebook

    good = tmp_path / "g.zip"
    with zipfile.ZipFile(good, "w") as z:
        z.writestr("Root/images/1.png", b"x")
    notebook.extract_archive(good, tmp_path / "out")
    assert (tmp_path / "out" / "Root" / "images" / "1.png").read_bytes() == b"x"
    bad = tmp_path / "b.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../evil.txt", b"x")
    with pytest.raises(RuntimeError, match="leave the folder"):
        notebook.extract_archive(bad, tmp_path / "out2")
    assert not (tmp_path / "evil.txt").exists()


def test_headct_layout_puts_each_image_under_its_label(tmp_path):
    import pytest

    copy = tmp_path / "headct"
    (copy / "head_ct" / "head_ct").mkdir(parents=True)
    for i in range(3):
        (copy / "head_ct" / "head_ct" / f"{i:03d}.png").write_bytes(bytes([i]))
    (copy / "labels.csv").write_text("id, hemorrhage\n0,1\n1,0\n2,1\n")  # the real file's header has the space
    got = medsets.headct_layout(copy, tmp_path / "HeadCT")
    assert got == {"good": 1, "hemorrhage": 2}
    assert (tmp_path / "HeadCT" / "test" / "good" / "001.png").read_bytes() == bytes([1])
    assert sorted(p.name for p in (tmp_path / "HeadCT" / "test" / "hemorrhage").iterdir()) == ["000.png", "002.png"]
    (copy / "labels.csv").write_text("id, hemorrhage\n0,1\n2,0\n")  # a gap in the ids
    with pytest.raises(ValueError, match="expected ids"):
        medsets.headct_layout(copy, tmp_path / "H2")


def toy_polyp_zip(path, clinic=3, kvasir=2, drop_mask=None):
    """A zip laid out as figshare's DataSet.zip: <set>/images/*.png and <set>/masks/*.png with the same names."""
    with zipfile.ZipFile(path, "w") as z:
        for s, n in (("CVC-ClinicDB", clinic), ("Kvasir", kvasir), ("CVC-ColonDB", 1), ("CVC-300", 1)):
            for i in range(n):
                z.writestr(f"{s}/images/{i}.png", f"{s}{i}".encode())
                if (s, i) != drop_mask:
                    z.writestr(f"{s}/masks/{i}.png", f"m{s}{i}".encode())
    return path


def test_polyp_file_is_checked_by_size_md5_and_sha256(tmp_path, monkeypatch):
    import dataclasses
    import hashlib

    import pytest

    z = toy_polyp_zip(tmp_path / "DataSet.zip")
    data = z.read_bytes()
    assert medsets.md5_file(z) == hashlib.md5(data).hexdigest()
    monkeypatch.setattr(medsets, "POLYP_FIGSHARE", dataclasses.replace(
        medsets.POLYP_FIGSHARE, nbytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
    monkeypatch.setattr(medsets, "POLYP_FIGSHARE_MD5", hashlib.md5(data).hexdigest())
    medsets.check_polyp_file(z)  # the right file passes
    medsets.polyp_upload_dir(z, tmp_path / "up", "someone")
    assert (tmp_path / "up" / "DataSet.zip.raw").read_bytes() == data  # stored unchanged, under a name Kaggle keeps
    meta = json.loads((tmp_path / "up" / "dataset-metadata.json").read_text())
    assert meta["id"] == "someone/anomalyvfm-repro-polyp" and "isPrivate" not in meta and "public" not in str(meta)
    assert 20 <= len(meta["subtitle"]) <= 80 and 6 <= len(meta["title"]) <= 50  # Kaggle's limits (K§4)
    z.write_bytes(data[:10] + bytes([data[10] ^ 1]) + data[11:])  # same size, one bit changed
    with pytest.raises(RuntimeError, match="not figshare's DataSet.zip"):
        medsets.check_polyp_file(z)
    with pytest.raises(RuntimeError):
        medsets.polyp_upload_dir(z, tmp_path / "up2", "someone")
    assert not (tmp_path / "up2").exists()  # nothing written for a wrong file


def test_the_recorded_polyp_file_is_figshares():
    a = medsets.POLYP_FIGSHARE
    assert (a.nbytes, medsets.POLYP_FIGSHARE_MD5) == (583_433_585, "0f544b107acb7c40af06a7961906f193")
    assert a.sha256 == "002f6dbe0116e8901ebeeb9e757b8b65f056a86f432393986861f048332357a8"
    assert medsets.POLYP_COUNTS["CVC-ClinicDB"] == 612 and medsets.POLYP_COUNTS["Kvasir"] == 1000


def test_polyp_counts_pair_images_with_masks(tmp_path):
    got = medsets.polyp_counts(toy_polyp_zip(tmp_path / "a.zip"))
    assert got["CVC-ClinicDB"] == {"images": 3, "masks": 3, "paired": True}
    assert got["Kvasir"] == {"images": 2, "masks": 2, "paired": True}
    got = medsets.polyp_counts(toy_polyp_zip(tmp_path / "b.zip", drop_mask=("Kvasir", 1)))
    assert got["Kvasir"] == {"images": 2, "masks": 1, "paired": False}


def test_zip_overlap_counts_same_names_and_same_bytes(tmp_path):
    big = toy_polyp_zip(tmp_path / "big.zip", clinic=5)
    small = tmp_path / "small.zip"
    with zipfile.ZipFile(small, "w") as z:
        z.writestr("TestDataset/CVC-ClinicDB/images/0.png", b"CVC-ClinicDB0")  # same bytes as in big
        z.writestr("TestDataset/CVC-ClinicDB/images/1.png", b"changed")  # same name, other bytes
        z.writestr("TestDataset/CVC-ClinicDB/images/9.png", b"x")  # not in big
    got = medsets.zip_overlap(small, "TestDataset/CVC-ClinicDB/images", big, "CVC-ClinicDB/images")
    assert got == {"files": 3, "same_name": 2, "same_size_crc32": 1}


def test_the_uploaded_raw_file_unpacks_as_the_zip_it_is(tmp_path):
    from anomalyvfm_repro import notebook

    raw = toy_polyp_zip(tmp_path / "DataSet.zip.raw")  # the name it has on Kaggle
    notebook.extract_archive(raw, tmp_path / "polyp")
    assert (tmp_path / "polyp" / "CVC-ClinicDB" / "masks" / "2.png").read_bytes() == b"mCVC-ClinicDB2"
    assert (tmp_path / "polyp" / "Kvasir" / "images" / "1.png").read_bytes() == b"Kvasir1"


def test_dagm_list_record_uses_adaptclip_repro_data3_lines(tmp_path):
    """Same lines as AdaptCLIP-Repro data.dagm_list_record (data3 v1): "<path>\\t<size>\\n", sorted, class folders only."""
    import hashlib

    from anomalyvfm_repro import medsets
    (tmp_path / "Class2" / "Test" / "Label").mkdir(parents=True)
    (tmp_path / "Class2" / "Test" / "0001.PNG").write_bytes(b"abc")
    (tmp_path / "Class2" / "Test" / "Label" / "Labels.txt").write_bytes(b"x")
    (tmp_path / "Class10").mkdir()
    (tmp_path / "Class10" / "a.PNG").write_bytes(b"12")
    (tmp_path / "README.txt").write_bytes(b"not counted")
    lines = "Class10/a.PNG\t2\nClass2/Test/0001.PNG\t3\nClass2/Test/Label/Labels.txt\t1\n"
    assert medsets.dagm_list_record(tmp_path) == {"files": 3, "bytes": 6,
                                                  "list_sha256": hashlib.sha256(lines.encode()).hexdigest()}
