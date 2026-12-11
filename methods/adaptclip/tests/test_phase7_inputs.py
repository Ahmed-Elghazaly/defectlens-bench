"""Phase 7 GPU-notebook inputs on fake copies (registry P7-adaptclip): the nine medical sets from AnomalyVFM-Repro's
medical output + polyp file, KSDD2 and DAGM from the data3 output, and the merged data root.

The fakes copy the real layouts (AnomalyVFM-Repro MEDICAL_MANIFEST.json and KNOWLEDGE §3.4, data3 main.py) with a
few tiny images, so the counts are patched; everything else (hash checks, links, meta writers, check_meta, gate
subsets) runs unchanged.
"""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from adaptclip_repro import bundle, data, meta
from adaptclip_repro import notebook as nb

N = 8  # images per kind in every fake set (gate subsets take 4 + 4, or 8 anomalous)


def png(path: Path, value: int = 0, mode: str = "L") -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((8, 8), value, np.uint8)).convert(mode).save(path)
    return path.read_bytes()


def zip_of(path: Path, files: dict[str, bytes]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        for name, content in files.items():
            z.writestr(name, content)
    return path


def fake_medical(root: Path, monkeypatch) -> Path:
    """AnomalyVFM-Repro's medical notebook output and polyp dataset, nine sets, N images per kind."""
    M, scratch = root / "anomalyvfm-repro-medical" / "medical", root.parent / "scratch"
    for ds in ("br35h", "brainmri"):
        for part in ("no", "yes"):
            for i in range(N):
                png(M / ds / part / f"{part}{i}.jpg", 255 * (part == "yes"))
    labels = ["id, hemorrhage"]
    for i in range(2 * N):
        png(M / "headct" / "head_ct" / "head_ct" / f"{i:03d}.png", i)
        labels.append(f"{i}, {int(i >= N)}")
    (M / "headct" / "labels.csv").write_text("\n".join(labels) + "\n")
    parts = {"br35h": ("yes", "no"), "brainmri": ("yes", "no"), "headct": ("head_ct/head_ct", "labels.csv")}
    copies = {ds: {"parts": {p: data.part_record(M / ds, p) for p in ps}} for ds, ps in parts.items()}

    def pixel_files(top_img: str, top_mask: str, mask_name) -> tuple[dict, dict]:
        imgs = {f"{top_img}/{i:04d}.jpg": png(scratch / top_img / f"{i}.jpg", 9, "RGB") for i in range(N)}
        masks = {f"{top_mask}/{mask_name(i)}": png(scratch / top_mask / f"{i}.png", 255) for i in range(N)}
        return imgs, masks

    archives = {}
    files = {}
    e_img, e_mask = pixel_files("EndoTect_2020_Segmentation_Test_Dataset/images",
                                "EndoTect_2020_Segmentation_Test_Dataset/masks", lambda i: f"{i:04d}.png")
    files["endotect_test"] = ("endo/EndoTect.zip", {**e_img, **e_mask})
    i_img, i_mask = pixel_files("ISBI2016_ISIC_Part1_Test_Data", "ISBI2016_ISIC_Part1_Test_GroundTruth",
                                lambda i: f"{i:04d}_Segmentation.png")
    files["isic_test_data"] = ("isic/ISBI2016_ISIC_Part1_Test_Data.zip", i_img)
    files["isic_test_gt"] = ("isic/ISBI2016_ISIC_Part1_Test_GroundTruth.zip", i_mask)
    t_img, t_mask = pixel_files("Thyroid Dataset/tn3k/test-image", "Thyroid Dataset/tn3k/test-mask",
                                lambda i: f"{i:04d}.jpg")
    files["tn3k"] = ("tn3k/Thyroid Dataset.zip", {**t_img, **t_mask, "Thyroid Dataset/tg3k/x.json": b"{}"})
    for key, (name, content) in files.items():
        archives[key] = {"file": name, "sha256": data.sha256_of(zip_of(M / name, content))}
    manifest = {"kind": data.MEDICAL_MANIFEST_KIND, "copies": copies, "archives": archives}
    (M / "MEDICAL_MANIFEST.json").write_text(json.dumps(manifest))
    polyp = {}
    for folder in ("Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "CVC-300"):
        for i in range(N):
            polyp[f"{folder}/images/{i}.png"] = png(scratch / folder / "i.png", 9, "RGB")
            polyp[f"{folder}/masks/{i}.png"] = png(scratch / folder / "m.png", 255)
    raw = zip_of(root / "anomalyvfm-repro-polyp" / "DataSet.zip.raw", polyp)
    monkeypatch.setattr(data, "POLYP_FILE", {"name": "DataSet.zip.raw", "bytes": raw.stat().st_size,
                                             "sha256": data.sha256_of(raw)})
    counts = {ds: {"classes": 1, "train_normal": 0, "test_normal": 0, "test_anomaly": N}
              for ds in ("kvasir", "endo", "isic", "clinicdb", "colondb", "tn3k")}
    counts.update({ds: {"classes": 1, "train_normal": 0, "test_normal": N, "test_anomaly": N}
                   for ds in ("br35h", "brainmri", "headct")})
    monkeypatch.setattr(meta, "EXPECTED_COUNTS", {**meta.EXPECTED_COUNTS, **counts})
    return M


MEDICAL = ("br35h", "headct", "brainmri", "kvasir", "endo", "isic", "clinicdb", "colondb", "tn3k")
IMAGE_ONLY = ("br35h", "headct", "brainmri")


def test_part_record_of_a_file_matches_anomalyvfm_medsets(tmp_path):
    (tmp_path / "labels.csv").write_text("id, hemorrhage\n0, 1\n")
    sha = hashlib.sha256((tmp_path / "labels.csv").read_bytes()).hexdigest()
    # AnomalyVFM-Repro medsets.part_record: {part: sha} -> list_sha256 of the sorted "k\tv\n" lines
    assert data.part_record(tmp_path, "labels.csv") == {
        "files": 1, "list_sha256": hashlib.sha256(f"labels.csv\t{sha}\n".encode()).hexdigest()}
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "a").write_bytes(b"a")
    assert data.part_record(tmp_path, "d") == data.folder_list_record(tmp_path / "d")


def test_all_nine_medical_sets_are_built_checked_and_gated(tmp_path, monkeypatch):
    inputs = tmp_path / "input"
    fake_medical(inputs, monkeypatch)
    (tmp_path / "out").mkdir()
    (tmp_path / "tmp").mkdir()  # the notebook creates its tmp folder first
    data_root, gate_root, counts = nb.medical_datasets(Path("unused"), tmp_path / "tmp", tmp_path / "out", MEDICAL,
                                                       normal_references=IMAGE_ONLY, search_root=inputs)
    assert sorted(counts) == sorted(MEDICAL)
    for ds in MEDICAL:
        info = json.loads((data_root / ds / "meta.json").read_text())
        items = info["test"][ds]
        assert len(items) == (2 * N if ds in IMAGE_ONLY else N)
        assert all((data_root / ds / it["img_path"]).is_file() for it in items)
        if ds in IMAGE_ONLY:  # references = the normal test images (owner 2026-12-07 item 4)
            assert info["train"][ds] == [it for it in items if it["anomaly"] == 0]
        else:
            assert info["train"] == {} and all((data_root / ds / it["mask_path"]).is_file() for it in items)
        gated = json.loads((gate_root / ds / "meta.json").read_text())["test"][ds]
        assert len(gated) == 8
    assert (tmp_path / "out" / "medical_meta" / "tn3k_meta.json").is_file()
    # HeadCT labels come from labels.csv: ids >= N are haemorrhage
    head = json.loads((data_root / "headct" / "meta.json").read_text())["test"]["headct"]
    assert [it["anomaly"] for it in head] == [0] * N + [1] * N


def test_a_changed_headct_label_file_stops(tmp_path, monkeypatch):
    M = fake_medical(tmp_path / "input", monkeypatch)
    (M / "headct" / "labels.csv").write_text("id, hemorrhage\n0, 1\n")
    with pytest.raises(RuntimeError, match="headct/labels.csv"):
        data.find_medical_inputs(tmp_path / "input", ("headct",))


def test_a_changed_isic_zip_stops_and_polyp_is_needed_only_for_polyp_sets(tmp_path, monkeypatch):
    M = fake_medical(tmp_path / "input", monkeypatch)
    (tmp_path / "input" / "anomalyvfm-repro-polyp" / "DataSet.zip.raw").unlink()
    assert data.find_medical_inputs(tmp_path / "input", ("isic", "tn3k"))[2] is None
    with pytest.raises(FileNotFoundError, match="anomalyvfm-repro-polyp"):
        data.find_medical_inputs(tmp_path / "input", ("clinicdb",))
    zip_of(M / "isic" / "ISBI2016_ISIC_Part1_Test_GroundTruth.zip", {"x": b"y"})
    with pytest.raises(RuntimeError, match="GroundTruth"):
        data.find_medical_inputs(tmp_path / "input", ("isic",))


# ---- KSDD2 and DAGM from the data3 output ------------------------------------------------------------------

def fake_data3(root: Path, monkeypatch) -> tuple[Path, Path]:
    """Code bundle manifest, the attached DAGM copy and a data3 output written the way data3 main.py writes it."""
    (root / "code").mkdir(parents=True)
    (root / "code" / "MANIFEST.json").write_text(json.dumps({"kind": bundle.MANIFEST_KIND}))
    dagm = root / "dagm-2007" / "DAGM_KaggleUpload"
    for c in range(1, 11):
        for split in ("Train", "Test"):
            d = dagm / f"Class{c}" / split
            rows = ["No.\tLabel\tFile\t0\tLabelfile"]
            for i in range(1, 9):
                name = f"{i:04d}.PNG"
                png(d / name, i)
                bad = i > 4
                if bad:
                    png(d / "Label" / f"{i:04d}_label.PNG", 255)
                rows.append(f"{i}\t{int(bad)}\t{name}\t0\t{f'{i:04d}_label.PNG' if bad else '0'}")
            (d / "Label").mkdir(exist_ok=True)
            (d / "Label" / "Labels.txt").write_text("\n".join(rows) + "\n")
    scratch = root.parent / "k2"
    files = {}
    for split, n in (("train", 6), ("test", 8)):
        for i in range(n):
            files[f"{split}/{i}.png"] = png(scratch / "i.png", 3)
            files[f"{split}/{i}_GT.png"] = png(scratch / "g.png", 255 if i >= 4 else 0)
    D3 = root / "adaptclip-repro-data3"
    zip_path = zip_of(D3 / "ksdd2" / data.KSDD2_SOURCE["file"], files)
    work = root.parent / "data3_work"
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(work / "ksdd2")
    counts = {"ksdd2": {"classes": 1, "train_normal": 4, "test_normal": 4, "test_anomaly": 4},
              "dagm": {"classes": 10, "train_normal": 40, "test_normal": 40, "test_anomaly": 40}}
    monkeypatch.setattr(meta, "EXPECTED_COUNTS", {**meta.EXPECTED_COUNTS, **counts})
    meta.write_ksdd2_meta(work / "ksdd2")
    linked = data.link_dagm(dagm, work / "dagm")
    meta.write_dagm_meta(linked)
    for ds, src in (("ksdd2", work / "ksdd2"), ("dagm", linked)):
        (D3 / ds).mkdir(exist_ok=True)
        (D3 / ds / "meta.json").write_bytes((src / "meta.json").read_bytes())
    records = {"ksdd2": {"sha256": data.sha256_of(zip_path)},
               "ksdd2_meta": {"sha256": data.sha256_of(D3 / "ksdd2" / "meta.json"), "root_inside_archive": "."},
               "dagm_meta": {"sha256": data.sha256_of(D3 / "dagm" / "meta.json")},
               "dagm": data.dagm_list_record(dagm)}
    (D3 / "DATA3_MANIFEST.json").write_text(json.dumps({"kind": "adaptclip-repro-data3", "files": records}))
    return D3, dagm


def test_ksdd2_and_dagm_from_data3_output(tmp_path, monkeypatch):
    inputs = tmp_path / "input"
    fake_data3(inputs, monkeypatch)
    data_root, gate_root, counts = nb.data3_datasets(tmp_path / "tmp", inputs)
    assert counts["ksdd2"]["test_anomaly"] == 4 and counts["dagm"]["classes"] == 10
    k = json.loads((data_root / "ksdd2" / "meta.json").read_text())
    assert all((data_root / "ksdd2" / it["img_path"]).is_file() for it in k["test"]["ksdd2"])
    assert json.loads((gate_root / "dagm" / "meta.json").read_text())["test"].keys() == {"Class1"}


def test_a_changed_dagm_file_stops(tmp_path, monkeypatch):
    inputs = tmp_path / "input"
    _, dagm = fake_data3(inputs, monkeypatch)
    (dagm / "Class3" / "Test" / "0001.PNG").write_bytes(b"different size")
    with pytest.raises(RuntimeError, match="DAGM files differ"):
        nb.data3_datasets(tmp_path / "tmp", inputs)


def test_dagm_list_record_equals_data3_v1_listing(tmp_path, monkeypatch):
    """data3 v1 (already pushed) computed the list inline; the shared function must give the same hash."""
    _, dagm = fake_data3(tmp_path / "input", monkeypatch)
    (dagm / "README.txt").write_text("not a class file")
    used = sorted(str(p.relative_to(dagm)) for p in dagm.rglob("*")
                  if p.is_file() and "Class" in p.parts[len(dagm.parts)])
    listing = "".join(f"{u}\t{(dagm / u).stat().st_size}\n" for u in used)
    rec = data.dagm_list_record(dagm)
    assert rec["list_sha256"] == hashlib.sha256(listing.encode()).hexdigest() and rec["files"] == len(used)


def test_merge_roots_links_every_dataset_once(tmp_path):
    for part, names in (("a", ("visa", "mvtec")), ("b", ("btad",))):
        for n in names:
            (tmp_path / part / n).mkdir(parents=True)
    merged = nb.merge_roots([tmp_path / "a", tmp_path / "b"], tmp_path / "all")
    assert sorted(p.name for p in merged.iterdir()) == ["btad", "mvtec", "visa"]
    (tmp_path / "c" / "btad").mkdir(parents=True)
    with pytest.raises(ValueError, match="btad"):
        nb.merge_roots([tmp_path / "b", tmp_path / "c"], tmp_path / "all2")


def test_dagm_root_takes_the_top_copy_only_when_all_copies_are_identical(tmp_path):
    for top in (tmp_path / "DAGM_KaggleUpload", tmp_path / "dagm_kaggleupload" / "DAGM_KaggleUpload"):
        for c in (1, 10):
            (top / f"Class{c}" / "Test").mkdir(parents=True)
            (top / f"Class{c}" / "Test" / "0001.PNG").write_bytes(b"ab")
    root, copies = data.dagm_root(tmp_path)
    assert root == tmp_path / "DAGM_KaggleUpload" and len(copies) == 2
    (tmp_path / "dagm_kaggleupload" / "DAGM_KaggleUpload" / "Class1" / "Test" / "0001.PNG").write_bytes(b"abc")
    with pytest.raises(RuntimeError, match="DAGM copies differ"):
        data.dagm_root(tmp_path)
