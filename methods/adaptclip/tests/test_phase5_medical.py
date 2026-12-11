"""Phase 5 medical sets (Br35H, Kvasir, Endo): meta.json from AnomalyVFM-Repro's copies, empty train split,
metric choice, and the comparison with the paper's Tables 1, 2 and 22."""

import json
from pathlib import Path

import pandas as pd
import pytest

from adaptclip_repro import compare, meta, protocol, subset

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "reference" / "paper_numbers.csv"


def touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def fake_medical(root: Path, dataset: str, n: int = 3) -> None:
    if dataset == "br35h":
        for species in ("yes", "no"):
            for i in range(n):
                touch(root / species / f"{species[0]}{i}.jpg")
    else:
        ext = ".jpg" if dataset == "endo" else ".png"
        for i in range(n):
            touch(root / "images" / f"img{i}{ext}")
            touch(root / "masks" / f"img{i}.png")


@pytest.mark.parametrize("dataset", ["br35h", "kvasir", "endo"])
def test_medical_meta_layout_and_check(tmp_path, monkeypatch, dataset):
    fake_medical(tmp_path, dataset)
    info = meta.write_meta(dataset, tmp_path, upstream=tmp_path)  # no upstream writer is used for these
    assert info["train"] == {} and list(info["test"]) == [dataset]
    assert json.loads((tmp_path / "meta.json").read_text()) == info
    items = info["test"][dataset]
    if dataset == "br35h":
        assert [i["specie_name"] for i in items] == ["no"] * 3 + ["yes"] * 3
        assert [i["anomaly"] for i in items] == [0] * 3 + [1] * 3 and {i["mask_path"] for i in items} == {""}
        expected = {"classes": 1, "train_normal": 0, "test_normal": 3, "test_anomaly": 3}
    else:
        assert all(i["anomaly"] == 1 and i["mask_path"] == f"masks/{Path(i['img_path']).stem}.png" for i in items)
        expected = {"classes": 1, "train_normal": 0, "test_normal": 0, "test_anomaly": 3}
    monkeypatch.setitem(meta.EXPECTED_COUNTS, dataset, expected)
    assert meta.check_meta(dataset, info, tmp_path) == dict(expected, train_anomaly=0)


def test_medical_counts_are_table_7():
    # Table 7: Br35H 1,500 normal + 1,500 anomalous; Kvasir 1,000 and Endo 200 anomalous only; no train split
    assert meta.EXPECTED_COUNTS["br35h"] == {"classes": 1, "train_normal": 0, "test_normal": 1500, "test_anomaly": 1500}
    assert meta.EXPECTED_COUNTS["kvasir"]["test_anomaly"] == 1000 and meta.EXPECTED_COUNTS["endo"]["test_anomaly"] == 200


def test_missing_mask_stops(tmp_path):
    fake_medical(tmp_path, "kvasir")
    (tmp_path / "masks" / "img1.png").unlink()
    with pytest.raises(ValueError, match="no mask masks/img1.png"):
        meta.write_medical_meta("kvasir", tmp_path)


def test_image_label_set_rejects_a_mask_path(tmp_path, monkeypatch):
    fake_medical(tmp_path, "br35h", n=1)
    info = meta.write_medical_meta("br35h", tmp_path)
    info["test"]["br35h"][1]["mask_path"] = "yes/y0.jpg"
    monkeypatch.setitem(meta.EXPECTED_COUNTS, "br35h", {"classes": 1, "train_normal": 0, "test_normal": 1,
                                                        "test_anomaly": 1})
    with pytest.raises(ValueError, match="image-label set with a mask path"):
        meta.check_meta("br35h", info, tmp_path)


def test_official_loader_draws_references_from_test_when_train_is_empty():
    # the reason an empty "train" is written: dataset.py PromptDataset (upstream 354d9e3)
    source = (ROOT / "third_party" / "AdaptCLIP" / "dataset" / "dataset.py").read_text()
    assert "if meta_info_json['train']:\n            meta_train_info = meta_info_json['train']\n        else:\n" \
           "            meta_train_info = meta_info_json['test']" in source


def test_gate_subset_keeps_the_train_split_empty(tmp_path):
    src = tmp_path / "src"
    fake_medical(src, "kvasir", n=6)
    meta.write_medical_meta("kvasir", src)
    assert subset.make_subset_root(src, tmp_path / "gate", ["kvasir"], 0, 4) == {"kvasir": 4}
    sub = json.loads((tmp_path / "gate" / "meta.json").read_text())
    assert sub["train"] == {} and (tmp_path / "gate" / "images").is_symlink()


def test_metrics_per_dataset():
    assert protocol.metrics_for("br35h") == ["I-AUROC", "I-AP", "I-F1max"]
    assert protocol.metrics_for("kvasir") == protocol.metrics_for("endo") == ["P-AUROC", "P-AP", "P-F1max"]
    assert protocol.metrics_for("btad") == ["I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "P-F1max"]
    assert {f"mvtec2{d}" for d in protocol.MEDICAL_TEST_DATASETS} <= set(protocol.DIRECTIONS)


def write_fake_medical_run(root: Path, direction: str, value: dict[int, float]):
    """One-class tables as test.py writes them: no 'Avg' row in the full file."""
    dataset = protocol.DIRECTIONS[direction].test
    metrics = protocol.metrics_for(dataset)
    for k, seeds in protocol.SHOT_SEEDS.items():
        for s in seeds:
            folder = root / direction / f"{k}shot_seed{s}"
            folder.mkdir(parents=True)
            full = pd.DataFrame([[dataset] + [value[k]] + [50.0] * (len(metrics) - 1)], columns=["Name"] + metrics)
            full.to_csv(folder / f"{protocol.log_stem(dataset, s, k)}_metrics_full.csv", index=False)
            pd.concat([full, full.assign(Name="Mean")]).round(1).to_csv(folder / f"{dataset}_{s}seed_{k}shot.csv",
                                                                         index=False)


def test_compare_medical_with_tables_1_2_and_22(tmp_path):
    # paper Br35H I-AUROC 94.8 / 93.7 / 94.0 / 93.7 (Table 1 = Table 22); Kvasir P-AUPR 45.3 / 49.2 / 49.0 / 47.5
    write_fake_medical_run(tmp_path, "mvtec2br35h", {0: 94.8, 1: 93.0, 2: 94.0, 4: 95.0})
    rows, verdict = compare.compare(tmp_path, "mvtec2br35h", PAPER, "r", "ckpt")
    assert verdict[0] == {"I-AUROC": {"ours": 94.8, "paper": 94.8, "delta": 0.0, "pass": True}}
    assert not verdict[4]["I-AUROC"]["pass"] and not verdict["pass"]
    assert {r["category"] for r in rows} == {"mean"} and {r["paper_table"] for r in rows} == {"22"}
    assert {r["metric"] for r in rows} == {"I-AUROC", "I-AUPR", "I-F1max"}
    write_fake_medical_run(tmp_path, "mvtec2kvasir", {0: 82.1, 1: 83.3, 2: 83.5, 4: 83.0})  # first metric: P-AUROC
    rows, verdict = compare.compare(tmp_path, "mvtec2kvasir", PAPER, "r", "ckpt")
    assert set(verdict[0]) == {"P-AUPR"} and verdict[0]["P-AUPR"]["paper"] == 45.3
    auroc = [r for r in rows if r["metric"] == "P-AUROC"]
    assert [r["delta"] for r in auroc] == [pytest.approx(0.0)] * 4


# ---- Kaggle inputs (AnomalyVFM-Repro's copies) ----------------------------------------------------------------
from adaptclip_repro import data  # noqa: E402
import hashlib  # noqa: E402
import zipfile  # noqa: E402


def test_folder_list_record_is_anomalyvfms_algorithm(tmp_path):
    (tmp_path / "b.jpg").write_bytes(b"b")
    (tmp_path / "a.jpg").write_bytes(b"a")
    h = {n: hashlib.sha256(n.encode()).hexdigest() for n in "ab"}
    text = f"a.jpg\t{h['a']}\nb.jpg\t{h['b']}\n"  # medsets.list_sha256: sorted "path<TAB>sha256" lines
    assert data.folder_list_record(tmp_path) == {"files": 2, "list_sha256": hashlib.sha256(text.encode()).hexdigest()}


def fake_inputs(root: Path, monkeypatch) -> Path:
    M = root / "out" / "medical"
    for part in ("yes", "no"):
        (M / "br35h" / part).mkdir(parents=True)
        (M / "br35h" / part / f"{part}1.jpg").write_bytes(part.encode())
    endo = M / "endo" / "EndoTect.zip"
    endo.parent.mkdir()
    with zipfile.ZipFile(endo, "w") as z:
        z.writestr("EndoTect_2020_Segmentation_Test_Dataset/images/a.jpg", b"x")
    manifest = {"kind": data.MEDICAL_MANIFEST_KIND,
                "copies": {"br35h": {"parts": {p: data.folder_list_record(M / "br35h" / p) for p in ("yes", "no")}}},
                "archives": {"endotect_test": {"file": "endo/EndoTect.zip", "sha256": data.sha256_of(endo)}}}
    (M / "MEDICAL_MANIFEST.json").write_text(json.dumps(manifest))
    raw = root / "polyp" / "DataSet.zip.raw"
    raw.parent.mkdir()
    with zipfile.ZipFile(raw, "w") as z:
        z.writestr("Kvasir/images/k.png", b"k")
        z.writestr("Kvasir/masks/k.png", b"m")
        z.writestr("CVC-300/images/c.png", b"c")
    monkeypatch.setattr(data, "POLYP_FILE", {"name": "DataSet.zip.raw", "bytes": raw.stat().st_size,
                                             "sha256": data.sha256_of(raw)})
    return M


def test_find_medical_inputs_verifies_everything(tmp_path, monkeypatch):
    M = fake_inputs(tmp_path, monkeypatch)
    found, manifest, raw = data.find_medical_inputs(tmp_path)
    assert found == M and raw.name == "DataSet.zip.raw"
    root = data.extract(raw, tmp_path / "x", data.MARKERS["polyp"])  # a zip despite its .raw name
    assert (root / "Kvasir" / "masks" / "k.png").read_bytes() == b"m"
    (M / "br35h" / "yes" / "yes1.jpg").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="br35h/yes"):
        data.find_medical_inputs(tmp_path)


def test_find_medical_inputs_needs_both_inputs(tmp_path, monkeypatch):
    fake_inputs(tmp_path, monkeypatch)
    (tmp_path / "polyp" / "DataSet.zip.raw").unlink()
    with pytest.raises(FileNotFoundError, match="anomalyvfm-repro-polyp"):
        data.find_medical_inputs(tmp_path)


# --- Br35H with normal-only references (owner 2026-12-01 after gpu7-v2; registry P5-medical-br35h-normal-refs) ---

def test_br35h_normal_references_are_the_normal_test_images_in_order(tmp_path):
    fake_medical(tmp_path, "br35h", n=3)
    plain = meta.write_medical_meta("br35h", tmp_path)
    info = meta.write_medical_meta("br35h", tmp_path, normal_references=True)
    assert info["test"] == plain["test"]  # the queries do not change
    # the list issue #14's filter (anomaly == 0) gives from the test fallback, in the same order: the official
    # sampler's indices then pick exactly the images that filter would pick
    assert info["train"] == {"br35h": [i for i in plain["test"]["br35h"] if i["anomaly"] == 0]}
    assert json.loads((tmp_path / "meta.json").read_text()) == info


def test_br35h_normal_references_check(tmp_path, monkeypatch):
    fake_medical(tmp_path, "br35h", n=2)
    info = meta.write_medical_meta("br35h", tmp_path, normal_references=True)
    monkeypatch.setitem(meta.EXPECTED_COUNTS, "br35h", {"classes": 1, "train_normal": 0, "test_normal": 2,
                                                        "test_anomaly": 2})
    expected = {"classes": 1, "train_normal": 2, "test_normal": 2, "test_anomaly": 2, "train_anomaly": 0}
    assert meta.check_meta("br35h", info, tmp_path, normal_references=True) == expected
    with pytest.raises(ValueError, match="counts"):
        meta.check_meta("br35h", info, tmp_path)  # without the flag the Table 7 count (no train split) applies
    info["train"]["br35h"][0] = info["test"]["br35h"][2]  # a tumour image slipped into the reference pool
    with pytest.raises(ValueError):
        meta.check_meta("br35h", info, tmp_path, normal_references=True)


@pytest.mark.parametrize("dataset", ["kvasir", "endo"])
def test_normal_references_need_normal_images(tmp_path, dataset):
    fake_medical(tmp_path, dataset)
    with pytest.raises(ValueError, match="no normal images"):
        meta.write_medical_meta(dataset, tmp_path, normal_references=True)


def test_gate_subset_keeps_the_normal_reference_pool_whole(tmp_path):
    src = tmp_path / "src"
    fake_medical(src, "br35h", n=4)
    info = meta.write_medical_meta("br35h", src, normal_references=True)
    subset.make_subset_root(src, tmp_path / "gate", ["br35h"], 1, 1)
    assert json.loads((tmp_path / "gate" / "meta.json").read_text())["train"] == info["train"]
