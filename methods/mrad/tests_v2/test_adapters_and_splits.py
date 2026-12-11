"""All 18 dataset adapters, max_depth=8 discovery, non-failing paper count diffs, TEAM_SPLIT, and integrity tests."""

from __future__ import annotations

import csv
import json
import os

import numpy as np
from PIL import Image
import pytest

from src_v2.datasets.adapters import (
    ADAPTER_REGISTRY,
    BTAD_CLS,
    DAGM_CLS,
    DTD_CLS,
    MPDD_CLS,
    MVTEC_CLS,
    VISA_CLS,
    auto_discover_all_datasets,
    get_adapter,
    get_batch_datasets,
    list_adapters,
    write_skipped_datasets_csv,
)
from src_v2.datasets.base import NormalizedAnomalyDatasetV2


def _save_rgb(path: str, size=(24, 24), color=(100, 120, 140), mode="RGB"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    im = Image.new(mode, size, color if mode == "RGB" else 128)
    im.save(path)


def _save_mask(path: str, size=(24, 24), val=255):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr = np.zeros((size[1], size[0]), dtype=np.uint8)
    arr[4:12, 4:12] = val
    Image.fromarray(arr).save(path)


def test_all_18_adapters_registered_and_batch_ordered():
    all_ds = list_adapters()
    assert len(all_ds) == 18
    assert set(all_ds) == set(ADAPTER_REGISTRY.keys())
    s_m_l = get_batch_datasets("small") + get_batch_datasets("medium") + get_batch_datasets("large")
    assert s_m_l == get_batch_datasets("all_small_to_large")
    assert len(s_m_l) == 18
    # VisA uses MVTec aux; every other dataset uses VisA aux
    for d in all_ds:
        ad = get_adapter(d)
        if d == "visa":
            assert ad.descriptor.aux_dataset == "mvtec"
        else:
            assert ad.descriptor.aux_dataset == "visa"


def test_build_and_audit_all_18_synthetic_layouts_with_nested_discovery(tmp_path):
    # Create Kaggle-like nested root up to depth 5: /datasets/owner/slug/<inner>
    base = tmp_path / "kaggle" / "input" / "datasets" / "owner"

    # 1. mvtec
    mv = base / "mvtec-ad" / "mvtec_root"
    for c in MVTEC_CLS:
        _save_rgb(str(mv / c / "train" / "good" / "000.png"))
        _save_rgb(str(mv / c / "test" / "good" / "000.png"))
        _save_rgb(str(mv / c / "test" / "crack" / "000.png"))
        _save_mask(str(mv / c / "ground_truth" / "crack" / "000_mask.png"))

    # 2. visa
    vs = base / "visa-ds" / "VisA"
    rows = ["object,split,label,image,mask"]
    for c in VISA_CLS:
        _save_rgb(str(vs / c / "Data" / "Images" / "Normal" / "000.JPG"))
        _save_rgb(str(vs / c / "Data" / "Images" / "Anomaly" / "001.JPG"))
        _save_mask(str(vs / c / "Data" / "Masks" / "Anomaly" / "001.png"))
        rows.append(f"{c},train,normal,{c}/Data/Images/Normal/000.JPG,")
        rows.append(f"{c},test,normal,{c}/Data/Images/Normal/000.JPG,")
        rows.append(f"{c},test,anomaly,{c}/Data/Images/Anomaly/001.JPG,{c}/Data/Masks/Anomaly/001.png")
    (vs / "split_csv").mkdir(parents=True, exist_ok=True)
    (vs / "split_csv" / "1cls.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # 3. mpdd
    mp = base / "mpdd-dataset" / "MPDD"
    for c in MPDD_CLS:
        _save_rgb(str(mp / c / "test" / "good" / "00.png"))
        _save_rgb(str(mp / c / "test" / "scratch" / "00.png"))
        _save_mask(str(mp / c / "ground_truth" / "scratch" / "00_mask.png"))

    # 4. btad (note 'ok' and 'ko' and mixed extensions)
    bt = base / "btad-ds" / "BTech_Dataset_transformed"
    for c in BTAD_CLS:
        _save_rgb(str(bt / c / "test" / "ok" / "00.bmp"))
        _save_rgb(str(bt / c / "test" / "ko" / "00.bmp"))
        _save_mask(str(bt / c / "ground_truth" / "ko" / "00.png"))

    # 5. dtd_synthetic
    dt = base / "dtd-synthetic" / "DTD-Synthetic"
    for c in DTD_CLS:
        _save_rgb(str(dt / c / "test" / "good" / "00.png"))
        _save_rgb(str(dt / c / "test" / "blotch" / "00.png"))
        _save_mask(str(dt / c / "ground_truth" / "blotch" / "00_mask.png"))

    # 6. ksdd2 native flat (with unpaired train image!)
    ks = base / "kolektorsdd2-ksdd2"
    _save_rgb(str(ks / "train" / "10000.png"))
    _save_mask(str(ks / "train" / "10000_GT.png"), val=255)
    _save_rgb(str(ks / "train" / "10301 (copy).png"))  # unpaired stray train file
    for i in range(105):
        _save_rgb(str(ks / "test" / f"20{i:03d}.png"))
        _save_mask(str(ks / "test" / f"20{i:03d}_GT.png"), val=(255 if i % 2 == 0 else 0))

    # 7. sdd
    sd = base / "kolektorsdd" / "SDD"
    _save_rgb(str(sd / "electrical commutators" / "test" / "good" / "01.png"))
    _save_rgb(str(sd / "electrical commutators" / "test" / "defect" / "02.png"))
    _save_mask(str(sd / "electrical commutators" / "ground_truth" / "defect" / "02.png"))

    # 8. dagm (Train/Test + Label/*_label.PNG)
    dg = base / "dagm-upload"
    for c in DAGM_CLS:
        _save_rgb(str(dg / c / "Test" / "0001.PNG"))
        _save_rgb(str(dg / c / "Test" / "0002.PNG"))
        _save_mask(str(dg / c / "Test" / "Label" / "0002_label.PNG"))

    # 9-12. image-only medical (headct, brainmri, br35h [ignoring pred/], liver_ct)
    hc = base / "headct_ds"
    _save_rgb(str(hc / "brain" / "test" / "good" / "n0.png"), mode="L")
    _save_rgb(str(hc / "brain" / "test" / "hemorrhage" / "a0.png"), mode="RGBA")

    bm = base / "brainmri_ds" / "brain_tumor_dataset"
    _save_rgb(str(bm / "no" / "n0.jpg"))
    _save_rgb(str(bm / "yes" / "y0.jpg"))

    b35 = base / "br35h_ds"
    _save_rgb(str(b35 / "no" / "no0.jpg"))
    _save_rgb(str(b35 / "yes" / "y0.jpg"))
    _save_rgb(str(b35 / "pred" / "pred0.jpg"))  # must be excluded!

    lct = base / "liver_ct_ds"
    _save_rgb(str(lct / "liver_ct" / "test" / "good" / "l0.png"))
    _save_rgb(str(lct / "liver_ct" / "test" / "ungood" / "l1.png"))

    # 13-18. pixel-only medical (isic, colondb, clinicdb, kvasir, endo, tn3k)
    isc = base / "isbi-isic"
    _save_rgb(str(isc / "ISBI2016_ISIC_Part1_Test_Data" / "ISIC_0001.jpg"))
    _save_mask(str(isc / "ISBI2016_ISIC_Part1_Test_GroundTruth" / "ISIC_0001_Segmentation.png"))

    col = base / "CVC-ColonDB-mirror"
    _save_rgb(str(col / "images" / "c1.png"))
    _save_mask(str(col / "masks" / "c1.png"))

    cli = base / "CVC-ClinicDB-mirror"
    _save_rgb(str(cli / "PNG" / "Original" / "1.png"))
    _save_mask(str(cli / "PNG" / "Ground Truth" / "1.png"))

    kva = base / "kvasir-seg-mirror"
    _save_rgb(str(kva / "images" / "k1.jpg"))
    _save_mask(str(kva / "masks" / "k1.jpg"))

    end = base / "endotect-mirror"
    _save_rgb(str(end / "images" / "e1.png"))
    _save_mask(str(end / "masks" / "e1.png"))

    tnk = base / "tn3k-thyroid"
    _save_rgb(str(tnk / "test-image" / "0001.jpg"))
    _save_mask(str(tnk / "test-mask" / "0001.jpg"))

    found = auto_discover_all_datasets([str(tmp_path / "kaggle" / "input")], max_depth=8)
    assert set(found.keys()) == set(list_adapters()), f"Missing discovered: {set(list_adapters()) - set(found.keys())}"

    work_root = tmp_path / "work"
    for ds_name in list_adapters():
        ad = get_adapter(ds_name)
        aud = ad.prepare_and_audit(found[ds_name], str(work_root / ds_name), strict=True)
        assert aud["status"] == "PASS"
        # Tiny synthetic test counts differ from full Paper Table 3 -> MUST NOT hard-fail!
        assert aud["split_comparison_status"].startswith("DIFFERS_FROM_PAPER")
        assert aud["paper_comparable"] is False
        assert aud["comparability_note"] == "team split, not paper-comparable"

        if ds_name == "br35h":
            assert aud["splits"]["test"]["total"] == 2
            assert any("pred" in ex["file"] for ex in aud["exclusions"])
        if ds_name == "dagm":
            assert aud["splits"]["test"]["normal"] == 10 and aud["splits"]["test"]["anomaly"] == 10
        if ds_name == "ksdd2":
            assert any("10301" in ex["file"] for ex in aud["exclusions"])

        ds_torch = NormalizedAnomalyDatasetV2(str(work_root / ds_name), ds_name)
        assert len(ds_torch) == aud["splits"]["test"]["total"]
        sample0 = ds_torch[0]
        assert sample0["img"].mode == "RGB"


def test_match_paper_vs_team_split_sha256_and_genuine_integrity_failures(tmp_path):
    # MATCH_PAPER count check (e.g. headct exact 100 normal + 100 anomaly = 200)
    hc_root = tmp_path / "HeadCT"
    for i in range(100):
        _save_rgb(str(hc_root / "brain" / "test" / "good" / f"n_{i:03d}.png"), size=(16, 16))
        _save_rgb(str(hc_root / "brain" / "test" / "hemorrhage" / f"a_{i:03d}.png"), size=(16, 16))

    ad_hc = get_adapter("headct")
    aud_exact = ad_hc.prepare_and_audit(str(hc_root), str(tmp_path / "w_exact"), strict=True)
    assert aud_exact["split_comparison_status"] == "MATCH_PAPER"
    assert aud_exact["paper_comparable"] is True

    # TEAM_SPLIT filtering (CSV manifest) + SHA-256 recording
    ts_csv = tmp_path / "team_split_hc.csv"
    ts_lines = ["img_path,cls_name,anomaly"]
    for i in range(20):
        ts_lines.append(f"brain/test/good/n_{i:03d}.png,brain,0")
        ts_lines.append(f"brain/test/hemorrhage/a_{i:03d}.png,brain,1")
    ts_csv.write_text("\n".join(ts_lines) + "\n", encoding="utf-8")

    aud_ts = ad_hc.prepare_and_audit(
        str(hc_root), str(tmp_path / "w_team"), strict=True, team_split_path=str(ts_csv)
    )
    assert aud_ts["team_split_used"] is True
    assert len(aud_ts["team_split_sha256"]) == 64
    assert aud_ts["splits"]["test"]["total"] == 40
    assert aud_ts["paper_comparable"] is False
    assert aud_ts["comparability_note"] == "team split, not paper-comparable"

    # Genuine integrity error: unpaired anomalous mask MUST hard-fail!
    sdd_bad = tmp_path / "SDD_bad"
    _save_rgb(str(sdd_bad / "electrical commutators" / "test" / "good" / "01.png"))
    _save_rgb(str(sdd_bad / "electrical commutators" / "test" / "defect" / "02.png"))
    _save_mask(str(sdd_bad / "electrical commutators" / "ground_truth" / "defect" / "wrong_name.png"))
    with pytest.raises(ValueError, match="pairing failed"):
        get_adapter("sdd").prepare_and_audit(str(sdd_bad), str(tmp_path / "w_bad_sdd"), strict=True)

    # Genuine integrity error: unreadable/corrupt image file MUST hard-fail!
    hc_corrupt = tmp_path / "HeadCT_corrupt"
    _save_rgb(str(hc_corrupt / "brain" / "test" / "good" / "ok.png"))
    bad_p = hc_corrupt / "brain" / "test" / "hemorrhage" / "broken.png"
    bad_p.parent.mkdir(parents=True, exist_ok=True)
    bad_p.write_bytes(b"NOT_A_PNG_IMAGE")
    with pytest.raises(ValueError, match="unreadable file"):
        ad_hc.prepare_and_audit(str(hc_corrupt), str(tmp_path / "w_corrupt"), strict=True)

    # SKIPPED_DATASETS.csv emission check
    skip_csv = tmp_path / "SKIPPED_DATASETS.csv"
    write_skipped_datasets_csv(str(skip_csv), ["sdd", "dagm"], {"sdd": str(sdd_bad)})
    rows = list(csv.DictReader(open(skip_csv, "r", encoding="utf-8")))
    assert any(r["dataset"] == "dagm" and r["status"] == "SKIPPED_NOT_ATTACHED" for r in rows)
    assert any(r["dataset"] == "WFDD" and r["status"] == "SKIPPED" for r in rows)
