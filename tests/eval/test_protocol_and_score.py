"""Tests of protocol.py (names, ids) and score.py (one file -> one row, test-set check, aggregation, CLI)."""

from __future__ import annotations

import csv
import math

import numpy as np
import pytest

from defectlens_bench.eval import compact, protocol, score
from defectlens_bench.eval import metrics as M
from defectlens_bench.eval.metrics import METRICS


@pytest.mark.parametrize("given, expected", [
    (("mvtec_ad", "metal nut"), ("mvtec", "metal_nut")), (("mvtec", "bottle"), ("mvtec", "bottle")),
    (("thyro", "tn3k"), ("tn3k", "tn3k")), (("br35h", "brain"), ("br35h", "br35h")),
    (("clinicdb", "polyp"), ("cvc_clinicdb", "cvc_clinicdb")), (("dtd", "Woven_001"), ("dtd_synthetic", "Woven_001")),
    (("ksdd", "electrical commutators"), ("ksdd", "ksdd")), (("sdd", "x"), ("ksdd", "ksdd")),
    (("DAGM", "class3"), ("dagm", "Class3")),
])
def test_canonical_names(given, expected):
    assert protocol.canonical(*given) == expected


def test_unknown_names_are_refused():
    with pytest.raises(KeyError):
        protocol.canonical("nope", "x")
    with pytest.raises(KeyError):
        protocol.canonical("mvtec", "spaceship")


def test_registry_matches_the_dataset_ledger():
    """18 datasets; the mask / normal-image flags agree with ledgers/DATASETS.csv."""
    from pathlib import Path

    with open(Path(__file__).resolve().parents[2] / "ledgers/DATASETS.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert {r["dataset"] for r in rows} == set(protocol.DATASETS)
    for r in rows:
        d = protocol.DATASETS[r["dataset"]]
        assert d.has_masks == r["pixel_masks"].startswith("True"), r["dataset"]
        if r["test_normal"].isdigit():
            assert d.has_normal_test == (int(r["test_normal"]) > 0), r["dataset"]
    assert set(protocol.FEW_SHOT_DATASETS) == {"mvtec", "visa", "mpdd", "btad", "dtd_synthetic", "ksdd2", "dagm",
                                               "liver_ct"}  # Liver CT: BMAD training pool (2026-12-14)


@pytest.mark.parametrize("raw, dataset, expected", [
    ("/tmp/r/all/btad/01/test/ko/0000.bmp", "btad", "test/ko/0000.bmp"),
    ("/01/test/ko/0000.bmp", "btad", "test/ko/0000.bmp"),
    ("images\\test\\20000.png", "ksdd2", "20000.png"), ("/w/work_data/ksdd2/test/21003.png", "ksdd2", "21003.png"),
    ("Kvasir-SEG/images/ck2da7.jpg", "kvasir", "ck2da7"), ("kvasir/Kvasir/images/ck2da7.png", "kvasir", "ck2da7"),
    ("work_data/br35h/yes/y999.jpg", "br35h", "yes/y999.jpg"),
    ("all/brainmri/yes/Y92.jpg", "brainmri", "yes/Y92.jpg"), ("all/brainmri/yes/Y92.png", "brainmri", "yes/Y92.png"),
    ("Data/Images/Anomaly/099.JPG", "visa", "bad/099.JPG"), ("/candle/test/bad/099.JPG", "visa", "bad/099.JPG"),
    ("x/capsules/Data/Images/Normal/011.JPG", "visa", "good/011.JPG"),
    ("a/b/c/d.png", None, "b/c/d.png"), ("dir.v2/file", "isic", "file"),
    ("ksdd/kos01/Part0.jpg", "ksdd", "kos01_Part0.jpg"), ("w/sdd/test/good/kos01_Part0.jpg", "ksdd", "kos01_Part0.jpg"),
    ("electrical commutators/test/good/kos50_Part5_2.png", "ksdd", "kos50_Part5_2.png"),
])
def test_norm_id(raw, dataset, expected):
    assert protocol.norm_id(raw, dataset) == expected


def test_every_dataset_has_a_matching_rule():
    assert set(protocol.ID_DEPTH) <= set(protocol.DATASETS)


def make_file(path, n=8, seed=0, with_maps=True, labels=None):
    rng = np.random.default_rng(seed)
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1][:n]) if labels is None else np.asarray(labels)
    masks = np.zeros((len(labels), 256, 256), bool)
    for k in np.nonzero(labels)[0]:
        masks[k, 40:60 + 5 * k, 30:50] = True
    maps = (rng.random(masks.shape) + masks).astype(np.float16)
    ids = [f"/root/x/test/{'bad' if lab else 'good'}/{k:03d}.png" for k, lab in enumerate(labels)]
    return compact.save(path, ids, maps.reshape(len(labels), -1).max(1) + rng.normal(0, .1, len(labels)), labels,
                        maps if with_maps else None, masks if with_maps else None)


def test_compact_round_trip(tmp_path):
    entry = make_file(tmp_path / "c.npz")
    d = compact.load(tmp_path / "c.npz")
    assert entry["n"] == 8 and d["maps"].dtype == np.float16 and d["masks"].shape == (8, 256, 256)
    assert d["labels"].sum() == 4


def test_compact_keeps_image_scores_at_full_precision(tmp_path):
    """Scores 1e-12 apart stay distinct (float32 would make them a tie) and round-trip bit-exactly."""
    scores = np.array([0.5, 0.5 + 1e-12, 0.25, 0.75], np.float64)
    compact.save(tmp_path / "s.npz", ["a", "b", "c", "d"], scores, [1, 0, 0, 1])
    d = compact.load(tmp_path / "s.npz")
    assert d["scores"].dtype == np.float64 and np.array_equal(d["scores"], scores)
    assert len(set(np.float32(scores).tolist())) == 3  # the tie float32 storage (evaluator 1.0.0) created


def test_float32_rounding_would_change_image_metrics_and_float64_does_not(tmp_path):
    """A normal and an anomalous image 1e-9 apart: exact order -> I-AUROC 100; a float32 tie -> 94.4 (AUC counts a tie
    as half). The benchmark row must equal scikit-learn on the method's own float64 scores."""
    from sklearn.metrics import roc_auc_score

    scores = np.array([0.1, 0.2, 0.3, 0.3 + 1e-9, 0.9, 0.95], np.float64)
    labels = np.array([0, 0, 0, 1, 1, 1])
    assert roc_auc_score(labels, np.float32(scores)) == pytest.approx(17 / 18)  # 1.0.0 storage
    ids = [f"/x/test/{'bad' if lab else 'good'}/{k}.png" for k, lab in enumerate(labels)]
    compact.save(tmp_path / "bottle.npz", ids, scores, labels)
    row = score.score_file(tmp_path / "bottle.npz", source="s", variant="v", dataset="mvtec", cls="bottle",
                           shots=0, seed=0)
    assert row["I-AUROC"] == pytest.approx(100 * roc_auc_score(labels, scores)) == pytest.approx(100.0)


def test_compact_rejects_wrong_map_format(tmp_path):
    with pytest.raises(ValueError, match="float16"):
        compact.save(tmp_path / "x.npz", ["a"], [0.1], [0], maps=np.zeros((1, 256, 256), np.float32))


def test_score_file_row(tmp_path):
    make_file(tmp_path / "bottle.npz")
    canon = {(r["id"]): r["label"] for r in score.testset_rows(tmp_path / "bottle.npz", "mvtec", "bottle")}
    row = score.score_file(tmp_path / "bottle.npz", source="m", variant="v", dataset="mvtec_ad", cls="bottle",
                           shots=0, seed=0, testsets={("mvtec", "bottle"): canon})
    assert row["dataset"] == "mvtec" and row["testset"] == "canonical" and row["reason"] == ""
    assert row["n_normal"] == 4 and row["n_anomalous"] == 4
    assert all(not math.isnan(row[m]) for m in METRICS)


def test_testset_difference_is_reported(tmp_path):
    make_file(tmp_path / "a.npz")
    canon = {f"test/good/{k:03d}.png": 0 for k in range(4)} | {f"test/bad/{k:03d}.png": 1 for k in range(4, 9)}
    d = compact.load(tmp_path / "a.npz")
    msg = score.compare_testset(d["ids"], d["labels"], canon, "mvtec")
    assert msg.startswith("different: 8 of 9")


def test_canonical_labels_replace_a_methods_wrong_labels(tmp_path):
    """A method that labelled one defective image normal (as AnomalyVFM's 96 px mask resize did on KSDD) is scored
    with the canonical label; the row says how many of its labels differed and keeps the canonical test-set verdict."""
    from sklearn.metrics import roc_auc_score

    ids = [f"/x/test/{'bad' if k >= 3 else 'good'}/{k:03d}.png" for k in range(6)]
    canon = {f"test/{'bad' if k >= 3 else 'good'}/{k:03d}.png": int(k >= 3) for k in range(6)}
    scores, own = [0.1, 0.2, 0.3, 0.25, 0.8, 0.9], [0, 0, 0, 0, 1, 1]  # image 3 is defective but labelled normal
    compact.save(tmp_path / "bottle.npz", ids, scores, own)
    row = score.score_file(tmp_path / "bottle.npz", source="s", variant="v", dataset="mvtec", cls="bottle", shots=0,
                           seed=0, testsets={("mvtec", "bottle"): canon})
    truth = [int(k >= 3) for k in range(6)]
    assert row["I-AUROC"] == pytest.approx(100 * roc_auc_score(truth, scores))
    assert row["I-AUROC"] != pytest.approx(100 * roc_auc_score(own, scores))
    assert row["label_source"] == "canonical (1 of the method's own labels differ)"
    assert row["testset"] == "canonical" and row["ids_sha256"] == score.ids_digest(ids, truth, "mvtec")


@pytest.mark.parametrize("canon, expected", [
    (None, "method's own (no canonical list)"),
    ({"test/good/000.png": 0}, "method's own (images not in the canonical set)"),  # an image outside the list
    ({"test/good/000.png": 0, "test/bad/001.png": 1, "test/good/002.png": 0}, "canonical"),  # a superset is fine
])
def test_label_source_rules(canon, expected):
    ids, own = ["/x/test/good/000.png", "/x/test/bad/001.png"], [0, 1]
    labels, source = score.canonical_labels(ids, own, canon, "mvtec")
    assert source == expected and labels.tolist() == [False, True]


def test_image_only_dataset_gives_no_pixel_metrics(tmp_path):
    make_file(tmp_path / "h.npz")
    row = score.score_file(tmp_path / "h.npz", source="m", variant="v", dataset="headct", cls="head_ct", shots=0,
                           seed=0)
    assert not math.isnan(row["I-AUROC"]) and math.isnan(row["P-AUROC"]) and "no pixel masks" in row["reason"]


def test_pixel_only_dataset_gives_no_image_metrics(tmp_path):
    make_file(tmp_path / "k.npz", labels=[1, 1, 1, 1])
    row = score.score_file(tmp_path / "k.npz", source="m", variant="v", dataset="kvasir", cls="polyp", shots=0,
                           seed=0)
    assert math.isnan(row["I-AUROC"]) and not math.isnan(row["P-AUROC"]) and "no normal" in row["reason"]


def test_missing_maps_are_said(tmp_path):
    make_file(tmp_path / "b.npz", with_maps=False)
    row = score.score_file(tmp_path / "b.npz", source="m", variant="v", dataset="btad", cls="01", shots=1, seed=10)
    assert math.isnan(row["P-AUROC"]) and "maps not saved" in row["reason"]


def test_maps_without_any_masks_are_said(tmp_path):
    # maps saved, but no mask store and no masks in the file: pixel metrics cannot be computed, and the row says why
    rng = np.random.default_rng(1)
    labels = np.array([0, 0, 1, 1])
    maps = rng.random((4, 256, 256)).astype(np.float16)
    compact.save(tmp_path / "m.npz", [f"/x/test/{k:03d}.png" for k in range(4)], rng.random(4), labels, maps)
    row = score.score_file(tmp_path / "m.npz", source="m", variant="v", dataset="btad", cls="01", shots=0, seed=0)
    assert math.isnan(row["P-AUROC"]) and not math.isnan(row["I-AUROC"])
    assert row["reason"] == "n/a: masks not given (pixel metrics not computed)"


def test_maps_with_own_masks_need_no_reason(tmp_path):
    make_file(tmp_path / "o.npz")
    row = score.score_file(tmp_path / "o.npz", source="m", variant="v", dataset="btad", cls="01", shots=0, seed=0)
    assert not math.isnan(row["P-AUROC"]) and row["reason"] == ""


def test_aggregate_means_over_classes_then_seeds():
    base = {"source": "s", "variant": "v", "dataset": "btad", "shots": 1, "testset": "canonical", "note": ""}
    rows = []
    for seed, vals in (("10", (90.0, 80.0)), ("20", (70.0, 60.0))):
        for cls, v in zip(("01", "02"), vals, strict=True):
            rows.append({**base, "class": cls, "seed": seed, **dict.fromkeys(METRICS, v)})
    rows[0]["P-AP"] = math.nan  # a NaN class is left out of that metric's mean
    out = score.aggregate(rows)
    assert len(out) == 1 and out[0]["n_seeds"] == 2 and out[0]["n_classes"] == 2
    assert out[0]["I-AUROC"] == pytest.approx(75.0)  # mean(85, 65)
    assert out[0]["I-AUROC_sd"] == pytest.approx(np.std([85, 65], ddof=1))
    assert out[0]["P-AP"] == pytest.approx((80 + 65) / 2)
    assert out[0]["n_seeds_image"] == 2 and out[0]["n_seeds_pixel"] == 2


def test_aggregate_counts_seeds_with_pixel_metrics_separately():
    base = {"source": "s", "variant": "v", "dataset": "btad", "shots": 1, "class": "01", "testset": "canonical"}
    rows = [{**base, "seed": "10", **dict.fromkeys(METRICS, 90.0)},
            {**base, "seed": "20", **dict.fromkeys(METRICS, 80.0)}]
    for m in METRICS:
        if m.startswith(("P-", "AUPRO", "PRO")):
            rows[1][m] = math.nan  # seed 20: image scores only
    out = score.aggregate(rows)[0]
    assert out["n_seeds_image"] == 2 and out["n_seeds_pixel"] == 1
    assert out["P-AUROC"] == pytest.approx(90.0) and math.isnan(out["P-AUROC_sd"])


def test_aggregate_reports_the_versions_of_the_rows_it_averaged():
    base = {"source": "s", "variant": "v", "dataset": "btad", "shots": 1, "class": "01", "testset": "canonical",
            **dict.fromkeys(METRICS, 90.0)}
    out = score.aggregate([{**base, "seed": "10", "evaluator_version": "1.0.0"},
                           {**base, "seed": "20", "evaluator_version": "1.1.0"}])[0]
    assert out["evaluator_version"] == "1.0.0 1.1.0"
    assert score.aggregate([{**base, "seed": "10"}])[0]["evaluator_version"] == M.EVALUATOR_VERSION  # in-memory rows


def test_cli_round_trip(tmp_path):
    for cls in ("01", "02"):
        make_file(tmp_path / f"{cls}.npz", seed=int(cls))
    with open(tmp_path / "jobs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "source", "variant", "dataset", "class", "shots", "seed", "note"])
        w.writeheader()
        for cls in ("01", "02"):
            w.writerow({"path": tmp_path / f"{cls}.npz", "source": "m", "variant": "v", "dataset": "btad",
                        "class": cls, "shots": 0, "seed": 0, "note": ""})
    score.main(["files", str(tmp_path / "jobs.csv"), str(tmp_path / "rows.csv")])
    score.main(["summary", str(tmp_path / "rows.csv"), str(tmp_path / "sum.csv")])
    with open(tmp_path / "rows.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    with open(tmp_path / "sum.csv", newline="") as f:
        summ = list(csv.DictReader(f))
    assert len(rows) == 2 and len(summ) == 1
    assert float(summ[0]["I-AUROC"]) == pytest.approx(np.mean([float(r["I-AUROC"]) for r in rows]), abs=1e-5)


def make_mask_store(root, files):
    """A canonical-mask store like benchmark/kaggle/canonical_masks writes: <dataset>/<class>.npz + manifest."""
    import hashlib
    import json

    man = {}
    for (name, cls), (ids, labels, masks) in files.items():
        f = root / name / f"{cls.replace(' ', '_')}.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, ids=np.array(ids, dtype=str), labels=np.array(labels, dtype=np.uint8),
                 masks=np.packbits(masks, axis=-1))
        man[f"{name}/{cls}"] = {"file": str(f.relative_to(root)), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
    (root / "MASKS_MANIFEST.json").write_text(json.dumps(man))
    return score.MaskStore(root)


def test_canonical_masks_replace_the_methods_own(tmp_path):
    make_file(tmp_path / "bottle.npz")
    d = compact.load(tmp_path / "bottle.npz")
    own = score.score_file(tmp_path / "bottle.npz", source="m", variant="v", dataset="mvtec", cls="bottle",
                           shots=0, seed=0)
    order = np.arange(len(d["ids"]))[::-1]  # the store keeps another image order: lookup must go by id
    moved = d["masks"].copy()
    moved[:, :, :40] = False  # canonical masks differ from the file's (half of every defect removed)
    store = make_mask_store(tmp_path / "store", {("mvtec_ad", "bottle"): (
        ["/x" + str(i) for i in d["ids"][order]], d["labels"][order], moved[order])})
    row = score.score_file(tmp_path / "bottle.npz", source="m", variant="v", dataset="mvtec", cls="bottle",
                           shots=0, seed=0, masks=store)
    assert row["mask_source"] == "canonical" and own["mask_source"] == "method's own (no canonical masks given)"
    ref = M.evaluate_class(d["scores"], d["labels"], d["maps"], moved)
    assert row["P-AP"] == pytest.approx(ref["P-AP"]) and row["P-AP"] != pytest.approx(own["P-AP"])
    assert row["I-AUROC"] == pytest.approx(own["I-AUROC"])  # image metrics do not depend on masks


def test_images_outside_the_canonical_set_fall_back_to_own_masks(tmp_path):
    make_file(tmp_path / "k.npz")
    d = compact.load(tmp_path / "k.npz")
    store = make_mask_store(tmp_path / "store", {("ksdd", "electrical commutators"): (
        ["kos01/Part0.jpg"], [0], np.zeros((1, 256, 256), bool))})
    row = score.score_file(tmp_path / "k.npz", source="m", variant="v", dataset="ksdd", cls="x", shots=0, seed=0,
                           masks=store)
    assert row["mask_source"].startswith("method's own") and not math.isnan(row["P-AUROC"])
    assert len(d["ids"]) == 8


def test_tampered_mask_file_is_refused(tmp_path):
    make_mask_store(tmp_path / "store", {("btad", "01"): (["a/b/c.bmp"], [1], np.ones((1, 256, 256), bool))})
    f = tmp_path / "store/btad/01.npz"
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(ValueError, match="differs"):
        score.MaskStore(tmp_path / "store")


@pytest.mark.parametrize("scale", [1e-13, 1e-6, 1.0, 3e4, 1e9])
def test_to_float16_keeps_every_metric_for_any_map_scale(scale):
    """Maps at any scale give the same 14 metrics after to_float16 as their float64 originals (up to float16
    rounding, which the power-of-two factor does not change)."""
    rng = np.random.default_rng(3)
    masks = np.zeros((6, 32, 32), bool)
    masks[2:, 8:20, 10:22] = True
    maps = (rng.random(masks.shape) + 1.5 * masks) * scale
    maps16, e = compact.to_float16(maps)
    assert maps16.dtype == np.float16 and np.isfinite(maps16).all()
    assert 2 ** 14 <= float(np.abs(maps16.astype(np.float64)).max()) < 2 ** 15 + 32
    ref = M.pixel_metrics((maps * 2.0 ** e).astype(np.float16).astype(np.float64), masks)
    got = M.pixel_metrics(maps16, masks)
    for k in M.PIXEL_METRICS:
        assert got[k] == pytest.approx(ref[k], abs=1e-9), k
    base = M.pixel_metrics(maps, masks)  # float64 originals: only float16 rounding separates them
    for k in ("P-AUROC", "AUPRO@30"):
        assert got[k] == pytest.approx(base[k], abs=0.5), k


def test_power_of_two_scaling_is_exactly_metric_neutral():
    rng = np.random.default_rng(4)
    masks = np.zeros((5, 24, 24), bool)
    masks[1:, 5:12, 6:14] = True
    maps = np.round(rng.random(masks.shape) + masks, 3)
    a, b = M.pixel_metrics(maps, masks), M.pixel_metrics(maps * 2.0 ** 20, masks)
    for k in M.PIXEL_METRICS:
        assert a[k] == pytest.approx(b[k], abs=1e-12), k


def test_to_float16_refuses_non_finite_and_keeps_zero_maps():
    with pytest.raises(ValueError):
        compact.to_float16(np.array([[[np.inf]]]))
    z, e = compact.to_float16(np.zeros((1, 2, 2)))
    assert e == 0 and not z.any()
