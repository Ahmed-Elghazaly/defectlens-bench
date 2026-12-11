"""Copied from AdaptCLIP-Repro tests/test_fullmetrics.py (package name changed). Tests of the shared 10-metric evaluator (fullmetrics.py): hand-worked toy cases, agreement with scikit-learn and
torchmetrics 1.7.3 (the libraries behind both repos' recorded numbers), the exact AUPRO reference, chunking and the
compact map files."""

import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from anomalyvfm_repro import fullmetrics as fm


def tm_aupr(scores, labels, got: float) -> None:
    """Check `got` against AdaptCLIP's recorded AP: torchmetrics' PR curve + auc(reorder=True), as upstream
    metrics/aupr.py does (torchmetrics counts in float32, hence 1e-6). Skipped where torchmetrics is absent (the
    vendored copy in AnomalyVFM-Repro); AdaptCLIP-Repro's lock has it."""
    try:
        import torchmetrics  # noqa: F401
    except ImportError:
        return
    from torchmetrics.functional.classification import binary_precision_recall_curve
    from torchmetrics.utilities.compute import auc

    prec, rec, _ = binary_precision_recall_curve(torch.as_tensor(scores, dtype=torch.float64),
                                                 torch.as_tensor(labels).long())
    assert got == pytest.approx(float(auc(rec, prec, reorder=True)), abs=1e-6)


def sk_f1max(scores, labels) -> float:
    p, r, _ = precision_recall_curve(labels, scores)
    return float(np.max(2 * p * r / (p + r + 1e-10)))


def random_case(rng, n, ties=False, pos_rate=0.3):
    s = rng.random(n)
    if ties:
        s = np.round(s * 20) / 20  # many equal scores
    y = (rng.random(n) < pos_rate).astype(int)
    y[0], y[1] = 0, 1  # both classes present
    return s, y


# ------------------------------------------------------------------ image level
def test_image_toy_by_hand():
    # scores 0.8(+) 0.4(-) 0.35(+) 0.1(-): ROC points (0,.5) (.5,.5) (.5,1) (1,1) -> AUROC .75
    # PR: (P=1,R=.5) (P=.5,R=.5) (P=2/3,R=1) (P=.5,R=1) -> AP = .5*1 + .5*2/3 = 5/6; F1max = max(2/3, .8) = .8
    out = fm.image_metrics([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1])
    assert out["I-AUROC"] == pytest.approx(0.75)
    assert out["I-AP"] == pytest.approx(5 / 6)
    assert out["I-F1max"] == pytest.approx(0.8, abs=1e-9)
    # TPR at FPR <= 1%: only the point (0, .5) qualifies
    assert out["I-TPR@1%FPR"] == pytest.approx(0.5)
    assert out["I-TPR@5%FPR"] == pytest.approx(0.5)
    # torchmetrics trapezoid: levels R=0 (max P 1), R=.5 (min .5, max 1), R=1 (min .5): .25*(1+.5) + .25*(1+.5)
    assert out["I-AUPR-trapz"] == pytest.approx(0.75)
    tm_aupr([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1], out["I-AUPR-trapz"])


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("seed", range(6))
def test_image_matches_sklearn_and_torchmetrics(seed, ties):
    rng = np.random.default_rng(seed)
    s, y = random_case(rng, 300, ties)
    out = fm.image_metrics(s, y)
    assert out["I-AUROC"] == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    assert out["I-AP"] == pytest.approx(average_precision_score(y, s), abs=1e-12)
    assert out["I-F1max"] == pytest.approx(sk_f1max(s, y), abs=1e-12)
    tm_aupr(s, y, out["I-AUPR-trapz"])
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    for name, lim in fm.TPR_AT_FPR.items():
        assert out[name] == pytest.approx(tpr[fpr <= lim].max(), abs=1e-12)


def test_image_all_one_class_is_nan():
    out = fm.image_metrics([0.2, 0.3], [1, 1])
    assert all(np.isnan(out[m]) for m in fm.IMAGE_METRICS)


def test_image_rejects_nan_and_mismatch():
    with pytest.raises(ValueError):
        fm.image_metrics([0.1, float("nan")], [0, 1])
    with pytest.raises(ValueError):
        fm.image_metrics([0.1, 0.2, 0.3], [0, 1])


def test_aupr_trapz_with_negative_only_top_scores():
    # top two scores negative: torchmetrics puts (R=0, P=0) points before the appended (0, 1)
    s, y = [0.9, 0.8, 0.7, 0.6, 0.5], [0, 0, 1, 0, 1]
    tm_aupr(s, y, fm.image_metrics(s, y)["I-AUPR-trapz"])


# ------------------------------------------------------------------ float keys
def test_float_keys_order_preserving():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 3, 5000), [0.0, -0.0, 1e-30, -1e-30, 1e30, -1e30, 1.0, 1.0]]).astype(np.float32)
    k = fm.float_keys(torch.as_tensor(x)).numpy()
    order = np.argsort(x, kind="stable")
    assert np.all(np.diff(k[order]) >= 0)  # monotone
    assert k[x == 0.0].min() == k[x == 0.0].max()  # +0 and -0 share a key
    assert k.min() >= 0 and k.max() < 2 ** fm.KEY_BITS


def test_float_keys_exact_for_float16_values():
    # every float16 value fits in the top 24 bits of float32: distinct halves -> distinct keys
    x = torch.arange(0, 2 ** 15, dtype=torch.int16).view(torch.float16)
    x = x[torch.isfinite(x)].float()
    k = fm.float_keys(x)
    assert len(torch.unique(k)) == len(torch.unique(x))


def test_float_keys_rejects_nan():
    with pytest.raises(ValueError):
        fm.float_keys(torch.tensor([0.1, float("nan")]))


# ------------------------------------------------------------------ pixel level
def pix_case(rng, n=6, h=16, w=16, ties=False):
    maps = rng.random((n, h, w)).astype(np.float32)
    if ties:
        maps = np.round(maps * 30) / 30
    masks = np.zeros((n, h, w), dtype=bool)
    masks[1, 2:6, 3:7] = True
    masks[1, 10:12, 10:15] = True  # second region, same image
    masks[3, 0:3, 0:16] = True
    masks[4, 8, 8] = True  # one-pixel region
    maps[masks] += 0.3  # anomalies score higher on average
    return key_exact(maps), masks


def key_exact(maps):
    """Round to float16 values: distinct values keep distinct 24-bit keys, so binned == exact."""
    return maps.astype(np.float16).astype(np.float32)


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_pixel_matches_sklearn_and_torchmetrics(seed, ties):
    rng = np.random.default_rng(seed)
    maps, masks = pix_case(rng, ties=ties)
    out = fm.pixel_metrics([(torch.as_tensor(maps), torch.as_tensor(masks))])
    s, y = maps.ravel().astype(np.float64), masks.ravel().astype(int)
    assert out["P-AUROC"] == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    assert out["P-AP"] == pytest.approx(average_precision_score(y, s), abs=1e-12)
    assert out["P-F1max"] == pytest.approx(sk_f1max(s, y), abs=1e-12)
    tm_aupr(s, y, out["P-AUPR-trapz"])


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_aupro_equals_exact_reference_on_small_cases(seed, ties):
    # few distinct values: every point of the exact curve is sampled, so the values must agree to rounding
    rng = np.random.default_rng(seed)
    maps, masks = pix_case(rng, ties=ties)
    out = fm.pixel_metrics([(torch.as_tensor(maps), torch.as_tensor(masks))])
    for name, lim in fm.AUPRO_LIMITS.items():
        assert out[name] == pytest.approx(fm.aupro_exact(maps, masks, lim), abs=1e-12)


def test_aupro_sampled_close_to_exact_on_large_case():
    # ~400k distinct values: the threshold sample must stay within the documented bound
    rng = np.random.default_rng(7)
    maps, masks = pix_case(rng, n=40, h=100, w=100)
    for k in range(5, 40, 3):  # more regions of various sizes
        masks[k, k:k + 7, 20:20 + k] = True
    # 15-bit mantissas in [1, 2): 32,768 distinct values, all key-exact, so only the threshold sample differs
    maps = 1 + np.floor((0.7 * rng.random(maps.shape) + 0.25 * masks) * 2 ** 15) / 2 ** 15
    maps = maps.astype(np.float32)
    assert len(np.unique(maps)) > 3 * fm.AUPRO_POINTS
    out = fm.pixel_metrics([(torch.as_tensor(maps), torch.as_tensor(masks))])
    for name, lim in fm.AUPRO_LIMITS.items():
        assert out[name] == pytest.approx(fm.aupro_exact(maps, masks, lim), abs=2e-5)


def test_key_ties_effect_is_tiny_on_float32_maps():
    # unrounded float32 maps: scores closer than ~3e-5 (relative) share a key; the effect must stay << 0.01 pp
    rng = np.random.default_rng(8)
    maps = rng.random((20, 64, 64)).astype(np.float32)
    masks = np.zeros(maps.shape, dtype=bool)
    masks[::2, 10:30, 10:30] = True
    maps = maps + 0.3 * masks
    out = fm.pixel_metrics([(torch.as_tensor(maps), torch.as_tensor(masks))])
    s, y = maps.ravel().astype(np.float64), masks.ravel()
    assert out["P-AUROC"] == pytest.approx(roc_auc_score(y, s), abs=1e-5)
    assert out["P-AP"] == pytest.approx(average_precision_score(y, s), abs=1e-5)
    assert out["AUPRO@30"] == pytest.approx(fm.aupro_exact(maps, masks, 0.3), abs=1e-5)


def test_aupro_by_hand():
    # one image, scores [[.9,.1],[.8,.2]]; region = the .9 pixel -> PRO 1 at FPR 0: AUPRO 1
    maps = np.array([[[0.9, 0.1], [0.8, 0.2]]], dtype=np.float32)
    m1 = np.array([[[True, False], [False, False]]])
    m2 = np.array([[[False, False], [True, False]]])  # region = the .8 pixel, below the .9 normal pixel
    for masks, want30 in ((m1, 1.0), (m2, 0.0)):
        assert fm.aupro_exact(maps, masks, 0.3) == pytest.approx(want30)
        got = fm.pixel_metrics([(torch.as_tensor(maps), torch.as_tensor(masks))])["AUPRO@30"]
        assert got == pytest.approx(want30)
    # two regions in two images: normal scores .1 .2 .3 (and .25 .35 in image 2), regions .5 and .28
    maps = np.array([[[0.5, 0.1], [0.2, 0.3]], [[0.28, 0.25], [0.35, 0.05]]], dtype=np.float32)
    masks = np.array([[[1, 0], [0, 0]], [[1, 0], [0, 0]]], dtype=bool)
    # desc: .5 (R1) -> (0, .5); .35 N -> (1/6, .5); .3 N -> (2/6, .5)... AUPRO@30 = .5*.3/.3 = .5 (the .28 region
    # appears at FPR 3/6 > .3)
    assert fm.aupro_exact(maps, masks, 0.3) == pytest.approx(0.5)
    assert fm.pixel_metrics([(torch.as_tensor(maps), torch.as_tensor(masks))])["AUPRO@30"] == pytest.approx(0.5)


def test_pixel_chunking_changes_nothing(monkeypatch):
    rng = np.random.default_rng(3)
    maps, masks = pix_case(rng, n=8)
    whole = fm.pixel_metrics([(torch.as_tensor(maps), torch.as_tensor(masks))])
    split = fm.pixel_metrics([(torch.as_tensor(maps[:3]), torch.as_tensor(masks[:3])),
                              (torch.as_tensor(maps[3:]), torch.as_tensor(masks[3:]))])
    monkeypatch.setattr(fm, "CHUNK_PIXELS", 16 * 16)  # one image per chunk
    tiny = fm.pixel_metrics([(torch.as_tensor(maps), torch.as_tensor(masks))])
    assert whole == split == tiny


def test_accumulator_batches_equal_whole_class(monkeypatch):
    rng = np.random.default_rng(9)
    maps, masks = pix_case(rng, n=9)
    scores, labels = maps.reshape(9, -1).max(1), masks.reshape(9, -1).any(1)
    whole = fm.evaluate_class(scores, labels, [(torch.as_tensor(maps), torch.as_tensor(masks))])
    acc = fm.ClassAccumulator("cpu")
    for a in (0, 2, 3, 7):  # uneven batches, one of them without anomalies
        b = {0: 2, 2: 3, 3: 7, 7: 9}[a]
        acc.add(torch.as_tensor(scores[a:b]), torch.as_tensor(labels[a:b]), torch.as_tensor(maps[a:b]),
                torch.as_tensor(masks[a:b]))
    assert acc.compute() == whole
    monkeypatch.setattr(fm, "REGION_BLOCK_CELLS", 10)  # one region per block
    assert fm.evaluate_class(scores, labels, [(torch.as_tensor(maps), torch.as_tensor(masks))]) == whole
    assert whole["I-AUROC"] == fm.image_metrics(scores, labels)["I-AUROC"]


def test_accumulator_regions_do_not_join_across_images():
    # the same mask in two images: two regions, not one; an anomaly touching the image border stays one region
    maps = torch.zeros(2, 4, 4)
    masks = torch.zeros(2, 4, 4, dtype=torch.bool)
    masks[:, 0:2, 0:2] = True
    acc = fm.ClassAccumulator("cpu", image=False)
    acc.add(maps=maps, masks=masks)
    assert acc.n_regions == 2 and torch.cat(acc.region_sizes).tolist() == [4, 4]
    masks2 = torch.zeros(1, 4, 4, dtype=torch.bool)
    masks2[0, 0, 0] = masks2[0, 1, 1] = True  # diagonal neighbours: one 8-connected region
    acc2 = fm.ClassAccumulator("cpu", image=False)
    acc2.add(maps=torch.zeros(1, 4, 4), masks=masks2)
    assert acc2.n_regions == 1


def test_pixel_float16_and_masks_as_float():
    rng = np.random.default_rng(4)
    maps, masks = pix_case(rng)
    h = torch.as_tensor(maps).half()
    a = fm.pixel_metrics([(h, torch.as_tensor(masks).float())])
    s = h.float().numpy().ravel().astype(np.float64)
    assert a["P-AUROC"] == pytest.approx(roc_auc_score(masks.ravel(), s), abs=1e-12)
    assert a["AUPRO@5"] == pytest.approx(fm.aupro_exact(h.float().numpy(), masks, 0.05), abs=1e-12)


def test_pixel_no_anomaly_is_nan():
    maps = torch.rand(2, 4, 4)
    out = fm.pixel_metrics([(maps, torch.zeros(2, 4, 4))])
    assert all(np.isnan(out[m]) for m in fm.PIXEL_METRICS)


def test_pixel_shape_mismatch_raises():
    with pytest.raises(ValueError):
        fm.pixel_metrics([(torch.rand(2, 4, 4), torch.zeros(2, 4, 5))])


def test_trapezoid_to_interpolates_like_mvtec():
    x, y = np.array([0.0, 0.2, 0.4]), np.array([0.0, 1.0, 1.0])
    assert fm.trapezoid_to(x, y, 0.3) == pytest.approx(0.1 + 0.1)
    assert fm.trapezoid_to(x, y, 0.2) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        fm.trapezoid_to(x, y, 0.5)


# ------------------------------------------------------------------ class / dataset
def test_evaluate_class_levels():
    rng = np.random.default_rng(5)
    maps, masks = pix_case(rng)
    pairs = [(torch.as_tensor(maps), torch.as_tensor(masks))]
    labels = masks.reshape(len(masks), -1).any(1)
    scores = maps.reshape(len(maps), -1).max(1)
    both = fm.evaluate_class(scores, labels, pairs)
    assert set(fm.METRICS) <= set(both) and set(fm.PARITY_METRICS) <= set(both)
    assert set(fm.evaluate_class(scores, labels)) == set(fm.IMAGE_METRICS) | {"I-AUPR-trapz"}
    assert set(fm.evaluate_class(pairs=pairs)) == set(fm.PIXEL_METRICS) | {"P-AUPR-trapz"}


def test_dataset_mean_keeps_nan():
    m = fm.dataset_mean({"a": {"I-AUROC": 0.8, "P-AUROC": 0.9}, "b": {"I-AUROC": 0.6}})
    assert m["I-AUROC"] == pytest.approx(0.7)
    assert np.isnan(m["P-AUROC"])


# ------------------------------------------------------------------ maps
def test_map_writer_roundtrip(tmp_path):
    w = fm.MapWriter(tmp_path / "maps", {"run": "toy"})
    rng = np.random.default_rng(6)
    for start in (0, 3):
        maps = torch.as_tensor(rng.random((3, 518, 518)).astype(np.float32))
        masks = maps > 0.9
        w.add("bottle", [f"img{start + i}" for i in range(3)], [0.1, 0.2, 0.3], [0, 1, 1], maps, masks)
    path = w.close_class("bottle")
    d = fm.load_maps(path)
    assert d["maps"].shape == (6, 256, 256) and d["maps"].dtype == np.float16
    assert d["masks"].shape == (6, 256, 256) and d["masks"].dtype == bool
    assert list(d["ids"]) == [f"img{i}" for i in range(6)]
    assert d["labels"].tolist() == [0, 1, 1, 0, 1, 1]
    import json
    man = json.loads((tmp_path / "maps" / "MAPS_MANIFEST.json").read_text())
    assert man["classes"]["bottle"]["sha256"] == fm.sha256_of(path)
    assert man["info"] == {"run": "toy"} and man["map_size"] == 256


def test_map_resize_values():
    # a constant map stays constant; upsampling a 96x96 map is plain bilinear (no antialias)
    assert torch.all(fm.to_map_size(torch.full((1, 518, 518), 0.25)) == 0.25)
    up = fm.to_map_size(torch.rand(2, 96, 96))
    assert up.shape == (2, 256, 256) and up.dtype == torch.float16
    m = torch.zeros(1, 96, 96)
    m[0, 10:20, 10:20] = 1
    assert fm.mask_to_map_size(m).sum() > 0


def test_map_writer_rejects_duplicates_and_bad_counts(tmp_path):
    w = fm.MapWriter(tmp_path, {})
    with pytest.raises(ValueError):
        w.add("c", ["a"], [0.1, 0.2], [0, 1], torch.rand(2, 8, 8))
    w.add("c", ["a", "a"], [0.1, 0.2], [0, 1], torch.rand(2, 8, 8))
    with pytest.raises(ValueError):
        w.close_class("c")
