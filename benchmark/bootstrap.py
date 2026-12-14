"""Paired cluster-bootstrap confidence intervals for the difference between two methods (AGENTS.md section 2, rule 6).

What: paired_diff(a, b) for one dataset. a, b: {class: (ids, scores, labels)} of two methods on the same test images
(matched by normalized id; labels must agree). Each of B draws resamples every class's test images with replacement,
normal and defective images separately (stratified: the class keeps its counts, so I-AUROC stays defined), the image
being the cluster (its score and label move together), and applies the SAME draw to both methods (paired). The
dataset value is the mean over classes of the class's I-AUROC, as in summary.csv. Returns the difference a - b on the
original images and the percentile interval of the B differences.
Why: a difference between two methods on one test set is only a finding if it exceeds the sampling noise of that test
set; the pairing removes the part of the noise both methods share (hard images are hard for both).
Scope: I-AUROC (the primary image metric) on single runs; few-shot runs also vary over seeds (summary.csv's SD), which
this interval does not include.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

B_DEFAULT = 1000


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """I-AUROC in percent by the rank-sum formula (ties count one half; equals scikit-learn's roc_auc_score)."""
    labels = labels.astype(bool)
    n1, n0 = int(labels.sum()), int((~labels).sum())
    ranks = rankdata(scores)
    return 100.0 * (ranks[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def aligned(a: dict, b: dict, norm) -> dict:
    """{class: (scores_a, scores_b, labels)} with b reordered to a's images; refuses other images or labels."""
    out = {}
    if set(a) != set(b):
        raise ValueError(f"classes differ: {sorted(set(a) ^ set(b))}")
    for cls in a:
        ida, sa, la = a[cls]
        idb, sb, lb = b[cls]
        ka, kb = [norm(i) for i in ida], [norm(i) for i in idb]
        pos = {k: j for j, k in enumerate(kb)}
        if sorted(ka) != sorted(kb) or len(pos) != len(kb):
            raise ValueError(f"{cls}: the two methods were scored on different images")
        order = np.array([pos[k] for k in ka])
        if not np.array_equal(np.asarray(la, bool), np.asarray(lb, bool)[order]):
            raise ValueError(f"{cls}: labels differ between the two methods")
        out[cls] = (np.asarray(sa, float), np.asarray(sb, float)[order], np.asarray(la, bool))
    return out


def paired_diff(a: dict, b: dict, norm=lambda i: i, n_boot: int = B_DEFAULT, seed: int = 0,
                level: float = 0.95) -> dict:
    """Difference a - b of the dataset I-AUROC and its paired, stratified bootstrap interval (see module docstring).
    Classes without both a normal and a defective image are left out (I-AUROC undefined), as in the evaluator."""
    data = {c: v for c, v in aligned(a, b, norm).items() if v[2].any() and not v[2].all()}
    if not data:
        raise ValueError("no class with both normal and defective images")
    rng = np.random.default_rng(seed)
    point_a = np.mean([auroc(sa, lab) for sa, _, lab in data.values()])
    point_b = np.mean([auroc(sb, lab) for _, sb, lab in data.values()])
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        da, db = [], []
        for sa, sb, lab in data.values():
            pos, neg = np.flatnonzero(lab), np.flatnonzero(~lab)
            idx = np.concatenate([rng.choice(pos, pos.size), rng.choice(neg, neg.size)])
            da.append(auroc(sa[idx], lab[idx]))
            db.append(auroc(sb[idx], lab[idx]))
        diffs[i] = np.mean(da) - np.mean(db)
    lo, hi = np.percentile(diffs, [50 * (1 - level), 50 * (1 + level)])
    return {"a": float(point_a), "b": float(point_b), "diff": float(point_a - point_b), "lo": float(lo),
            "hi": float(hi), "classes": len(data), "n_boot": n_boot, "seed": seed,
            "significant": bool(lo > 0 or hi < 0)}


def paired_diff_runs(a: dict, b: dict, norm=lambda i: i, n_boot: int = B_DEFAULT, seed: int = 0,
                     level: float = 0.95) -> dict:
    """paired_diff over several runs of each method on the same test images (few-shot: the standard draws' seeds).
    a, b: {class: {run: (ids, scores, labels)}}, the same runs on both sides. The value is the mean over runs and
    classes of the class I-AUROC (the mean over seeds of the dataset value, as in RESULTS.md). Each bootstrap draw
    resamples a class's images once and applies that draw to every run of both methods: the runs share their test
    images, so resampling them separately would understate the noise. Run-to-run (seed) variation is not in the
    interval (the same runs enter every draw). With one run per class this equals paired_diff exactly."""
    if set(a) != set(b):
        raise ValueError(f"classes differ: {sorted(set(a) ^ set(b))}")
    data = {}
    for cls in a:
        runs = sorted(a[cls])
        if not runs or set(runs) != set(b[cls]):
            raise ValueError(f"{cls}: the two methods have different runs ({runs} vs {sorted(b[cls])})")
        ref = a[cls][runs[0]]
        sa = np.stack([aligned({cls: ref}, {cls: a[cls][r]}, norm)[cls][1] for r in runs])
        sb = np.stack([aligned({cls: ref}, {cls: b[cls][r]}, norm)[cls][1] for r in runs])
        lab = np.asarray(ref[2], bool)
        if lab.any() and not lab.all():  # I-AUROC undefined otherwise, as in the evaluator
            data[cls] = (sa, sb, lab)
    if not data:
        raise ValueError("no class with both normal and defective images")
    rng = np.random.default_rng(seed)

    def value(s: np.ndarray, lab: np.ndarray) -> float:  # mean over runs of the class I-AUROC
        return float(np.mean([auroc(row, lab) for row in s]))

    point_a = np.mean([value(sa, lab) for sa, _, lab in data.values()])
    point_b = np.mean([value(sb, lab) for _, sb, lab in data.values()])
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        da, db = [], []
        for sa, sb, lab in data.values():
            pos, neg = np.flatnonzero(lab), np.flatnonzero(~lab)
            idx = np.concatenate([rng.choice(pos, pos.size), rng.choice(neg, neg.size)])
            da.append(value(sa[:, idx], lab[idx]))
            db.append(value(sb[:, idx], lab[idx]))
        diffs[i] = np.mean(da) - np.mean(db)
    lo, hi = np.percentile(diffs, [50 * (1 - level), 50 * (1 + level)])
    return {"a": float(point_a), "b": float(point_b), "diff": float(point_a - point_b), "lo": float(lo),
            "hi": float(hi), "classes": len(data), "runs": len(next(iter(data.values()))[0]), "n_boot": n_boot,
            "seed": seed, "significant": bool(lo > 0 or hi < 0)}
