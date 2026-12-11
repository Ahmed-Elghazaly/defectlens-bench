"""Exact toy examples: the paper's P-AUPR/I-AUPR is the trapezoidal area of upstream's AUPR, not sklearn's AP.

Worked example (scores 0.1, 0.4, 0.35, 0.8; labels 0, 0, 1, 1). Thresholds from high to low give
(recall, precision) = (0.5, 1), (0.5, 0.5), (1, 2/3), (1, 0.5), plus torchmetrics' end point (0, 1).
Average precision (sklearn) = 0.5*1 + 0.5*(2/3) = 0.8333.
Trapezoid over recall, after torchmetrics' stable sort by recall: points (0,1), (0.5,0.5), (0.5,1), (1,0.5),
(1,2/3) -> 0.5*(1+0.5)/2 + 0 + 0.5*(1+0.5)/2 + 0 = 0.75.
"""

import sys

import pytest
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

PREDS = torch.tensor([0.1, 0.4, 0.35, 0.8])
TARGET = torch.tensor([0, 0, 1, 1])


@pytest.fixture()
def upstream_metrics(upstream_dir, monkeypatch):
    monkeypatch.syspath_prepend(str(upstream_dir))
    for name in [m for m in sys.modules if m == "metrics" or m.startswith("metrics.")]:
        monkeypatch.delitem(sys.modules, name)  # never reuse a `metrics` package from another tree
    import metrics

    return metrics


def test_aupr_is_trapezoid_not_average_precision(upstream_metrics):
    aupr = upstream_metrics.AUPR()(PREDS, TARGET).item()
    assert aupr == pytest.approx(0.75, abs=1e-6)
    assert average_precision_score(TARGET.numpy(), PREDS.numpy()) == pytest.approx(5 / 6)


def test_auroc_matches_sklearn(upstream_metrics):
    # 4 of the 4 (normal, anomalous) pairs ordered correctly except (0.4 vs 0.35): AUROC = 3/4
    assert upstream_metrics.AUROC()(PREDS, TARGET).item() == pytest.approx(0.75)
    assert roc_auc_score(TARGET.numpy(), PREDS.numpy()) == pytest.approx(0.75)


def test_f1max_toy(upstream_metrics):
    # best threshold 0.35: precision 2/3, recall 1 -> F1 = 0.8
    assert upstream_metrics.F1Max()(PREDS, TARGET).item() == pytest.approx(0.8, abs=1e-6)
