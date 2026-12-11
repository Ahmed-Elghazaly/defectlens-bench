"""The shared 10-metric evaluator must be byte-identical in AdaptCLIP-Repro and AnomalyVFM-Repro (owner 2026-12-07:
one evaluator for both models). Both repos pin the same SHA-256 here; a change to fullmetrics.py is made in
AdaptCLIP-Repro, copied unchanged into AnomalyVFM-Repro, and this constant is updated in both."""

from pathlib import Path

from anomalyvfm_repro import fullmetrics

FULLMETRICS_SHA256 = "218e6b7c34bbf88f750e36fb3bdbdb9573638dbb8146eba8e48bcd535ca54c80"


def test_fullmetrics_is_the_shared_copy():
    assert fullmetrics.sha256_of(Path(fullmetrics.__file__)) == FULLMETRICS_SHA256
