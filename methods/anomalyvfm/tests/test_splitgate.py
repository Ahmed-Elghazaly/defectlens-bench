"""B1-split-gate rule on exact toy logs: offsets must match exactly, weights and losses within 3x the GPU noise."""

import csv

import pytest

from anomalyvfm_repro import splitgate

HEADER = ["rank", "step", "accumulation_index", "offset_before", "offset_after", "loss", "img_loss", "mask_loss"]


def write(path, rows):
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([HEADER, *rows])
    return path


def log(losses, rank_of=lambda a: 0, delta=8, shift=0):
    """2 steps x 4 micro-batches; micro-batch (s, a) has offsets (s*4+a)*delta + shift and the given loss."""
    return [[rank_of(a), s, a, (s * 4 + a) * delta + shift, (s * 4 + a + 1) * delta + shift, losses[s * 4 + a],
             0.5, 0.25] for s in range(2) for a in range(4)]


A = [0.5 + i / 100 for i in range(8)]
B = [x + 1e-7 for x in A]  # the GPU's run-to-run noise: 1e-7
NOISY = {"identical": False, "max_abs_diff": 2e-7}


def rows_of(tmp_path, name, rows, ranks=1):
    paths = [write(tmp_path / f"{name}{r}.csv", [x for x in rows if x[0] == r]) for r in range(ranks)]
    return splitgate.read_rng_logs(paths)


def test_a_split_run_within_the_noise_passes(tmp_path):
    a, b = rows_of(tmp_path, "a", log(A)), rows_of(tmp_path, "b", log(B))
    split = rows_of(tmp_path, "s", log([x + 2e-7 for x in A], rank_of=lambda i: i // 2), ranks=2)
    v = splitgate.verdict(a, b, split, NOISY, {"identical": False, "max_abs_diff": 5e-7})
    assert v["pass"] and all(v["checks"].values())
    assert v["loss_noise_B_vs_A"] == pytest.approx(1e-7, rel=1e-3)


def test_a_shifted_random_stream_fails_even_with_equal_losses(tmp_path):
    a, b = rows_of(tmp_path, "a", log(A)), rows_of(tmp_path, "b", log(B))
    split = rows_of(tmp_path, "s", log(A, rank_of=lambda i: i // 2, shift=4), ranks=2)
    v = splitgate.verdict(a, b, split, NOISY, NOISY)
    assert not v["pass"] and v["checks"]["offsets_equal"] is False


def test_weights_beyond_three_times_the_noise_fail(tmp_path):
    a, b = rows_of(tmp_path, "a", log(A)), rows_of(tmp_path, "b", log(B))
    split = rows_of(tmp_path, "s", log(A, rank_of=lambda i: i // 2), ranks=2)
    v = splitgate.verdict(a, b, split, NOISY, {"identical": False, "max_abs_diff": 6.1e-7})
    assert not v["pass"] and v["checks"]["weights_within_noise"] is False


def test_a_deterministic_gpu_requires_bit_identity(tmp_path):
    a, b = rows_of(tmp_path, "a", log(A)), rows_of(tmp_path, "b", log(A))
    split = rows_of(tmp_path, "s", log(A, rank_of=lambda i: i // 2), ranks=2)
    exact = {"identical": True, "max_abs_diff": 0.0}
    assert splitgate.verdict(a, b, split, exact, exact)["pass"]
    v = splitgate.verdict(a, b, split, exact, {"identical": False, "max_abs_diff": 1e-9})
    assert not v["pass"]


def test_a_loss_beyond_the_noise_fails(tmp_path):
    a, b = rows_of(tmp_path, "a", log(A)), rows_of(tmp_path, "b", log(B))
    wrong = list(A)
    wrong[5] += 1e-5  # one micro-batch off by 100x the noise
    split = rows_of(tmp_path, "s", log(wrong, rank_of=lambda i: i // 2), ranks=2)
    v = splitgate.verdict(a, b, split, NOISY, NOISY)
    assert not v["pass"] and v["checks"]["losses_within_noise"] is False


def test_missing_or_repeated_micro_batches_fail(tmp_path):
    a, b = rows_of(tmp_path, "a", log(A)), rows_of(tmp_path, "b", log(B))
    split = rows_of(tmp_path, "s", log(A, rank_of=lambda i: i // 2)[:-1], ranks=2)
    assert splitgate.verdict(a, b, split, NOISY, NOISY)["checks"]["same_micro_batches"] is False
    twice = write(tmp_path / "twice.csv", log(A)[:2] + log(A)[:1])
    with pytest.raises(ValueError, match="appears twice"):
        splitgate.read_rng_logs([twice])


def test_incomparable_weights_fail(tmp_path):
    a, b = rows_of(tmp_path, "a", log(A)), rows_of(tmp_path, "b", log(B))
    split = rows_of(tmp_path, "s", log(A, rank_of=lambda i: i // 2), ranks=2)
    v = splitgate.verdict(a, b, split, NOISY, {"identical": False, "error": "different tensor names"})
    assert not v["pass"]
