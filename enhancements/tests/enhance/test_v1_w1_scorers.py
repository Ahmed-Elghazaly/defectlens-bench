"""Exact toy tests of EXP-V1g-scorers' scorers in experiments/enhance/v1_goodphoto/w1/w1.py (TASK-66).

What is checked, each on data whose right answer is known by construction: the PCA residual is the squared distance to
the fitted plane on both code paths (N <= D: SVD; N > D: covariance) and keeps the fewest components reaching tau;
k-means recovers well-separated groups and is deterministic per seed; local subspaces score points on either of two
lines as 0 and an off-line point by its squared distance; block-wise top-m equals a full sort; knn equals W1's residual
map; ANoCo's closed form matches a loop re-implementation of the paper's equations (prefix rule, norm compatibility,
Eq. 9, Eq. 10) and gives 0 energy to a query that equals an isolated bank row.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("v1g_w1", ROOT / "experiments/enhance/v1_goodphoto/w1/w1.py")
w1 = importlib.util.module_from_spec(_spec)
sys.modules["v1g_w1"] = w1
_spec.loader.exec_module(w1)


def plane_data(n: int, d: int = 6, seed: int = 0):
    """n points on a 2D plane through an offset in R^d, the plane's basis, a unit normal to it, and the offset."""
    g = torch.Generator().manual_seed(seed)
    basis = torch.linalg.qr(torch.randn(d, 3, generator=g))[0]  # 3 orthonormal columns
    offset = torch.randn(d, generator=g)
    coef = torch.randn(n, 2, generator=g) * torch.tensor([3.0, 1.0])
    return offset + coef @ basis[:, :2].T, basis[:, :2], basis[:, 2], offset


@pytest.mark.parametrize("n", [4, 50])  # 4 <= D: SVD path; 50 > D: covariance path
def test_pca_residual_is_the_squared_distance_to_the_plane(n):
    x, plane, normal, offset = plane_data(n)
    mu, basis = w1.pca_fit(x, tau=0.99)
    assert basis.shape[1] == 2
    on = offset + 0.7 * plane[:, 0] - 1.3 * plane[:, 1]
    off = on + 2.5 * normal
    res = w1.pca_score(torch.stack([on, off]), mu, basis)
    assert res[0] == pytest.approx(0.0, abs=1e-4) and res[1] == pytest.approx(6.25, rel=1e-4)


def test_pca_keeps_the_fewest_components_reaching_tau():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(400, 5, generator=g) * torch.tensor([10.0, 3.0, 1.0, 0.1, 0.01])  # variances 100, 9, 1, .01, 1e-4
    _, b99 = w1.pca_fit(x, tau=0.99)
    _, b90 = w1.pca_fit(x, tau=0.90)
    assert b90.shape[1] == 1 and b99.shape[1] == 3
    mu, empty = w1.pca_fit(x[:1], tau=0.99)  # one row: no variance, distance to the mean
    assert empty.shape[1] == 0
    assert w1.pca_score(x[1:2], mu, empty)[0] == pytest.approx(float((x[1] - x[0]).pow(2).sum()), rel=1e-5)


def test_kmeans_recovers_separated_groups_and_is_deterministic():
    g = torch.Generator().manual_seed(2)
    centres = torch.tensor([[0.0, 0.0], [50.0, 0.0], [0.0, 50.0]])
    x = torch.cat([c + torch.randn(30, 2, generator=g) for c in centres])
    labels = w1.kmeans(x, 3, seed=7)
    for i in range(3):
        assert len(set(labels[30 * i:30 * (i + 1)].tolist())) == 1
    assert len(set(labels.tolist())) == 3
    assert torch.equal(labels, w1.kmeans(x, 3, seed=7))


def test_local_subspaces_fit_two_lines():
    g = torch.Generator().manual_seed(3)
    t = torch.rand(60, generator=g) * 10
    line_a = torch.stack([t, torch.zeros_like(t)], 1)  # the x axis
    line_b = torch.stack([torch.full_like(t, 100.0), t], 1)  # the vertical line x = 100
    comps = w1.lpca_fit(torch.cat([line_a, line_b]), seed=0, tau=0.99, k_max=2)
    q = torch.tensor([[4.0, 0.0], [100.0, 7.0], [5.0, 3.0]])
    res = w1.lpca_score(q, comps)
    assert res[0] == pytest.approx(0.0, abs=1e-3) and res[1] == pytest.approx(0.0, abs=1e-3)
    assert res[2] == pytest.approx(9.0, rel=1e-3)  # 3 above the x axis, far from the other line
    assert len(w1.lpca_fit(torch.cat([line_a, line_b]), seed=0)) == 120 // 20  # K capped at N // 20


def test_topm_in_blocks_equals_a_full_sort():
    g = torch.Generator().manual_seed(4)
    q = torch.nn.functional.normalize(torch.randn(9, 8, generator=g), dim=1)
    bank = torch.nn.functional.normalize(torch.randn(53, 8, generator=g), dim=1)
    v, i = w1.sc_topm(q, bank, m=5, chunk=7)
    fv, fi = (q @ bank.T).topk(5, dim=1)
    assert torch.allclose(v, fv) and torch.equal(i, fi)
    assert w1.sc_topm(q, bank[:3], m=5)[0].shape == (9, 3)  # m capped at the bank size


def test_knn_is_w1s_residual_map():
    g = torch.Generator().manual_seed(5)
    q = torch.nn.functional.normalize(torch.randn(12, 8, generator=g), dim=1)
    bank = torch.nn.functional.normalize(torch.randn(40, 8, generator=g), dim=1)
    v, _ = w1.sc_topm(q, bank)
    assert torch.allclose(1.0 - v[:, 0], w1.residual_maps(q, [], bank, [])[0], atol=1e-6)


def anoco_loop(f, bank_raw, bank_unit, lam):
    """ANoCo for one query by the paper's equations, written as plain loops over the whole sorted bank."""
    qu = torch.nn.functional.normalize(f, dim=0)
    s = bank_unit @ qu
    order = torch.argsort(s, descending=True).tolist()
    anchor, s_star = order[0], float(s[order[0]])
    nbrs = []
    for j in order:
        if j != anchor and not float(bank_unit[anchor] @ bank_unit[j]) > s_star:
            break
        nbrs.append(j)
    num, den = lam * f.clone(), lam
    for j in nbrs:
        r = bank_raw[j]
        alpha = 2 * f.norm() * r.norm() / (f.norm() + r.norm())
        w = float(s[j]) * alpha
        num, den = num + w * r, den + w
    new = num / den
    return float((new - f).pow(2).sum() * (1 - torch.nn.functional.cosine_similarity(new, f, dim=0)))


def test_anoco_matches_the_papers_equations():
    g = torch.Generator().manual_seed(6)
    bank_raw = torch.randn(30, 5, generator=g) * 2
    bank_raw[1:6] = bank_raw[0] + 0.05 * torch.randn(5, 5, generator=g)  # a tight group: anchor-consistent neighbours
    bank_unit = torch.nn.functional.normalize(bank_raw, dim=1)
    q = bank_raw[:4] + 0.3 * torch.randn(4, 5, generator=g)
    top_v, top_i = w1.sc_topm(torch.nn.functional.normalize(q, dim=1), bank_unit, m=30)
    ours = w1.anoco_scores(q, bank_raw, bank_unit, top_v, top_i, lam=1.0, rows=3)
    for p in range(4):
        assert float(ours[p]) == pytest.approx(anoco_loop(q[p], bank_raw, bank_unit, 1.0), rel=1e-4, abs=1e-7)


def test_anoco_gives_zero_energy_to_an_exact_isolated_match():
    bank_raw = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]) * 3
    bank_unit = torch.nn.functional.normalize(bank_raw, dim=1)
    q = bank_raw[:1].clone()
    top_v, top_i = w1.sc_topm(torch.nn.functional.normalize(q, dim=1), bank_unit)
    assert float(w1.anoco_scores(q, bank_raw, bank_unit, top_v, top_i)[0]) == pytest.approx(0.0, abs=1e-10)
    far = torch.tensor([[2.0, 2.0, 0.0]])  # between two bank rows: it must move, so its energy is positive
    tv, ti = w1.sc_topm(torch.nn.functional.normalize(far, dim=1), bank_unit)
    assert float(w1.anoco_scores(far, bank_raw, bank_unit, tv, ti)[0]) > 0


def test_combos_and_taps():
    assert len(w1.sc_combos()) == len(w1.SC_SCORERS) * len(w1.SC_LAYERS) * len(w1.SC_BANKS) == 24
    assert w1.sc_taps() == (8, 9, 10, 11, 12, 13, 14, 17) and w1.SC_B18 == w1.TAP_BLOCKS[1]
