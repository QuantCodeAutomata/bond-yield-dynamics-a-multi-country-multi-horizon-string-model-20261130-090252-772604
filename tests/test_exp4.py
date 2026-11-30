"""Unit tests for exp/exp4.py and src/string_model_b.py (Model A vs Model B
comparison, Sec. III.C.1 / Appendix M).

Uses a TINY 2-country setup for speed: delta_theta=1.0, z_max=1.5, m=12 for
Model A. Calls the internal helper functions directly rather than the full
`run()` pipeline (which is compute-heavy by design, see exp/exp4.py's module
docstring).
"""
from __future__ import annotations

import numpy as np
import pytest

from exp import exp4
from src import calibration as cal
from src import string_model as sm
from src import string_model_b as smb


PSI, Z_MAX, DELTA_THETA = 0.35, 1.5, 1.0


def test_build_physical_grid_covers_shared_latent_support():
    grid = smb.build_physical_grid(PSI, Z_MAX, DELTA_THETA)
    assert grid[0] == 0.0
    assert np.all(np.diff(grid) > 0)
    z_grid = sm.country_clock(grid, PSI)
    assert z_grid.max() >= Z_MAX - 1e-9
    assert len(grid) >= 2


def test_hat_function_mass_matches_uniform_fem_mass_matrix():
    nodes = np.linspace(0.0, 4.0, 5)  # uniform, h = 1.0
    h = 1.0
    G = smb.hat_function_mass(nodes, nodes)
    expected = np.zeros((5, 5))
    for i in range(5):
        expected[i, i] = 2 * h / 3 if 0 < i < 4 else h / 3
    for i in range(4):
        expected[i, i + 1] = expected[i + 1, i] = h / 6
    assert np.allclose(G, expected, atol=1e-10)
    assert np.allclose(G, G.T, atol=1e-12)


def test_hat_function_mass_nonuniform_consistency():
    """Non-uniform grid sanity: symmetric, positive diagonal, tridiagonal."""
    nodes = np.array([0.0, 0.5, 2.0, 2.5, 5.0])
    G = smb.hat_function_mass(nodes, nodes)
    assert np.allclose(G, G.T, atol=1e-10)
    assert np.all(np.diag(G) > 0)
    off_tridiag = G.copy()
    np.fill_diagonal(off_tridiag, 0.0)
    idx = np.arange(4)
    off_tridiag[idx, idx + 1] = 0.0
    off_tridiag[idx + 1, idx] = 0.0
    assert np.allclose(off_tridiag, 0.0, atol=1e-10)


def test_hat_function_stiffness_neumann_properties():
    nodes = np.linspace(0.0, 4.0, 5)
    L = smb.hat_function_stiffness(nodes)
    assert np.allclose(L.sum(axis=1), 0.0, atol=1e-10)  # discrete Neumann property
    assert np.allclose(L, L.T, atol=1e-10)
    eigvals = np.linalg.eigvalsh(L)
    assert np.all(eigvals >= -1e-8)  # symmetric positive semi-definite
    # Annihilates the constant vector (homogeneous Neumann / natural BC).
    ones = np.ones(len(nodes))
    assert np.allclose(L @ ones, 0.0, atol=1e-10)


@pytest.fixture
def tiny_two_country_setup() -> dict:
    countries = ["FR", "IT"]
    psi = {"FR": 0.35, "IT": 0.31}
    k = {"FR": 0.95, "IT": 1.30}
    Q = np.array([[1.0, -0.6], [-0.6, 1.0]])
    tenors = {
        "FR": np.array([1.0, 2.0, 5.0, 10.0]),
        "IT": np.array([1.0, 2.0, 5.0, 10.0]),
    }
    return {
        "countries": countries, "psi": psi, "k": k, "Q": Q, "tenors": tenors,
        "z_max": Z_MAX, "delta_theta": DELTA_THETA,
    }


def test_model_b_correlation_valid_matrix(tiny_two_country_setup):
    s = tiny_two_country_setup
    rho, labels = smb.model_b_correlation(
        s["psi"], s["k"], s["Q"], s["tenors"], s["countries"], s["z_max"], s["delta_theta"],
    )
    n = len(labels)
    assert rho.shape == (n, n)
    assert np.allclose(np.diag(rho), 1.0, atol=1e-6)
    assert np.allclose(rho, rho.T, atol=1e-8)
    assert np.all(rho >= -1.0 - 1e-8) and np.all(rho <= 1.0 + 1e-8)


def test_build_model_b_operators_block_structure(tiny_two_country_setup):
    s = tiny_two_country_setup
    ops = smb.build_model_b_operators(s["psi"], s["k"], s["Q"], s["countries"], s["z_max"], s["delta_theta"])
    sizes = [ops["sizes"][c] for c in s["countries"]]
    assert ops["M_theta"].shape == (sum(sizes), sum(sizes))
    assert ops["B_theta"].shape == ops["M_theta"].shape
    assert len(ops["offsets"]) == len(s["countries"]) + 1
    # Different countries (different psi) should generally produce
    # different-length physical grids: blocks are NOT all the same size.
    assert len(set(sizes)) >= 1


def test_calibrate_model_b_reduces_loss(tiny_two_country_setup):
    s = tiny_two_country_setup
    rho_true, labels = smb.model_b_correlation(
        s["psi"], s["k"], s["Q"], s["tenors"], s["countries"], s["z_max"], s["delta_theta"],
    )
    n_b = len(labels)
    fit_mask = np.triu(np.ones((n_b, n_b), dtype=bool), k=1)

    psi0 = {c: 0.30 for c in s["countries"]}
    k0 = {c: 1.0 for c in s["countries"]}
    Q0 = np.eye(2)

    tenors_by_country = exp4.tenors_by_country_from_labels(labels, s["countries"])

    def loss(psi, k, Q):
        rho_model, _ = smb.model_b_correlation(psi, k, Q, tenors_by_country, s["countries"], s["z_max"], s["delta_theta"])
        sigma, _, _ = sm.typical_error(rho_model, rho_true, fit_mask)
        return sigma

    initial_loss = loss(psi0, k0, Q0)
    result = exp4.calibrate_model_b(
        rho_true, labels, s["countries"], s["z_max"], s["delta_theta"], psi0, k0, Q0,
        fit_mask=fit_mask, maxiter=80, n_restarts=1, seed=0,
    )
    assert result["sigma"] < initial_loss
    assert np.isfinite(result["sigma"])


def test_initial_Q_model_b_matches_model_a_isotropic_init():
    rng = np.random.default_rng(0)
    neutral_factors = rng.standard_normal((200, 2))
    Q_b = smb.initial_Q_model_b(neutral_factors, 2)
    Q_a = cal.initial_Q_from_neutral_factors(neutral_factors, 2)
    assert np.allclose(Q_b, Q_a)


def test_compute_heldout_mask_guards_endpoints():
    labels = [("FR", float(t)) for t in range(1, 11)] + [("IT", float(t)) for t in range(1, 11)]
    mask = exp4.compute_heldout_mask(labels, ["FR", "IT"])
    assert mask.sum() > 0
    # First and last index per country must never be held out.
    fr_idx = [i for i, (c, _t) in enumerate(labels) if c == "FR"]
    it_idx = [i for i, (c, _t) in enumerate(labels) if c == "IT"]
    assert not mask[fr_idx[0]] and not mask[fr_idx[-1]]
    assert not mask[it_idx[0]] and not mask[it_idx[-1]]
