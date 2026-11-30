"""Unit tests for src/string_model.py (Model A, latent-native)."""
from __future__ import annotations

import numpy as np
import pytest

from src import string_model as sm


def test_country_clock_inverse_roundtrip():
    psi = 0.35
    theta = np.array([1.0, 5.0, 10.0, 46.0])
    z = sm.country_clock(theta, psi)
    theta_back = sm.inverse_clock(z, psi)
    assert np.allclose(theta, theta_back, atol=1e-8)


def test_country_clock_monotone_increasing():
    psi = 0.33
    theta = np.linspace(0.1, 90, 50)
    z = sm.country_clock(theta, psi)
    assert np.all(np.diff(z) > 0)


def test_neumann_laplacian_rows_boundary_vs_interior():
    L = sm.neumann_laplacian(6, dz=0.5)
    assert L.shape == (6, 6)
    # Row sums are zero: Neumann (reflecting) boundary conditions conserve
    # mass of a constant field.
    assert np.allclose(L.sum(axis=1), 0.0, atol=1e-10)
    assert L[0, 0] == pytest.approx(2.0 / 0.25)
    assert L[0, 1] == pytest.approx(-2.0 / 0.25)


def test_laplacian_self_adjoint_and_psd_in_weighted_sense():
    """Eq. (28)'s ghost-node Neumann Laplacian (boundary diagonal 2, not 1) is
    self-adjoint w.r.t. the lumped-mass inner product with half weight at the
    two boundary nodes (the same weights used for the source loading J and
    G_lump in the methodology), not w.r.t. the plain Euclidean inner product:
    G_lump @ L must be symmetric, and L must annihilate the constant vector
    (pure Neumann conservation, zero eigenvalue for the uniform mode)."""
    m = 10
    L = sm.neumann_laplacian(m, dz=0.2)
    weights = np.ones(m)
    weights[0] = weights[-1] = 0.5
    G_lump = np.diag(weights)
    weighted = G_lump @ L
    assert np.allclose(weighted, weighted.T)
    eigval = np.linalg.eigvalsh(weighted)
    assert np.all(eigval >= -1e-8)
    assert np.allclose(L @ np.ones(m), 0.0, atol=1e-10)


def test_cholesky_to_Q_trace_constraint():
    n = 4
    rng = np.random.default_rng(0)
    params = rng.normal(size=n * (n + 1) // 2)
    Q = sm.cholesky_to_Q(params, n)
    assert Q.shape == (n, n)
    assert np.trace(Q) == pytest.approx(n, rel=1e-8)
    assert np.allclose(Q, Q.T)
    eigval = np.linalg.eigvalsh(Q)
    assert np.all(eigval > 0)  # positive-definite coupling


def test_q_cholesky_roundtrip():
    n = 3
    rng = np.random.default_rng(1)
    L = np.tril(rng.normal(size=(n, n)))
    L[np.diag_indices(n)] = np.abs(np.diag(L)) + 0.1
    Q = L @ L.T
    Q *= n / np.trace(Q)
    params = sm.q_to_cholesky_params(Q)
    Q_back = sm.cholesky_to_Q(params, n)
    assert np.allclose(Q, Q_back, atol=1e-8)


def test_model_a_correlation_is_valid_correlation_matrix(two_country_setup):
    s = two_country_setup
    rho, labels, C_obs = sm.model_a_correlation(
        s["psi"], s["k"], s["Q"], s["tenors"], s["countries"], s["m"], s["z_max"]
    )
    n = len(labels)
    assert rho.shape == (n, n)
    assert np.allclose(np.diag(rho), 1.0, atol=1e-8)
    assert np.allclose(rho, rho.T, atol=1e-8)
    assert np.all(rho <= 1.0 + 1e-8) and np.all(rho >= -1.0 - 1e-8)
    eigval = np.linalg.eigvalsh(C_obs)
    assert np.all(eigval >= -1e-6)  # covariance must be positive semi-definite


def test_model_a_correlation_decreasing_with_maturity_distance(two_country_setup):
    """Within one country's own curve, adjacent-maturity correlations should
    exceed far-maturity correlations (a smooth latent field is locally
    coherent), a basic sanity check of the discretized operator."""
    s = two_country_setup
    rho, labels, _ = sm.model_a_correlation(
        s["psi"], s["k"], s["Q"], s["tenors"], s["countries"], s["m"], s["z_max"]
    )
    fr_idx = [i for i, (c, _) in enumerate(labels) if c == "FR"]
    rho_fr = rho[np.ix_(fr_idx, fr_idx)]
    assert rho_fr[0, 1] > rho_fr[0, -1]


def test_typical_error_zero_for_identical_matrices():
    rho = np.eye(5) + 0.3 * (np.ones((5, 5)) - np.eye(5))
    mask = np.triu(np.ones((5, 5), dtype=bool), k=1)
    sigma, E, bias = sm.typical_error(rho, rho, mask)
    assert sigma == pytest.approx(0.0, abs=1e-12)
    assert bias == pytest.approx(0.0, abs=1e-12)


def test_window_function_limit_small_dt(two_country_setup):
    """As dt -> 0, a second-order Taylor expansion of e^{-dt M/tau} in
    Phi_{dt,tau}(M) = dt M^{-1} + tau M^{-2}[e^{-dt M/tau} - I] cancels the
    O(dt) term exactly (dt M^{-1} - dt M^{-1}) and leaves Phi -> (dt^2/(2 tau))
    I + O(dt^3), independently of M. This is a known-answer check of the
    Lyapunov/expm machinery, not dt * I as a naive first-order guess would
    suggest."""
    s = two_country_setup
    z_grid, dz = sm.build_latent_grid(s["m"], s["z_max"])
    L_grid = sm.neumann_laplacian(s["m"], dz)
    K = sm.build_K(s["k"], s["countries"])
    M = sm.drift_matrix(s["Q"], K, L_grid)
    dt_small = 1e-6
    tau = 1.0
    Phi = sm.window_function(M, dt_small, tau=tau)
    # Next-order term -dt^3 M / (6 tau^2) is O(dt) relative to the leading
    # dt^2/(2 tau) I term (since ||M|| ~ 1/dz^2 is O(10^3) here), so a
    # relative tolerance of a few times dt is needed, not machine precision.
    expected = (dt_small**2 / (2 * tau)) * np.eye(M.shape[0])
    assert np.allclose(Phi, expected, atol=1e-15, rtol=1e-2)
