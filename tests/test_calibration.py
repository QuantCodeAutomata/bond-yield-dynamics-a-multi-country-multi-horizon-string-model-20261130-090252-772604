"""Unit tests for src/calibration.py: Model A calibration recipe (Sec. IV.B)."""
from __future__ import annotations

import numpy as np
import pytest

from src import calibration as cal
from src import string_model as sm


def test_pack_unpack_params_roundtrip(two_country_setup):
    s = two_country_setup
    x = cal.pack_params(s["psi"], s["k"], s["Q"], s["countries"])
    psi_b, k_b, Q_b = cal.unpack_params(x, s["countries"])
    for c in s["countries"]:
        assert psi_b[c] == pytest.approx(s["psi"][c], rel=1e-6)
        assert k_b[c] == pytest.approx(s["k"][c], rel=1e-6)
    assert np.allclose(Q_b, s["Q"], atol=1e-8)


def test_neutral_factor_proxy_shape(two_country_setup):
    s = two_country_setup
    rng = np.random.default_rng(0)
    T = 200
    yc = {c: rng.normal(scale=0.05, size=(T, len(s["tenors"][c]))) for c in s["countries"]}
    z_obs = [sm.country_clock(s["tenors"][c], s["psi"][c]) for c in s["countries"]]
    z_lo = min(z.min() for z in z_obs)
    z_hi = max(z.max() for z in z_obs)
    factors = cal.neutral_factor_proxy(yc, s["tenors"], s["psi"], s["countries"], (z_lo, z_hi))
    assert factors.shape == (T, len(s["countries"]))
    assert np.all(np.isfinite(factors))


def test_initial_Q_from_neutral_factors_trace(two_country_setup):
    s = two_country_setup
    rng = np.random.default_rng(1)
    factors = rng.normal(size=(500, len(s["countries"])))
    Q = cal.initial_Q_from_neutral_factors(factors, len(s["countries"]))
    assert np.trace(Q) == pytest.approx(len(s["countries"]))
    assert np.allclose(Q, Q.T, atol=1e-8)


def test_calibrate_model_a_recovers_known_parameters(two_country_setup):
    """Known-answer test: generate rho_emp from a known (psi, k, Q), then
    check the optimizer started at a perturbed point reduces Sigma to near
    zero (parameter recovery), verifying the loss and optimizer wiring."""
    s = two_country_setup
    rho_true, labels, _ = sm.model_a_correlation(
        s["psi"], s["k"], s["Q"], s["tenors"], s["countries"], s["m"], s["z_max"]
    )
    psi0 = {c: v * 1.1 for c, v in s["psi"].items()}
    k0 = {c: v * 0.9 for c, v in s["k"].items()}
    Q0 = s["Q"] + 0.05 * np.array([[0.0, 1.0], [1.0, 0.0]])  # small perturbation of the true Q
    Q0 = Q0 * len(s["countries"]) / np.trace(Q0)
    result = cal.calibrate_model_a(
        rho_true, labels, s["countries"], s["m"], s["z_max"], psi0, k0, Q0,
        maxiter=400, n_restarts=2, seed=0,
    )
    assert result["sigma"] < 0.02  # near-perfect recovery from a near-true start


def test_calibrate_model_a_sigma_nonnegative(two_country_setup):
    s = two_country_setup
    rng = np.random.default_rng(2)
    n = len(s["tenors"]["FR"]) * 2
    rho_emp = np.eye(n) + 0.1 * rng.normal(size=(n, n))
    rho_emp = 0.5 * (rho_emp + rho_emp.T)
    np.fill_diagonal(rho_emp, 1.0)
    labels = [(c, t) for c in s["countries"] for t in s["tenors"][c]]
    result = cal.calibrate_model_a(
        rho_emp, labels, s["countries"], s["m"], s["z_max"], s["psi"], s["k"], s["Q"],
        maxiter=50, n_restarts=1,
    )
    assert result["sigma"] >= 0.0
