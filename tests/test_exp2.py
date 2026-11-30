"""Unit tests for exp/exp2.py (daily calibration of Model A, Sec. IV.B).

Uses a tiny synthetic 2-country setup for speed; calls the internal helper
functions directly rather than the full `run()` pipeline.
"""
from __future__ import annotations

import numpy as np
import pytest

from data import generate_synthetic as gs
from exp import exp2
from src import calibration as cal
from src import string_model as sm


@pytest.fixture
def tiny_setup() -> dict:
    countries = ["FR", "IT"]
    bonds_per_country = {"FR": 5, "IT": 5}
    tenor_range = {"FR": (1, 30), "IT": (1, 30)}
    tenors = gs.assign_tenors(countries, bonds_per_country, tenor_range)
    Q_true = gs.true_coupling_matrix(countries, seed=7, softest_fraction=1.0 / 35.0)
    m = 20
    z_max = 2.0
    n_days = 120
    psi = {"FR": 0.35, "IT": 0.31}
    k = {"FR": 0.95, "IT": 1.30}
    changes, labels = gs.daily_panel_from_model(psi, k, Q_true, tenors, countries, m, z_max, n_days, seed=0)
    rho_emp = np.corrcoef(changes, rowvar=False)
    return {
        "countries": countries, "tenors": tenors, "m": m, "z_max": z_max,
        "changes": changes, "labels": labels, "rho_emp": rho_emp,
        "psi_true": psi, "k_true": k, "Q_true": Q_true,
    }


def test_full_fit_returns_finite_sigma(tiny_setup):
    s = tiny_setup
    psi0 = {c: 0.30 for c in s["countries"]}
    k0 = {c: 1.0 for c in s["countries"]}
    n_b = len(s["labels"])
    fit_mask = np.triu(np.ones((n_b, n_b), dtype=bool), k=1)
    result = cal.calibrate_model_a(
        s["rho_emp"], s["labels"], s["countries"], s["m"], s["z_max"], psi0, k0, s["Q_true"],
        fit_mask=fit_mask, maxiter=50, n_restarts=1, seed=0,
    )
    assert np.isfinite(result["sigma"])
    assert np.isfinite(result["bias"])


def test_full_fit_sigma_much_smaller_than_misspecified_baseline(tiny_setup):
    """The genuinely fitted model should match the empirical correlation far
    better than a badly-misspecified baseline (k fixed to 1 everywhere, no
    optimization at all)."""
    s = tiny_setup
    psi0 = {c: 0.30 for c in s["countries"]}
    k0 = {c: 1.0 for c in s["countries"]}
    n_b = len(s["labels"])
    fit_mask = np.triu(np.ones((n_b, n_b), dtype=bool), k=1)
    result = cal.calibrate_model_a(
        s["rho_emp"], s["labels"], s["countries"], s["m"], s["z_max"], psi0, k0, s["Q_true"],
        fit_mask=fit_mask, maxiter=60, n_restarts=1, seed=0,
    )
    # Misspecified baseline: k=1 for all, psi deliberately very different
    # from the true clocks, Q left at the identity (no cross-country coupling
    # structure), never optimized.
    psi_bad = {c: 2.0 for c in s["countries"]}
    k_bad = {c: 1.0 for c in s["countries"]}
    Q_bad = np.eye(len(s["countries"])) * len(s["countries"]) / len(s["countries"])
    rho_bad, _, _ = sm.model_a_correlation(psi_bad, k_bad, Q_bad, s["tenors"], s["countries"], s["m"], s["z_max"])
    sigma_bad, _, _ = sm.typical_error(rho_bad, s["rho_emp"], fit_mask)
    assert result["sigma"] < sigma_bad


def test_Q_eigenvalues_nonnegative_and_trace_matches_n_countries(tiny_setup):
    s = tiny_setup
    psi0 = {c: 0.30 for c in s["countries"]}
    k0 = {c: 1.0 for c in s["countries"]}
    n_b = len(s["labels"])
    fit_mask = np.triu(np.ones((n_b, n_b), dtype=bool), k=1)
    result = cal.calibrate_model_a(
        s["rho_emp"], s["labels"], s["countries"], s["m"], s["z_max"], psi0, k0, s["Q_true"],
        fit_mask=fit_mask, maxiter=50, n_restarts=1, seed=0,
    )
    eigvals = np.linalg.eigvalsh(result["Q"])
    assert np.all(eigvals >= -1e-8)
    assert np.sum(eigvals) == pytest.approx(len(s["countries"]), abs=1e-6)


def test_heldout_mask_never_includes_first_or_last_bond(tiny_setup):
    s = tiny_setup
    is_heldout = exp2.compute_heldout_mask(s["labels"], s["countries"])
    country_indices: dict[str, list[int]] = {c: [] for c in s["countries"]}
    for idx, (c, _t) in enumerate(s["labels"]):
        country_indices[c].append(idx)
    for c in s["countries"]:
        idxs = country_indices[c]
        assert not is_heldout[idxs[0]]
        assert not is_heldout[idxs[-1]]


def test_ridge_u_star_search_is_finite_and_does_not_crash(tiny_setup):
    s = tiny_setup
    psi, k, Q = s["psi_true"], s["k_true"], s["Q_true"]
    u_star, u_star_equal = exp2.ridge_u_star(
        psi["FR"], psi["IT"], k["FR"], k["IT"], Q, theta_cut=10.0, m=s["m"], z_max=s["z_max"],
    )
    assert np.isfinite(u_star)
    assert np.isfinite(u_star_equal)


def test_counterfactual_helpers_return_finite_sigma(tiny_setup):
    s = tiny_setup
    psi0 = {c: 0.30 for c in s["countries"]}
    k0 = {c: 1.0 for c in s["countries"]}
    n_b = len(s["labels"])
    fit_mask = np.triu(np.ones((n_b, n_b), dtype=bool), k=1)
    naive = exp2.fit_fixed_psi(
        s["rho_emp"], s["labels"], s["countries"], s["m"], s["z_max"],
        {c: 1e4 for c in s["countries"]}, k0, s["Q_true"], fit_mask,
        maxiter=40, n_restarts=1, seed=1,
    )
    common = exp2.fit_shared_psi(
        s["rho_emp"], s["labels"], s["countries"], s["m"], s["z_max"],
        0.30, k0, s["Q_true"], fit_mask, maxiter=40, n_restarts=1, seed=2,
    )
    assert np.isfinite(naive["sigma"])
    assert np.isfinite(common["sigma"])
