"""Unit tests for src/epps.py (intraday Epps-effect machinery, Sec. V, App. L)."""
from __future__ import annotations

import numpy as np
import pytest

from src import epps


def test_multi_horizon_correlation_increases_with_horizon(two_country_setup):
    """Epps effect: with added microstructure noise, correlation between
    bonds should (weakly) increase as the sampling horizon grows, because
    the fixed noise variance 2D*dt*eps is a smaller share of the total
    variance at longer horizons."""
    s = two_country_setup
    n_bonds = sum(len(t) for t in s["tenors"].values())
    eps = np.full(n_bonds, 1e-3)
    horizons = np.array([0.01, 0.1, 1.0, 10.0])
    curves, labels = epps.multi_horizon_field_covariance(
        s["psi"], s["k"], s["Q"], s["tenors"], s["countries"], s["m"], s["z_max"],
        horizons, tau=1.0, eps_by_bond=eps,
    )
    off_diag = [curves[h][0, 1] for h in horizons]
    assert off_diag[-1] > off_diag[0] - 1e-9
    assert off_diag == sorted(off_diag) or np.all(np.diff(off_diag) > -1e-6)


def test_multi_horizon_field_covariance_valid_correlation(two_country_setup):
    s = two_country_setup
    n_bonds = sum(len(t) for t in s["tenors"].values())
    curves, labels = epps.multi_horizon_field_covariance(
        s["psi"], s["k"], s["Q"], s["tenors"], s["countries"], s["m"], s["z_max"],
        np.array([1.0, 5.0]), tau=1.0, eps_by_bond=np.zeros(n_bonds),
    )
    for rho in curves.values():
        assert np.allclose(np.diag(rho), 1.0, atol=1e-6)
        assert np.all(rho <= 1.0 + 1e-6) and np.all(rho >= -1.0 - 1e-6)


def test_crossover_times_positive(two_country_setup):
    s = two_country_setup
    n_bonds = sum(len(t) for t in s["tenors"].values())
    eps = np.full(n_bonds, 1e-3)
    labels = [(c, t) for c in s["countries"] for t in s["tenors"][c]]
    tau_star = epps.crossover_times(
        s["psi"], s["k"], s["Q"], s["tenors"], s["countries"], s["m"], s["z_max"],
        tau=10.0, eps_by_bond=eps, labels=labels,
    )
    assert np.all(tau_star > 0)
    assert tau_star.shape == (n_bonds,)


def test_pair_groups_partition_complete():
    labels = [("FR", 1.0), ("FR", 2.0), ("IT", 1.0), ("IT", 2.0)]
    groups = epps.pair_groups(labels)
    total = sum(len(v) for v in groups.values())
    n = len(labels)
    assert total == n * (n - 1) // 2
    assert groups["within_curve"] == [(0, 1), (2, 3)]
    assert groups["same_tenor_cross"] == [(0, 2), (1, 3)]
    assert groups["cross_tenor_cross"] == [(0, 3), (1, 2)]


def test_fisher_mse_zero_for_identical_curves():
    rho = np.array([[1.0, 0.5], [0.5, 1.0]])
    model_curves = {1.0: rho}
    emp_curves = {1: rho}
    mse = epps.fisher_mse(model_curves, emp_curves)
    assert mse == pytest.approx(0.0, abs=1e-10)


def test_spectrally_adjusted_Q_pins_softest_mode():
    Q = np.diag([0.5, 1.0, 1.5])
    Q_tilde = epps.spectrally_adjusted_Q(Q, s=2.0)
    eigval = np.sort(np.linalg.eigvalsh(Q_tilde))
    assert eigval[0] == pytest.approx(1.0, rel=1e-6)
