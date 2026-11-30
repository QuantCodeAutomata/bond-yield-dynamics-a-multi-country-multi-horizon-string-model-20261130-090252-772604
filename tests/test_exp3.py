"""Unit tests for src/epps.py and exp/exp3.py (intraday calibration, Epps
effect, microstructure noise, Sec. V / Appendix L).

Uses a tiny 3-country synthetic configuration throughout to keep runtime and
memory small; see `tiny_setup` below.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import solve_continuous_lyapunov

from src import epps
from src import string_model as sm


@pytest.fixture
def tiny_setup() -> dict:
    countries = ["FR", "IT", "DE"]
    psi = {"FR": 0.35, "IT": 0.31, "DE": 0.36}
    k = {"FR": 0.95, "IT": 1.30, "DE": 0.90}
    Q = np.array([
        [1.1, -0.4, -0.2],
        [-0.4, 1.0, -0.3],
        [-0.2, -0.3, 0.9],
    ])
    tenors = {
        "FR": np.array([1.0, 5.0, 10.0, 20.0]),
        "IT": np.array([1.0, 5.0, 10.0, 20.0]),
        "DE": np.array([1.0, 5.0, 10.0, 20.0]),
    }
    return {
        "countries": countries, "psi": psi, "k": k, "Q": Q, "tenors": tenors,
        "m": 16, "z_max": 2.0, "tau": 100.0, "n_seconds": 300, "dt_sim": 1.0,
        "horizons": [1, 5, 30, 100],
    }


def _n_bonds(tenors: dict) -> int:
    return sum(len(t) for t in tenors.values())


# ---------------------------------------------------------------------------
# (a) simulate_intraday_path: shape, finiteness, non-constant
# ---------------------------------------------------------------------------
def test_simulate_intraday_path_shape_and_finite(tiny_setup):
    s = tiny_setup
    n_bonds = _n_bonds(s["tenors"])
    eps = np.full(n_bonds, 1e-4)
    yields, labels = epps.simulate_intraday_path(
        s["psi"], s["k"], s["Q"], s["tau"], eps, s["tenors"], s["countries"], s["m"], s["z_max"],
        s["n_seconds"], s["dt_sim"], seed=0,
    )
    n_steps = int(round(s["n_seconds"] / s["dt_sim"]))
    assert yields.shape == (n_steps + 1, n_bonds)
    assert len(labels) == n_bonds
    assert np.all(np.isfinite(yields))
    assert np.std(yields) > 0.0
    # every bond's path should itself be non-constant
    assert np.all(yields.std(axis=0) > 0.0)


# ---------------------------------------------------------------------------
# (b) stationary field variance sanity check (most safety-critical test)
# ---------------------------------------------------------------------------
def test_simulate_intraday_path_matches_stationary_lyapunov_variance(tiny_setup):
    s = tiny_setup
    n_bonds = _n_bonds(s["tenors"])
    eps = np.full(n_bonds, 1e-5)  # small relative to the field signal
    n_seconds_long = 60_000  # long path for a stable empirical variance estimate
    yields, labels = epps.simulate_intraday_path(
        s["psi"], s["k"], s["Q"], s["tau"], eps, s["tenors"], s["countries"], s["m"], s["z_max"],
        n_seconds_long, s["dt_sim"], seed=1,
    )
    # discard a short burn-in (simulation already starts at stationarity, but
    # this guards against any residual transient)
    burn_in = 200
    emp_var = yields[burn_in:].var(axis=0)

    z_grid, dz = sm.build_latent_grid(s["m"], s["z_max"])
    L_grid = sm.neumann_laplacian(s["m"], dz)
    K = sm.build_K(s["k"], s["countries"])
    M = sm.drift_matrix(s["Q"], K, L_grid)
    J = sm.build_source_loading(len(s["countries"]), s["m"])
    B = J @ J.T
    O, _ = sm.observation_matrix(s["psi"], s["tenors"], s["countries"], z_grid)
    Y = solve_continuous_lyapunov(M / s["tau"], B / s["tau"] ** 2)
    X_obs_diag = np.einsum("bi,ij,bj->b", O, Y, O)
    analytic_var = X_obs_diag + eps  # field variance + observation-noise variance

    rel_err = np.abs(emp_var - analytic_var) / analytic_var
    assert np.all(rel_err < 0.5), f"relative errors too large: {rel_err}"


# ---------------------------------------------------------------------------
# (c) epps_correlation_curve: the Epps effect (correlation rises with horizon)
# ---------------------------------------------------------------------------
def test_epps_correlation_curve_increases_with_horizon(tiny_setup):
    s = tiny_setup
    n_bonds = _n_bonds(s["tenors"])
    eps = np.full(n_bonds, 5e-4)  # noise large enough to matter at short horizons
    yields, labels = epps.simulate_intraday_path(
        s["psi"], s["k"], s["Q"], s["tau"], eps, s["tenors"], s["countries"], s["m"], s["z_max"],
        s["n_seconds"] * 40, s["dt_sim"], seed=2,
    )
    curves = epps.epps_correlation_curve(yields, labels, s["horizons"], s["dt_sim"])
    within = curves["within_curve"]
    assert within["horizons_seconds"] == [float(h) for h in s["horizons"]]
    medians = within["median"]
    assert medians[-1] > medians[0] - 1e-9
    assert np.all(np.diff(medians) > -1e-6)


def test_pair_groups_partition_complete(tiny_setup):
    s = tiny_setup
    labels = [(c, t) for c in s["countries"] for t in s["tenors"][c]]
    groups = epps.pair_groups(labels)
    n = len(labels)
    total = sum(len(v) for v in groups.values())
    assert total == n * (n - 1) // 2


# ---------------------------------------------------------------------------
# (d) noise_augmented_correlation: horizon dependence + cross-check vs sm
# ---------------------------------------------------------------------------
def test_noise_augmented_correlation_varies_with_horizon_and_matches_model_a(tiny_setup):
    s = tiny_setup
    n_bonds = _n_bonds(s["tenors"])
    eps = np.full(n_bonds, 1e-4)
    model_curves = epps.noise_augmented_correlation(
        s["psi"], s["k"], s["Q"], s["tau"], eps, s["tenors"], s["countries"], s["m"], s["z_max"],
        [1.0, 100.0],
    )
    rho_1, labels_1 = model_curves[1.0]
    rho_100, _ = model_curves[100.0]
    assert not np.allclose(rho_1, rho_100)

    rho_ref, labels_ref, _ = sm.model_a_correlation(
        s["psi"], s["k"], s["Q"], s["tenors"], s["countries"], s["m"], s["z_max"],
        dt=1.0, tau=s["tau"], noise_eps=eps,
    )
    assert labels_1 == labels_ref
    assert np.allclose(rho_1, rho_ref, atol=1e-8)


# ---------------------------------------------------------------------------
# (e) crossover_times: positive, finite
# ---------------------------------------------------------------------------
def test_crossover_times_positive_and_finite(tiny_setup):
    s = tiny_setup
    n_bonds = _n_bonds(s["tenors"])
    eps = np.full(n_bonds, 1e-4)
    X_obs_diag, labels = epps.observed_field_variance_diag(
        s["psi"], s["k"], s["Q"], s["tenors"], s["countries"], s["m"], s["z_max"],
    )
    tau_star = epps.crossover_times(s["tau"], eps, X_obs_diag)
    assert tau_star.shape == (n_bonds,)
    assert np.all(np.isfinite(tau_star))
    assert np.all(tau_star > 0)


# ---------------------------------------------------------------------------
# calibrate_epps: smoke test that the joint optimizer runs end-to-end and
# reduces the loss relative to the (deliberately mis-specified) starting
# point, on a tiny system with a small iteration budget.
# ---------------------------------------------------------------------------
def test_calibrate_epps_runs_and_improves_loss(tiny_setup):
    s = tiny_setup
    n_bonds = _n_bonds(s["tenors"])
    eps_true = np.full(n_bonds, 2e-4)
    yields, labels = epps.simulate_intraday_path(
        s["psi"], s["k"], s["Q"], s["tau"], eps_true, s["tenors"], s["countries"], s["m"], s["z_max"],
        s["n_seconds"] * 10, s["dt_sim"], seed=3,
    )
    rho_emp_by_horizon = epps.full_correlation_by_horizon(yields, s["horizons"], s["dt_sim"])

    psi0 = {c: 0.30 for c in s["countries"]}
    k0 = {c: 1.0 for c in s["countries"]}
    Q0 = np.eye(len(s["countries"]))
    tau0 = 20.0
    eps0 = np.full(n_bonds, 1e-6)

    start_loss = epps.joint_calibration_loss(
        epps._pack_joint_params(psi0, k0, Q0, s["countries"], tau0, eps0),
        s["countries"], s["tenors"], s["m"], s["z_max"], rho_emp_by_horizon, n_bonds,
    )
    result = epps.calibrate_epps(
        rho_emp_by_horizon, labels, s["countries"], s["m"], s["z_max"],
        psi0, k0, Q0, tau0, eps0, maxiter=60, n_restarts=1, seed=0,
    )
    assert result["tau_seconds"] > 0
    assert np.all(result["eps"] >= 0)
    assert result["fisher_mse"] <= start_loss + 1e-9
