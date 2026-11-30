"""Unit tests for data/generate_synthetic.py (synthetic ground-truth paths)."""
from __future__ import annotations

import numpy as np
import pytest

from data import generate_synthetic as gs
from src import string_model as sm


def test_assign_tenors_counts_and_range():
    countries = ["FR", "IT"]
    counts = {"FR": 5, "IT": 4}
    rng = {"FR": (1, 46), "IT": (1, 46)}
    tenors = gs.assign_tenors(countries, counts, rng)
    assert len(tenors["FR"]) == 5
    assert len(tenors["IT"]) == 4
    for c in countries:
        assert tenors[c].min() >= 1
        assert tenors[c].max() <= 46


def test_daily_panel_from_model_covariance_matches_target(two_country_setup):
    """Known-answer test: the sample covariance of many iid draws from
    `daily_panel_from_model` should converge to the model's analytical
    C_obs (Sec. III.C.1)."""
    s = two_country_setup
    changes, labels = gs.daily_panel_from_model(
        s["psi"], s["k"], s["Q"], s["tenors"], s["countries"], s["m"], s["z_max"],
        n_days=20000, seed=0,
    )
    _, _, C_obs = sm.model_a_correlation(
        s["psi"], s["k"], s["Q"], s["tenors"], s["countries"], s["m"], s["z_max"]
    )
    sample_cov = np.cov(changes, rowvar=False)
    rel_err = np.max(np.abs(sample_cov - C_obs)) / np.max(np.abs(C_obs))
    assert rel_err < 0.1


def test_simulate_intraday_path_shape_and_finite(two_country_setup):
    s = two_country_setup
    n_bonds = sum(len(t) for t in s["tenors"].values())
    eps = np.full(n_bonds, 1e-4)
    path, labels = gs.simulate_intraday_path(
        s["psi"], s["k"], s["Q"], tau_seconds=50.0, eps_by_bond=eps,
        tenors_by_country=s["tenors"], countries=s["countries"], m=s["m"], z_max=s["z_max"],
        n_seconds=200, seed=0,
    )
    assert path.shape == (201, n_bonds)
    assert np.all(np.isfinite(path))
    assert len(labels) == n_bonds


def test_simulate_intraday_path_variance_grows_with_horizon(two_country_setup):
    """A diffusive/mean-reverting field integrated over longer horizons
    should have non-decreasing increment variance at short lags (sanity
    check before fitting the Epps curve in exp_3)."""
    s = two_country_setup
    n_bonds = sum(len(t) for t in s["tenors"].values())
    eps = np.zeros(n_bonds)
    path, _ = gs.simulate_intraday_path(
        s["psi"], s["k"], s["Q"], tau_seconds=50.0, eps_by_bond=eps,
        tenors_by_country=s["tenors"], countries=s["countries"], m=s["m"], z_max=s["z_max"],
        n_seconds=3000, seed=1,
    )
    var_1s = np.var(np.diff(path[:, 0]))
    var_10s = np.var(path[10::10, 0] - path[:-10:10, 0])
    assert var_10s > var_1s
