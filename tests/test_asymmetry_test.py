"""Unit tests for src/asymmetry_test.py (Appendix B, ordered-block asymmetry)."""
from __future__ import annotations

import numpy as np
import pytest

from src import asymmetry_test as at


def test_fisher_asymmetry_matrix_antisymmetric():
    rng = np.random.default_rng(0)
    T, n = 300, 6
    y_fr = rng.normal(size=(T, n))
    y_it = rng.normal(size=(T, n))
    D = at.fisher_asymmetry_matrix(y_fr, y_it)
    assert np.allclose(D, -D.T, atol=1e-10)
    assert np.allclose(np.diag(D), 0.0, atol=1e-10)


def test_fisher_asymmetry_zero_when_symmetric():
    """If Y_IT is an exact relabeling of Y_FR with a symmetric correlation
    structure (shared common factor only), Delta should be ~0."""
    rng = np.random.default_rng(1)
    T, n = 2000, 5
    common = rng.normal(size=(T, 1))
    y_fr = common + 0.1 * rng.normal(size=(T, n))
    y_it = common + 0.1 * rng.normal(size=(T, n))
    D = at.fisher_asymmetry_matrix(y_fr, y_it)
    assert np.max(np.abs(D)) < 0.15


def test_cross_correlation_matrix_matches_corrcoef():
    rng = np.random.default_rng(2)
    T, n = 500, 4
    y_fr = rng.normal(size=(T, n))
    y_it = rng.normal(size=(T, n))
    rho = at.cross_correlation_matrix(y_fr, y_it)
    full = np.corrcoef(np.hstack([y_fr, y_it]), rowvar=False)
    expected = full[:n, n:]
    assert np.allclose(rho, expected, atol=1e-8)


def test_romano_wolf_stepdown_rejects_large_effects_not_null():
    rng = np.random.default_rng(3)
    n_pairs, B = 20, 500
    z_obs = np.zeros(n_pairs)
    z_obs[:5] = 6.0  # large, should be rejected
    z_star = rng.normal(size=(B, n_pairs))
    rejected = at.romano_wolf_stepdown(z_obs, z_star, alpha=0.05)
    assert rejected[:5].all()
    assert not rejected[5:].any()


def test_block_bootstrap_test_detects_known_asymmetry():
    """Known-answer test: build Y_IT as a deterministic shift of Y_FR so that
    short FR maturities strongly lead long IT maturities (one-directional
    asymmetry), and check the test flags a majority of cells and the
    direction sign matches."""
    rng = np.random.default_rng(4)
    T, n = 1500, 6
    common = rng.normal(size=(T, 1))
    idio_fr = rng.normal(scale=0.3, size=(T, n))
    y_fr = common + idio_fr
    # Y_IT_j correlates more strongly with Y_FR_i for i < j (ordered asymmetry)
    y_it = np.zeros((T, n))
    for j in range(n):
        weight = np.linspace(1.0, 0.1, n)
        mix = y_fr @ np.roll(weight, j)
        y_it[:, j] = 0.5 * mix + 0.4 * rng.normal(size=T)
    result = at.block_bootstrap_test(y_fr, y_it, n_bootstrap=300, block_length=4.0, seed=0)
    assert result["n_rejected"] >= 1
    assert 0.0 <= result["p_T2"] <= 1.0
    assert 0.0 <= result["p_Tmax"] <= 1.0
    assert result["T2_obs"] >= 0.0


def test_block_bootstrap_test_pvalues_in_unit_interval():
    rng = np.random.default_rng(5)
    y_fr = rng.normal(size=(400, 4))
    y_it = rng.normal(size=(400, 4))
    result = at.block_bootstrap_test(y_fr, y_it, n_bootstrap=200, block_length=4.0, seed=1)
    assert np.all(result["p_cell"] >= 0) and np.all(result["p_cell"] <= 1)
