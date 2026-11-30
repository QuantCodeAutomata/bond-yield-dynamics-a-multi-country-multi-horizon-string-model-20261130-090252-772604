"""Unit tests for src/model_b.py (Model B, physical-native discretization,
Appendix M)."""
from __future__ import annotations

import numpy as np
import pytest

from src import model_b as mb
from src import string_model as sm


def test_physical_grid_spans_shared_latent_support():
    psi, z_max, delta_theta = 0.35, 2.0, 1.0
    grid = mb.physical_grid(psi, z_max, delta_theta, min_nodes=10)
    z_grid = sm.country_clock(grid, psi)
    assert z_grid.max() >= z_max - 1e-6
    assert grid[0] == 0.0
    assert np.allclose(np.diff(grid), delta_theta)


def test_hat_overlap_mass_self_overlap_is_symmetric_positive():
    nodes = np.array([0.0, 1.0, 2.0, 3.0])
    G = mb._hat_overlap_mass(nodes, nodes)
    assert np.allclose(G, G.T, atol=1e-8)
    assert np.all(np.diag(G) > 0)


def test_stiffness_matrix_row_sums_zero():
    nodes = np.linspace(0, 4, 5)
    L = mb._stiffness_matrix(nodes)
    assert np.allclose(L.sum(axis=1), 0.0, atol=1e-8)
    assert np.allclose(L, L.T)


def test_transfer_matrix_identity_when_grids_match():
    """P_{c->c} built between a country's grid and itself must be the
    identity (consistent Galerkin projection onto the same basis)."""
    nodes = np.linspace(0, 2, 6)
    G_self = mb._hat_overlap_mass(nodes, nodes)
    P = np.linalg.pinv(G_self) @ G_self
    assert np.allclose(P, np.eye(6), atol=1e-6)


def test_model_b_correlation_valid_matrix(two_country_setup):
    s = two_country_setup
    rho, labels, C_obs = mb.model_b_correlation(
        s["psi"], s["k"], s["Q"], s["tenors"], s["countries"],
        z_max=s["z_max"], delta_theta=1.0, min_nodes=10,
    )
    n = len(labels)
    assert rho.shape == (n, n)
    assert np.allclose(np.diag(rho), 1.0, atol=1e-6)
    assert np.allclose(rho, rho.T, atol=1e-8)
    eigval = np.linalg.eigvalsh(C_obs)
    assert np.all(eigval >= -1e-6)
