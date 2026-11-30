"""Model B (physical-native discretization) of the multi-country elastic
string model, Sec. III.C.1 and Appendix M.

Each country keeps its own regular physical-tenor grid (common spacing
delta_theta); countries are coupled through Galerkin transfer matrices
P_{d->c} = G_c^{-1} G_{cd} built from piecewise-linear hat functions on the
shared latent interval. Custom implementation: no finite-element or portfolio
library implements this country-specific Galerkin coupling; `scipy.linalg`
supplies the Lyapunov solver and matrix exponential reused from
`src.string_model`.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_continuous_lyapunov

from src import string_model as sm


def physical_grid(psi: float, z_max: float, delta_theta: float, min_nodes: int) -> np.ndarray:
    """Regular physical-tenor grid theta_n = n * delta_theta for country with
    clock psi, extended to span the shared latent support: the grid must
    reach theta_max = psi * (exp(z_max/psi) - 1) so that z_c(theta) covers
    [0, z_max] (data_requirements).
    """
    theta_max = sm.inverse_clock(np.array([z_max]), psi)[0]
    n_nodes = max(min_nodes, int(np.ceil(theta_max / delta_theta)) + 1)
    return np.arange(n_nodes) * delta_theta


def _hat_overlap_mass(nodes_a: np.ndarray, nodes_b: np.ndarray) -> np.ndarray:
    """Mass matrix (G_ab)_{nm} = integral of hat_n(nodes_a) * hat_m(nodes_b)
    over their shared domain.

    Under the logarithmic clock z_c(theta) = psi_c log(1+theta/psi_c), node
    spacing in z shrinks exponentially at large physical tenor, so a fixed
    global quadrature grid under-resolves the narrow hat functions there. The
    product of two piecewise-linear hats is quadratic on any sub-interval that
    contains no breakpoint of either grid, so integrating exactly on the union
    of both grids' breakpoints (three-point Simpson per sub-interval, at most
    2x2 nonzero basis pairs each) is exact at any resolution and avoids that
    under-resolution bug.
    """
    na, nb = len(nodes_a), len(nodes_b)
    G = np.zeros((na, nb))
    lo = max(nodes_a[0], nodes_b[0])
    hi = min(nodes_a[-1], nodes_b[-1])
    if hi <= lo:
        return G
    breakpoints = np.unique(np.concatenate([nodes_a, nodes_b, [lo, hi]]))
    breakpoints = breakpoints[(breakpoints >= lo) & (breakpoints <= hi)]
    for x0, x1 in zip(breakpoints[:-1], breakpoints[1:]):
        if x1 - x0 <= 0:
            continue
        xm = 0.5 * (x0 + x1)
        ia = min(max(np.searchsorted(nodes_a, xm) - 1, 0), na - 2)
        ib = min(max(np.searchsorted(nodes_b, xm) - 1, 0), nb - 2)
        za0, za1 = nodes_a[ia], nodes_a[ia + 1]
        zb0, zb1 = nodes_b[ib], nodes_b[ib + 1]
        xs = np.array([x0, xm, x1])
        # Hat values at the two endpoints of each bracketing element.
        a_left = (za1 - xs) / (za1 - za0)
        a_right = (xs - za0) / (za1 - za0)
        b_left = (zb1 - xs) / (zb1 - zb0)
        b_right = (xs - zb0) / (zb1 - zb0)
        weights = np.array([1.0, 4.0, 1.0]) * (x1 - x0) / 6.0  # Simpson weights
        for a_idx, a_vals in ((ia, a_left), (ia + 1, a_right)):
            for b_idx, b_vals in ((ib, b_left), (ib + 1, b_right)):
                G[a_idx, b_idx] += np.sum(weights * a_vals * b_vals)
    return G


def _stiffness_matrix(nodes: np.ndarray) -> np.ndarray:
    """Stiffness matrix L_c with (L_c)_{nm} = integral of hat'_n * hat'_m dz
    for piecewise-linear hat functions on a (possibly non-uniform) node grid
    in latent coordinate z: the nodes passed here are z_c(theta_n), whose
    spacing shrinks with theta under the logarithmic clock, so the closed-form
    1D FEM stiffness matrix must use the local interval length h_n =
    z_{n+1}-z_n rather than a single global spacing. Interior node n has
    diagonal 1/h_{n-1} + 1/h_n and off-diagonal -1/h_n; boundary nodes have
    1/h_0 and 1/h_{-1}.
    """
    n = len(nodes)
    h = np.diff(nodes)
    L = np.zeros((n, n))
    idx = np.arange(n - 1)
    L[idx, idx + 1] = -1.0 / h
    L[idx + 1, idx] = -1.0 / h
    diag = np.zeros(n)
    diag[:-1] += 1.0 / h
    diag[1:] += 1.0 / h
    L[np.arange(n), np.arange(n)] = diag
    return L


def build_model_b_operators(
    psi_by_country: dict[str, float],
    countries: list[str],
    z_max: float,
    delta_theta: float,
    min_nodes: int,
) -> dict:
    """Builds, per country, the physical grid and latent-node positions, the
    mass matrices G_cd (including self-mass G_cc), stiffness L_c, and the
    Galerkin transfer matrices P_{d->c} = G_c^{-1} G_{cd} (Appendix M.1).
    """
    grids = {c: physical_grid(psi_by_country[c], z_max, delta_theta, min_nodes) for c in countries}
    z_nodes = {c: sm.country_clock(grids[c], psi_by_country[c]) for c in countries}
    G = {}
    for c in countries:
        for d in countries:
            G[(c, d)] = _hat_overlap_mass(z_nodes[c], z_nodes[d])
    L = {c: _stiffness_matrix(z_nodes[c]) for c in countries}
    P = {}
    for c in countries:
        Gc_inv = np.linalg.pinv(G[(c, c)])
        for d in countries:
            P[(c, d)] = Gc_inv @ G[(c, d)]
    sizes = {c: len(grids[c]) for c in countries}
    return {"grids": grids, "z_nodes": z_nodes, "G": G, "L": L, "P": P, "sizes": sizes}


def drift_matrix_b(
    Q: np.ndarray, K: np.ndarray, countries: list[str], operators: dict
) -> np.ndarray:
    """(M_theta)_{cd} = Q_cd * P_{d->c} + delta_cd * k_c * G_c^{-1} L_c
    (Appendix M.1), assembled into one block matrix over the physical grids.
    """
    sizes = operators["sizes"]
    offsets = np.cumsum([0] + [sizes[c] for c in countries])
    n_total = offsets[-1]
    M = np.zeros((n_total, n_total))
    G, L, P = operators["G"], operators["L"], operators["P"]
    for ci, c in enumerate(countries):
        rs, re = offsets[ci], offsets[ci + 1]
        Gc_inv = np.linalg.pinv(G[(c, c)])
        for di, d in enumerate(countries):
            cs, ce = offsets[di], offsets[di + 1]
            block = Q[ci, di] * P[(c, d)]
            if c == d:
                block = block + K[ci, ci] * (Gc_inv @ L[c])
            M[rs:re, cs:ce] = block
    return M, offsets


def build_source_loading_b(countries: list[str], operators: dict) -> np.ndarray:
    """J_theta = blockdiag(J_nat, ..., J_nat), J_nat = diag(2, 1, ..., 1) per
    country's physical grid (Appendix M.1 source convention)."""
    sizes = operators["sizes"]
    blocks = []
    for c in countries:
        n = sizes[c]
        j = np.ones(n)
        j[0] = 2.0
        blocks.append(np.diag(j))
    total = sum(sizes[c] for c in countries)
    J = np.zeros((total, total))
    offsets = np.cumsum([0] + [sizes[c] for c in countries])
    for i, c in enumerate(countries):
        J[offsets[i]:offsets[i + 1], offsets[i]:offsets[i + 1]] = blocks[i]
    return J


def observation_matrix_b(
    tenors_by_country: dict[str, np.ndarray],
    countries: list[str],
    operators: dict,
) -> tuple[np.ndarray, list[tuple[str, float]]]:
    """Observation operator O_B: direct selection (nearest-node linear
    interpolation) of the quoted bond tenors from each country's own physical
    grid (methodology step 3)."""
    sizes = operators["sizes"]
    offsets = np.cumsum([0] + [sizes[c] for c in countries])
    total = offsets[-1]
    rows, labels = [], []
    for ci, c in enumerate(countries):
        grid = operators["grids"][c]
        for theta in tenors_by_country[c]:
            row = np.zeros(total)
            pos = np.searchsorted(grid, theta) - 1
            pos = np.clip(pos, 0, len(grid) - 2)
            t0, t1 = grid[pos], grid[pos + 1]
            w1 = 0.0 if t1 == t0 else (theta - t0) / (t1 - t0)
            row[offsets[ci] + pos] = 1.0 - w1
            row[offsets[ci] + pos + 1] = w1
            rows.append(row)
            labels.append((c, float(theta)))
    return np.array(rows), labels


def model_b_correlation(
    psi_by_country: dict[str, float],
    k_by_country: dict[str, float],
    Q: np.ndarray,
    tenors_by_country: dict[str, np.ndarray],
    countries: list[str],
    z_max: float,
    delta_theta: float,
    min_nodes: int,
    dt: float = 1.0,
    tau: float = 1.0,
) -> tuple[np.ndarray, list[tuple[str, float]], np.ndarray]:
    """Full Model B pipeline analogous to `string_model.model_a_correlation`."""
    operators = build_model_b_operators(psi_by_country, countries, z_max, delta_theta, min_nodes)
    K = sm.build_K(k_by_country, countries)
    M, _ = drift_matrix_b(Q, K, countries, operators)
    J = build_source_loading_b(countries, operators)
    B = J @ J.T
    C_field, X = sm.field_covariance(M, B, dt, tau)
    O, labels = observation_matrix_b(tenors_by_country, countries, operators)
    C_obs = O @ C_field @ O.T
    rho = sm.to_correlation(C_obs)
    return rho, labels, C_obs
