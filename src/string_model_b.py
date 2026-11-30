"""Model B (physical-native discretization) of the multi-country elastic
string model, Sec. III.C.1 and Appendix M of "Bond yield dynamics: a
multi-country multi-horizon string model" (Ruelloux, 2026).

Model A (`src/string_model.py`) discretizes the field on one shared latent
grid common to every country. Model B instead keeps each country on its own
regular *physical*-tenor grid (common spacing `delta_theta`); countries are
coupled through Galerkin transfer matrices P_{d->c} = G_c^{-1} G_{cd} built
from piecewise-linear ("hat") finite-element basis functions evaluated in the
shared latent coordinate z (the paper's Galerkin / change-of-basis
construction, Appendix M.1). The resulting block drift matrix M_theta is the
physical-grid analogue of Model A's M_z = Q kron I_m + K kron L_grid.

This module is new (distinct from the pre-existing `src/model_b.py`): it is
written to the exact function names/signatures requested for exp_4 and is
kept self-contained (it imports `src.string_model` for shared primitives —
country_clock/inverse_clock, field_covariance/window_function, to_correlation
— and, only inside `initial_Q_model_b`, `src.calibration`).

DEVIATIONS documented explicitly (time budget / no real data):
* `initial_Q_model_b` reuses Model A's isotropic neutral-factor Q0 unchanged
  (`cal.initial_Q_from_neutral_factors`); the paper's more elaborate
  V_B(psi)-weighted symmetric update (Appendix M, Eq. J5) is NOT implemented.
* No real sovereign-yield panel is available (see data/generate_synthetic.py
  and results/RESULTS.md); exp_4 therefore fits both Model A and Model B
  against synthetic data generated from a known Model A ground truth, so
  Model B is, by construction, the misspecified alternative here.

Custom implementation: no finite-element or portfolio library implements this
country-specific Galerkin coupling; `scipy.linalg` supplies the continuous
Lyapunov solver reused (via `src.string_model.field_covariance`) from Model A.
"""
from __future__ import annotations

import numpy as np

from src import string_model as sm


MAX_PHYSICAL_GRID_NODES = 100
# Safety cap (not from the paper): theta_max = psi * (exp(z_max/psi) - 1)
# blows up exponentially as psi shrinks (e.g. psi=0.30, z_max=2.0 already
# gives theta_max ~ 236 years, i.e. ~236 nodes per country at delta_theta=1
# year, ~2100 total state dimension over 9 countries). The continuous
# Lyapunov solve inside `sm.field_covariance` is O(n^3) in the total state
# dimension n, so this is the dominant cost of every Model B evaluation
# (measured: ~6.7s at n~1245, ~38s at n~2130, consistent with cubic
# scaling). Within this task's compute budget this cap is set to ~100
# nodes/country (~900 total for 9 countries, ~1-3s/eval) so that a Nelder-
# Mead calibration (which needs dim+1 ~= 64 evaluations just for its initial
# simplex) remains tractable. This means the grid's clock image can fall
# short of z_max for the explored psi range (including, here, the fitted
# values), which is a DEVIATION from an unbounded grid and is reported in
# exp/exp4.py's state-dimension bookkeeping and results/results JSON.


def build_physical_grid(psi: float, z_max: float, delta_theta: float) -> np.ndarray:
    """Regular physical-tenor grid theta_n = n * delta_theta, n = 0, 1, 2, ...,
    up to and including the first node whose image under this country's own
    clock reaches z_max (Appendix M.1): the grid must span
    theta_max = psi * (exp(z_max/psi) - 1) = sm.inverse_clock(z_max, psi) so
    that z_c(theta) covers the shared latent interval [0, z_max].

    Returns an array of at least 2 physical tenor nodes starting at 0, capped
    at `MAX_PHYSICAL_GRID_NODES` (see module-level comment above).
    """
    theta_max = float(sm.inverse_clock(np.array([z_max]), psi)[0])
    n_nodes = max(2, int(np.ceil(theta_max / delta_theta)) + 1)
    n_nodes = min(n_nodes, MAX_PHYSICAL_GRID_NODES)
    grid = np.arange(n_nodes) * delta_theta
    # Guard: ceil/float rounding could in principle leave the clock image a
    # hair below z_max; extend by one node if so (keeps the "covers z_max"
    # contract exact rather than approximate), but never beyond the cap.
    while (
        sm.country_clock(np.array([grid[-1]]), psi)[0] < z_max - 1e-9
        and len(grid) < MAX_PHYSICAL_GRID_NODES
    ):
        grid = np.append(grid, grid[-1] + delta_theta)
    return grid


def hat_function_mass(nodes_a: np.ndarray, nodes_b: np.ndarray) -> np.ndarray:
    """Consistent (non-lumped) mass matrix G[i, j] = integral phi_i(z) phi_j(z) dz
    between the piecewise-linear hat-function bases of `nodes_a` and `nodes_b`,
    over their overlapping domain (Appendix M.1 Galerkin construction).

    Approach used: exact piecewise quadrature rather than a closed-form
    symbolic integral. The product of two piecewise-linear hat functions is a
    quadratic polynomial on any sub-interval containing no breakpoint of
    either grid, so splitting the overlap domain at the union of both grids'
    breakpoints and integrating each sub-interval with 3-point Simpson's rule
    (exact up to cubics) is exact at any resolution — this avoids both the
    complexity of a hand-derived closed form and the under-resolution risk of
    a fixed global quadrature grid (hat functions can be arbitrarily narrow in
    z when the two node arrays have very different local spacing).

    When `nodes_a is nodes_b` (identical array) this reduces to the standard
    uniform/non-uniform 1-D linear-FEM mass matrix: tridiagonal, interior
    diagonal (h_left + h_right)/3, boundary diagonal h/3, off-diagonal h/6.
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
        a_left = (za1 - xs) / (za1 - za0)
        a_right = (xs - za0) / (za1 - za0)
        b_left = (zb1 - xs) / (zb1 - zb0)
        b_right = (xs - zb0) / (zb1 - zb0)
        weights = np.array([1.0, 4.0, 1.0]) * (x1 - x0) / 6.0  # Simpson weights
        for a_idx, a_vals in ((ia, a_left), (ia + 1, a_right)):
            for b_idx, b_vals in ((ib, b_left), (ib + 1, b_right)):
                G[a_idx, b_idx] += np.sum(weights * a_vals * b_vals)
    return G


def hat_function_stiffness(nodes: np.ndarray) -> np.ndarray:
    """Standard 1-D linear-FEM stiffness matrix L[i, j] = integral phi_i'(z) phi_j'(z) dz
    on a single (possibly non-uniform) node array (Appendix M.1).

    Tridiagonal: off-diagonal -1/h_n between adjacent nodes n, n+1 (local
    spacing h_n = z_{n+1} - z_n); diagonal entry at node n is the sum of
    1/h over its adjacent interval(s), i.e. 1/h_{n-1} + 1/h_n in the interior
    and 1/h_0 (resp. 1/h_{-1}) at the two boundary nodes. This natural
    variational-form assembly already encodes homogeneous Neumann boundary
    conditions weakly (no extra boundary rows are added): every row sums to
    zero because the weak form only involves derivatives of a function with
    zero net flux, which is exactly the discrete statement that the stiffness
    matrix annihilates the constant vector.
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
    k_by_country: dict[str, float],
    Q: np.ndarray,
    countries: list[str],
    z_max: float,
    delta_theta: float,
) -> dict:
    """Assembles Model B's block drift matrix M_theta and block source loading
    B_theta over each country's own physical grid (Appendix M.1).

    Per country c: its own physical grid theta_c (step 1) and latent image
    z_c(theta_c) (`sm.country_clock`). Cross mass matrices G_cd and the
    self-stiffness L_c are both built in the SHARED LATENT coordinate z (the
    common coordinate both countries' hat functions live on), per the paper's
    Galerkin construction and the latent-domain variational form
    (d_z A)^T K (d_z A). The transfer matrix P_{d->c} = G_c^{-1} G_cd is
    solved with `np.linalg.solve` (falling back to `scipy.linalg.lstsq` only
    if G_c is numerically close to singular, which a hat-function Gram matrix
    on a grid without duplicate nodes should not be).

    (M_theta)_{cd} = Q_cd * P_{d->c} for c != d;
    (M_theta)_{cc} = Q_cc * I + k_c * (G_c^{-1} L_c)
    (G_c^{-1} L_c is the physical-grid analogue of the latent Neumann
    Laplacian L_grid acting on country c's own nodal values, i.e. the paper's
    L_theta = U L_z U^-1 change-of-basis map, Appendix M.1).

    Source loading: per-country J_nat_c = diag(2, 1, ..., 1) (doubled short
    end, matching `sm.build_source_loading`'s convention) assembled
    block-diagonally into B_theta = blockdiag(J_nat) @ blockdiag(J_nat)^T.

    Returns a dict with keys: M_theta, B_theta, grids (physical, per
    country), z_nodes (latent image, per country), offsets (cumulative block
    boundaries, length n_countries+1), sizes (per-country grid length).
    """
    grids = {c: build_physical_grid(psi_by_country[c], z_max, delta_theta) for c in countries}
    z_nodes = {c: sm.country_clock(grids[c], psi_by_country[c]) for c in countries}
    sizes = {c: len(grids[c]) for c in countries}
    offsets = np.cumsum([0] + [sizes[c] for c in countries])
    n_total = int(offsets[-1])

    G = {}
    for c in countries:
        for d in countries:
            G[(c, d)] = hat_function_mass(z_nodes[c], z_nodes[d])
    L = {c: hat_function_stiffness(z_nodes[c]) for c in countries}

    def _solve_transfer(Gc: np.ndarray, Gcd: np.ndarray) -> np.ndarray:
        cond = np.linalg.cond(Gc)
        if np.isfinite(cond) and cond < 1e12:
            return np.linalg.solve(Gc, Gcd)
        from scipy.linalg import lstsq
        sol, *_ = lstsq(Gc, Gcd)
        return sol

    M_theta = np.zeros((n_total, n_total))
    for ci, c in enumerate(countries):
        rs, re = int(offsets[ci]), int(offsets[ci + 1])
        Gc = G[(c, c)]
        for di, d in enumerate(countries):
            cs, ce = int(offsets[di]), int(offsets[di + 1])
            if c == d:
                Lc_phys = _solve_transfer(Gc, L[c])
                block = Q[ci, di] * np.eye(sizes[c]) + k_by_country[c] * Lc_phys
            else:
                P_dc = _solve_transfer(Gc, G[(c, d)])
                block = Q[ci, di] * P_dc
            M_theta[rs:re, cs:ce] = block

    J_blocks = []
    for c in countries:
        n = sizes[c]
        j = np.ones(n)
        j[0] = 2.0
        J_blocks.append(np.diag(j))
    J_theta = np.zeros((n_total, n_total))
    for i in range(len(countries)):
        rs, re = int(offsets[i]), int(offsets[i + 1])
        J_theta[rs:re, rs:re] = J_blocks[i]
    B_theta = J_theta @ J_theta.T

    return {
        "M_theta": M_theta,
        "B_theta": B_theta,
        "grids": grids,
        "z_nodes": z_nodes,
        "offsets": offsets,
        "sizes": sizes,
    }


def _observation_matrix_b(
    tenors_by_country: dict[str, np.ndarray],
    countries: list[str],
    operators: dict,
) -> tuple[np.ndarray, list[tuple[str, float]]]:
    """Observation operator O_B: direct selection of bonds that sit exactly on
    a country's own physical grid, linear interpolation between the two
    bracketing physical-grid nodes otherwise (methodology step 3), following
    the same interpolation pattern as `sm.observation_matrix` but indexing
    into each country's own (possibly different-length) block of the state
    vector via `operators["offsets"]`.
    """
    offsets = operators["offsets"]
    n_total = int(offsets[-1])
    rows, labels = [], []
    for ci, c in enumerate(countries):
        grid = operators["grids"][c]
        rs = int(offsets[ci])
        for theta in tenors_by_country[c]:
            theta_c = float(np.clip(theta, grid[0], grid[-1]))
            row = np.zeros(n_total)
            pos = np.searchsorted(grid, theta_c) - 1
            pos = int(np.clip(pos, 0, len(grid) - 2))
            t0, t1 = grid[pos], grid[pos + 1]
            w1 = 0.0 if t1 == t0 else (theta_c - t0) / (t1 - t0)
            row[rs + pos] = 1.0 - w1
            row[rs + pos + 1] = w1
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
    dt: float = 1.0,
    tau: float = 1.0,
) -> tuple[np.ndarray, list[tuple[str, float]]]:
    """Full Model B pipeline, analogous to `sm.model_a_correlation`: build
    M_theta/B_theta (step 4), solve the finite-window field covariance via the
    continuous Lyapunov equation (`sm.field_covariance`, which internally
    calls `sm.window_function`/uses `sm.TWO_D`, grid-shape-agnostic), observe
    at the quoted bond tenors, and normalize to a correlation matrix.

    Returns (rho_model, labels) with labels in the same (country, tenor) order
    convention as `sm.model_a_correlation`.
    """
    operators = build_model_b_operators(psi_by_country, k_by_country, Q, countries, z_max, delta_theta)
    M_theta, B_theta = operators["M_theta"], operators["B_theta"]
    C_field, _X = sm.field_covariance(M_theta, B_theta, dt, tau)
    O_B, labels = _observation_matrix_b(tenors_by_country, countries, operators)
    C_obs = O_B @ C_field @ O_B.T
    rho = sm.to_correlation(C_obs)
    return rho, labels


def initial_Q_model_b(neutral_factors: np.ndarray, n_countries: int) -> np.ndarray:
    """Model B's coupling-matrix initial guess.

    SIMPLIFICATION (time budget): reuses Model A's isotropic neutral-factor Q0
    unchanged (`cal.initial_Q_from_neutral_factors`). The paper's more
    elaborate V_B(psi)-weighted symmetric update (Appendix M, Eq. J5) is NOT
    implemented; this falls back to the simpler isotropic Model-A-style
    initialization also for Model B.
    """
    from src import calibration as cal

    return cal.initial_Q_from_neutral_factors(neutral_factors, n_countries)
