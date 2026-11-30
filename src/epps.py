"""Intraday Epps-effect machinery: multi-horizon model correlations, bond-
specific microstructure noise, and the global relaxation time tau (Sec. V,
Appendix L).

Custom implementation of the paper's finite-horizon covariance and joint
intraday calibration recipe; `scipy.linalg` supplies the Lyapunov solver and
matrix exponential, `scipy.optimize` the Nelder-Mead / L-BFGS-B optimizers
named in the methodology.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from src import string_model as sm


def multi_horizon_field_covariance(
    psi_by_country: dict[str, float],
    k_by_country: dict[str, float],
    Q: np.ndarray,
    tenors_by_country: dict[str, np.ndarray],
    countries: list[str],
    m: int,
    z_max: float,
    horizons: np.ndarray,
    tau: float,
    eps_by_bond: np.ndarray | None = None,
) -> tuple[dict[float, np.ndarray], list[tuple[str, float]]]:
    """Model correlation matrix at every sampling horizon in `horizons`
    (Eq. 37 field covariance + diagonal microstructure noise term
    Cov(dY_obs) = C_obs_dt + dt * diag(eps), methodology step 2 of exp_3).

    The Lyapunov equation M X + X M^T = B is solved only once (X does not
    depend on the horizon dt); only the window function Phi_{dt,tau} changes
    per horizon, so this is far cheaper than calling
    `string_model.model_a_correlation` once per horizon.
    """
    z_grid, dz = sm.build_latent_grid(m, z_max)
    L_grid = sm.neumann_laplacian(m, dz)
    K = sm.build_K(k_by_country, countries)
    M = sm.drift_matrix(Q, K, L_grid)
    J = sm.build_source_loading(len(countries), m)
    B = J @ J.T
    from scipy.linalg import solve_continuous_lyapunov
    X = solve_continuous_lyapunov(M, B)
    O, labels = sm.observation_matrix(psi_by_country, tenors_by_country, countries, z_grid)
    n_bonds = O.shape[0]
    if eps_by_bond is None:
        eps_by_bond = np.zeros(n_bonds)

    result = {}
    for dt in horizons:
        Phi = sm.window_function(M, dt, tau)
        C_field = sm.TWO_D * (Phi @ X + X @ Phi.T)
        C_obs = O @ C_field @ O.T + dt * np.diag(eps_by_bond)
        result[float(dt)] = sm.to_correlation(C_obs)
    return result, labels


def crossover_times(
    psi_by_country: dict[str, float],
    k_by_country: dict[str, float],
    Q: np.ndarray,
    tenors_by_country: dict[str, np.ndarray],
    countries: list[str],
    m: int,
    z_max: float,
    tau: float,
    eps_by_bond: np.ndarray,
    labels: list[tuple[str, float]],
) -> np.ndarray:
    """tau*_i = tau * eps_i / X_obs_ii (methodology step 6), with
    X_obs = O X O^T the instantaneous observed field variance.
    """
    z_grid, dz = sm.build_latent_grid(m, z_max)
    L_grid = sm.neumann_laplacian(m, dz)
    K = sm.build_K(k_by_country, countries)
    M = sm.drift_matrix(Q, K, L_grid)
    J = sm.build_source_loading(len(countries), m)
    B = J @ J.T
    from scipy.linalg import solve_continuous_lyapunov
    X = solve_continuous_lyapunov(M, B)
    O, _ = sm.observation_matrix(psi_by_country, tenors_by_country, countries, z_grid)
    X_obs_diag = np.einsum("bi,ij,bj->b", O, X, O)
    return tau * eps_by_bond / np.clip(X_obs_diag, 1e-300, None)


def empirical_epps_curves(
    yield_path: np.ndarray,
    horizons_seconds: list[int],
    labels: list[tuple[str, float]],
) -> dict[int, np.ndarray]:
    """Empirical Pearson correlation matrix of non-overlapping yield changes
    at each sampling horizon (methodology step 1), from a one-second yield
    path of shape (n_seconds + 1, n_bonds).
    """
    curves = {}
    for h in horizons_seconds:
        idx = np.arange(0, yield_path.shape[0], h)
        if idx.size < 3:
            continue
        levels = yield_path[idx]
        changes = np.diff(levels, axis=0)
        if changes.shape[0] < 2:
            continue
        curves[h] = np.corrcoef(changes, rowvar=False)
    return curves


def pair_groups(labels: list[tuple[str, float]]) -> dict[str, list[tuple[int, int]]]:
    """Partition all bond-pair indices into within-curve, same-tenor
    cross-country, and cross-tenor cross-country groups (methodology step 1).
    """
    n = len(labels)
    groups = {"within_curve": [], "same_tenor_cross": [], "cross_tenor_cross": []}
    for i in range(n):
        ci, ti = labels[i]
        for j in range(i + 1, n):
            cj, tj = labels[j]
            if ci == cj:
                groups["within_curve"].append((i, j))
            elif ti == tj:
                groups["same_tenor_cross"].append((i, j))
            else:
                groups["cross_tenor_cross"].append((i, j))
    return groups


def fisher_mse(model_curves: dict[float, np.ndarray], emp_curves: dict[int, np.ndarray]) -> float:
    """Fisher-transformed correlation mean squared error across every pair and
    every horizon common to both dictionaries (methodology step 4)."""
    errs = []
    for h, rho_emp in emp_curves.items():
        rho_model = model_curves.get(float(h))
        if rho_model is None:
            continue
        n = rho_emp.shape[0]
        iu = np.triu_indices(n, k=1)
        a = np.arctanh(np.clip(rho_model[iu], -0.999999, 0.999999))
        b = np.arctanh(np.clip(rho_emp[iu], -0.999999, 0.999999))
        errs.append((a - b) ** 2)
    if not errs:
        return np.nan
    return float(np.mean(np.concatenate(errs)))


def pack_intraday_params(
    psi: dict, k: dict, Q: np.ndarray, countries: list[str], tau: float, eps: np.ndarray
) -> np.ndarray:
    from src import calibration as cal
    base = cal.pack_params(psi, k, Q, countries)
    return np.concatenate([base, [np.log(tau)], np.log(np.clip(eps, 1e-12, None))])


def unpack_intraday_params(x: np.ndarray, countries: list[str], n_bonds: int):
    from src import calibration as cal
    n_base = 2 * len(countries) + len(countries) * (len(countries) + 1) // 2
    psi, k, Q = cal.unpack_params(x[:n_base], countries)
    tau = float(np.exp(x[n_base]))
    eps = np.exp(x[n_base + 1:n_base + 1 + n_bonds])
    return psi, k, Q, tau, eps


def calibrate_intraday(
    emp_curves: dict[int, np.ndarray],
    labels: list[tuple[str, float]],
    countries: list[str],
    m: int,
    z_max: float,
    psi0: dict, k0: dict, Q0: np.ndarray, tau0: float, eps0: np.ndarray,
    maxiter: int = 200,
    n_restarts: int = 1,
    seed: int = 0,
) -> dict:
    """Joint Nelder-Mead calibration of clocks, tensions, Q, global relaxation
    tau and bond-specific noise eps against the empirical Epps curves
    (methodology step 4)."""
    tenors_by_country = {c: np.array([t for (cc, t) in labels if cc == c]) for c in countries}
    horizons = np.array(sorted(emp_curves))
    n_bonds = len(labels)

    def loss(x):
        psi, k, Q, tau, eps = unpack_intraday_params(x, countries, n_bonds)
        model_curves, _ = multi_horizon_field_covariance(
            psi, k, Q, tenors_by_country, countries, m, z_max, horizons, tau, eps
        )
        return fisher_mse(model_curves, emp_curves)

    x0 = pack_intraday_params(psi0, k0, Q0, countries, tau0, eps0)
    rng = np.random.default_rng(seed)
    best = None
    for r in range(n_restarts):
        x_start = x0 if r == 0 else x0 + rng.normal(scale=0.05, size=x0.shape)
        res = minimize(loss, x_start, method="Nelder-Mead",
                        options={"maxiter": maxiter, "xatol": 1e-4, "fatol": 1e-6, "adaptive": True})
        if best is None or res.fun < best.fun:
            best = res
    psi, k, Q, tau, eps = unpack_intraday_params(best.x, countries, n_bonds)
    mse = best.fun
    return {"psi": psi, "k": k, "Q": Q, "tau": tau, "eps": eps, "fisher_mse": float(mse),
            "n_eval": int(best.nfev), "success": bool(best.success)}


def spectrally_adjusted_Q(Q: np.ndarray, s: float) -> np.ndarray:
    """Q_tilde = E diag(1, s*w2/w1, ..., s*wN/w1) E^T (Eq. L2): rescales every
    spread eigenvalue of Q by s relative to the softest (in-phase) mode, which
    is pinned to 1.
    """
    eigval, eigvec = np.linalg.eigh(Q)
    order = np.argsort(eigval)
    eigval, eigvec = eigval[order], eigvec[:, order]
    w1 = eigval[0]
    scaled = np.concatenate([[1.0], s * eigval[1:] / w1])
    return eigvec @ np.diag(scaled) @ eigvec.T


def block_weighted_rmse(
    model_curves: dict[float, np.ndarray], emp_curves: dict[int, np.ndarray], pair_idx: list[tuple[int, int]]
) -> float:
    """Horizon-weighted RMSE over one country-pair block (Eq. L4), with
    weights inversely proportional to the number of horizons sampled within
    the same third-of-a-decade bin (methodology step 7)."""
    log_h = np.log10(np.array(sorted(emp_curves)))
    bins = np.floor(log_h * 3).astype(int)
    counts = {b: np.sum(bins == b) for b in bins}
    sq_errs, weights = [], []
    for h, bin_id in zip(sorted(emp_curves), bins):
        rho_emp = emp_curves[h]
        rho_model = model_curves.get(float(h))
        if rho_model is None:
            continue
        w = 1.0 / counts[bin_id]
        for i, j in pair_idx:
            sq_errs.append((rho_model[i, j] - rho_emp[i, j]) ** 2)
            weights.append(w)
    if not sq_errs:
        return np.nan
    sq_errs, weights = np.array(sq_errs), np.array(weights)
    return float(np.sqrt(np.sum(weights * sq_errs) / np.sum(weights)))


def fit_block(
    psi_by_country: dict, k_by_country: dict, Q_tilde: np.ndarray,
    tenors_by_country: dict, countries: list[str], m: int, z_max: float,
    emp_curves: dict[int, np.ndarray], pair_idx: list[tuple[int, int]], bond_indices: list[int],
    tau0: float, eps0: float, beta0: float, n_bonds_total: int, tenors_of_bonds: np.ndarray,
) -> dict:
    """Block-level recalibration of (tau_cd, eps_cd, beta_cd) on the fixed
    spectrally-adjusted geometry (methodology step 7), via grid scan followed
    by local refinement, as specified in the implementation notes."""
    horizons = np.array(sorted(emp_curves))

    def model_at(tau, eps_cd, beta):
        theta = tenors_of_bonds[bond_indices]
        profile = theta ** (-beta)
        profile = profile / profile.mean()
        eps_full = np.zeros(n_bonds_total)
        eps_full[bond_indices] = eps_cd * profile
        curves, _ = multi_horizon_field_covariance(
            psi_by_country, k_by_country, Q_tilde, tenors_by_country, countries, m, z_max,
            horizons, tau, eps_full,
        )
        return curves

    def loss(params):
        tau, eps_cd, beta = np.exp(params[0]), np.exp(params[1]), params[2]
        curves = model_at(tau, eps_cd, beta)
        return block_weighted_rmse(curves, emp_curves, pair_idx)

    grid_tau = np.log(np.geomspace(max(tau0 / 5, 1.0), tau0 * 5, 4))
    grid_eps = np.log(np.geomspace(max(eps0 / 5, 1e-8), eps0 * 5, 4))
    grid_beta = np.linspace(-1.0, 2.0, 4)
    best = None
    for lt in grid_tau:
        for le in grid_eps:
            for b in grid_beta:
                val = loss(np.array([lt, le, b]))
                if best is None or val < best[0]:
                    best = (val, np.array([lt, le, b]))
    res = minimize(loss, best[1], method="L-BFGS-B")
    tau, eps_cd, beta = np.exp(res.x[0]), np.exp(res.x[1]), res.x[2]
    rmse = loss(res.x)
    return {"tau_cd": float(tau), "eps_cd": float(eps_cd), "beta_cd": float(beta), "rmse": float(rmse)}
