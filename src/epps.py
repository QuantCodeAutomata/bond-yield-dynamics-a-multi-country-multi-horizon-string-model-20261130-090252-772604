"""Intraday Epps-effect machinery: microstructure-noise-augmented Model A
correlation at multiple sampling horizons, and a joint tau/epsilon
calibration routine (Sec. V, Appendix L of "Bond yield dynamics: a
multi-country multi-horizon string model").

This module reuses the field physics of `src/string_model.py` (the drift
operator M_z, the Lyapunov-solved stationary covariance X, the finite-window
covariance via `window_function` -- Eq. 37 -- and the observation operator
O_A); it does not reimplement the string-model engine. On top of that it
adds:

* an explicit Euler-Maruyama intraday path simulator for the latent field
  (used only to generate synthetic "observed" Epps curves with known ground
  truth, since no real one-second sovereign-yield feed is available, see
  `data/generate_synthetic.py` module docstring and `results/RESULTS.md`);
* an aggregator from a simulated path to grouped Epps correlation curves;
* a fast multi-horizon analytic evaluator that reuses a single Lyapunov
  solve across all horizons (Cov(dY_obs) = C_obs(dt) + dt * diag(eps),
  mirroring the noise convention of `string_model.model_a_correlation`);
* a joint Nelder-Mead calibration of psi_c, k_c, Q, the global relaxation
  time tau and the bond-specific noise intensities eps_i against empirical
  Epps curves; and
* the paper's Sec. V.C crossover-time formula tau_i* = tau * eps_i / X_ii.

`scipy.linalg` supplies the Lyapunov solver; `scipy.optimize` supplies the
Nelder-Mead optimizer used throughout the rest of the codebase.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_continuous_lyapunov
from scipy.optimize import minimize

from src import calibration as cal
from src import string_model as sm


# ---------------------------------------------------------------------------
# Shared internal plumbing (field operator, Lyapunov solve, observation
# operator): built once per (psi, k, Q, tenors) configuration and reused
# across every horizon/noise evaluation, exactly like
# `string_model.model_a_correlation` does for a single horizon.
# ---------------------------------------------------------------------------
def _field_pieces(
    psi_by_country: dict[str, float],
    k_by_country: dict[str, float],
    Q: np.ndarray,
    tenors_by_country: dict[str, np.ndarray],
    countries: list[str],
    m: int,
    z_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[str, float]]]:
    """Return (M, B, O, labels): the drift matrix, source-loading covariance
    B = J J^T, the observation operator and its bond labels."""
    z_grid, dz = sm.build_latent_grid(m, z_max)
    L_grid = sm.neumann_laplacian(m, dz)
    K = sm.build_K(k_by_country, countries)
    M = sm.drift_matrix(Q, K, L_grid)
    J = sm.build_source_loading(len(countries), m)
    B = J @ J.T
    O, labels = sm.observation_matrix(psi_by_country, tenors_by_country, countries, z_grid)
    return M, B, O, labels


def observed_field_variance_diag(
    psi_by_country: dict[str, float],
    k_by_country: dict[str, float],
    Q: np.ndarray,
    tenors_by_country: dict[str, np.ndarray],
    countries: list[str],
    m: int,
    z_max: float,
) -> tuple[np.ndarray, list[tuple[str, float]]]:
    """Diagonal of O X O^T, the model-implied noise-free observed stationary
    field variance per bond (X solves M X + X M^T = B), needed by
    `crossover_times` (methodology step 6)."""
    M, B, O, labels = _field_pieces(psi_by_country, k_by_country, Q, tenors_by_country, countries, m, z_max)
    X = solve_continuous_lyapunov(M, B)
    X_obs_diag = np.einsum("bi,ij,bj->b", O, X, O)
    return X_obs_diag, labels


# ---------------------------------------------------------------------------
# 1. Intraday path simulation (ground truth generator for this experiment)
# ---------------------------------------------------------------------------
def simulate_intraday_path(
    psi_by_country: dict[str, float],
    k_by_country: dict[str, float],
    Q: np.ndarray,
    tau_seconds: float,
    eps: np.ndarray,
    tenors_by_country: dict[str, np.ndarray],
    countries: list[str],
    m: int,
    z_max: float,
    n_seconds: int,
    dt_sim_seconds: float,
    seed: int,
) -> tuple[np.ndarray, list[tuple[str, float]]]:
    """Euler-Maruyama simulation of the latent field's SDE
    `tau dA = -M_z A dt + dW`, i.e. `dA/dt = -(1/tau) M_z A + eta/tau` with
    `eta eta^T` instantaneous covariance B = J J^T (`build_source_loading`).

    Discretization (observation spacing `dt_sim_seconds`):
        A_{t+dt} = A_t - (dt/tau) M_z A_t + (sqrt(dt)/tau) * chol(B) @ xi_t,
    with `xi_t` iid standard normal. By construction this matches the
    continuous-time stationary covariance Sigma = solve_continuous_lyapunov(
    M_z/tau, B/tau**2) = X/tau (X = solve_continuous_lyapunov(M_z, B), the
    same Lyapunov solution used by `string_model.field_covariance`, which
    does not depend on tau); see the sanity check in `tests/test_exp3.py`.

    `M_z`'s Neumann-Laplacian block has eigenvalues of order 1/dz^2 (all with
    non-negative real part), so a single EXPLICIT Euler step of size
    `dt_sim_seconds` (e.g. 1 real second) is far outside the stability
    region for realistic grids/tau -- and the many small sub-steps an
    explicit scheme would need make it computationally intractable at the
    production grid size. The drift term above is therefore applied
    DRIFT-IMPLICITLY (semi-implicit Euler-Maruyama, diffusion explicit):

        A_{t+dt} = Phi_step @ (A_t + (sqrt(dt)/tau) * chol(B) @ xi_t),
        Phi_step = (I + (dt/tau) M_z)^{-1},

    which is unconditionally stable for any `dt_sim_seconds` because every
    eigenvalue of `M_z` has non-negative real part (so every eigenvalue of
    `I + (dt/tau) M_z` has modulus >= 1). `Phi_step` and `chol(B)` are
    factorized once and reused every step.

    The field is observed at the bond tenors through `O_A` (methodology
    step 1 setup) at every `dt_sim_seconds` instant, and iid Gaussian
    bond-specific microstructure noise with variance `eps_i` (constant,
    not rescaled with the sampling horizon) is added to the OBSERVED yield
    at every such instant -- the classical "noise on levels" mechanism that
    drives the Epps effect: the noise contribution to a horizon-h change is
    a fixed 2*eps_i while the field signal grows with h, so the
    noise-to-signal ratio -- and hence the apparent correlation -- varies
    with the sampling horizon.

    Returns (observed yield path of shape (n_steps + 1, n_bonds), labels).
    """
    M, B, O, labels = _field_pieces(psi_by_country, k_by_country, Q, tenors_by_country, countries, m, z_max)
    dim = M.shape[0]
    n_bonds = O.shape[0]
    eps = np.asarray(eps, dtype=float)
    if eps.shape[0] != n_bonds:
        raise ValueError(f"eps has length {eps.shape[0]}, expected {n_bonds} bonds")

    n_steps = int(round(n_seconds / dt_sim_seconds))
    rng = np.random.default_rng(seed)

    X = solve_continuous_lyapunov(M, B)
    stationary_cov = X / tau_seconds
    stationary_cov = 0.5 * (stationary_cov + stationary_cov.T)

    L_chol = np.linalg.cholesky(B + 1e-12 * np.eye(dim))
    Phi_step = np.linalg.inv(np.eye(dim) + (dt_sim_seconds / tau_seconds) * M)
    diffusion_scale = np.sqrt(dt_sim_seconds) / tau_seconds
    eps_sd = np.sqrt(np.clip(eps, 0.0, None))

    A = rng.multivariate_normal(np.zeros(dim), stationary_cov)
    yields = np.empty((n_steps + 1, n_bonds))
    yields[0] = O @ A + eps_sd * rng.standard_normal(n_bonds)
    for t in range(1, n_steps + 1):
        noise = diffusion_scale * (L_chol @ rng.standard_normal(dim))
        A = Phi_step @ (A + noise)
        yields[t] = O @ A + eps_sd * rng.standard_normal(n_bonds)
    return yields, labels


# ---------------------------------------------------------------------------
# 2. Empirical Epps curves from a simulated (or, in principle, real) path
# ---------------------------------------------------------------------------
def pair_groups(labels: list[tuple[str, float]]) -> dict[str, list[tuple[int, int]]]:
    """Partition every bond-pair index into within-curve (same country),
    same-tenor cross-country, and cross-tenor cross-country groups."""
    n = len(labels)
    groups: dict[str, list[tuple[int, int]]] = {
        "within_curve": [], "same_tenor_cross_country": [], "cross_tenor_cross_country": [],
    }
    for i in range(n):
        ci, ti = labels[i]
        for j in range(i + 1, n):
            cj, tj = labels[j]
            if ci == cj:
                groups["within_curve"].append((i, j))
            elif ti == tj:
                groups["same_tenor_cross_country"].append((i, j))
            else:
                groups["cross_tenor_cross_country"].append((i, j))
    return groups


def epps_correlation_curve(
    yield_path: np.ndarray,
    labels: list[tuple[str, float]],
    horizons_seconds: list[float],
    dt_sim_seconds: float,
) -> dict:
    """Aggregate Epps correlation curves (methodology step 1): for each
    horizon, round to the nearest multiple of `dt_sim_seconds` simulation
    steps, take NON-OVERLAPPING yield changes at that step size, compute the
    Pearson correlation matrix across all bond pairs, and summarize each of
    the three pair groups (`pair_groups`) by its median/10/25/75/90th
    percentile correlation. Returns aggregate scalars/short arrays only (no
    full per-pair matrices), keyed by group name, each a dict with
    "horizons_seconds" and "median"/"p10"/"p25"/"p75"/"p90" lists aligned to
    it.
    """
    groups = pair_groups(labels)
    out: dict = {g: {"horizons_seconds": [], "median": [], "p10": [], "p25": [], "p75": [], "p90": []}
                 for g in groups}
    for h in horizons_seconds:
        step = max(int(round(h / dt_sim_seconds)), 1)
        idx = np.arange(0, yield_path.shape[0], step)
        if idx.size < 3:
            continue
        changes = np.diff(yield_path[idx], axis=0)
        if changes.shape[0] < 2:
            continue
        rho = np.corrcoef(changes, rowvar=False)
        for g, pairs in groups.items():
            if not pairs:
                continue
            vals = np.array([rho[i, j] for (i, j) in pairs])
            out[g]["horizons_seconds"].append(float(h))
            out[g]["median"].append(float(np.median(vals)))
            out[g]["p10"].append(float(np.percentile(vals, 10)))
            out[g]["p25"].append(float(np.percentile(vals, 25)))
            out[g]["p75"].append(float(np.percentile(vals, 75)))
            out[g]["p90"].append(float(np.percentile(vals, 90)))
    return out


def full_correlation_by_horizon(
    yield_path: np.ndarray, horizons_seconds: list[float], dt_sim_seconds: float,
) -> dict[float, np.ndarray]:
    """Full per-pair empirical Pearson correlation matrix at each horizon
    (non-overlapping sampling), for in-memory use as a joint-calibration
    target. Not meant to be persisted to disk (kept here, rather than in
    `epps_correlation_curve`, precisely so callers keep it in memory only)."""
    out = {}
    for h in horizons_seconds:
        step = max(int(round(h / dt_sim_seconds)), 1)
        idx = np.arange(0, yield_path.shape[0], step)
        if idx.size < 3:
            continue
        changes = np.diff(yield_path[idx], axis=0)
        if changes.shape[0] < 2:
            continue
        out[float(h)] = np.corrcoef(changes, rowvar=False)
    return out


# ---------------------------------------------------------------------------
# 3. Fast multi-horizon analytic model correlation (one Lyapunov solve)
# ---------------------------------------------------------------------------
def noise_augmented_correlation(
    psi_by_country: dict[str, float],
    k_by_country: dict[str, float],
    Q: np.ndarray,
    tau_seconds: float,
    eps: np.ndarray,
    tenors_by_country: dict[str, np.ndarray],
    countries: list[str],
    m: int,
    z_max: float,
    horizons_seconds: list[float],
) -> dict[float, tuple[np.ndarray, list[tuple[str, float]]]]:
    """Analytic Model A correlation at every horizon in `horizons_seconds`,
    with the microstructure-noise term Cov(dY_obs) = C_obs(dt) +
    dt * diag(eps) (same convention as `string_model.model_a_correlation`).

    The Lyapunov equation M X + X M^T = B is solved ONCE (X does not depend
    on dt); only the cheap window function Phi_{dt,tau} (Eq. 37) and the
    noise term change per horizon, so this is far cheaper than calling
    `string_model.model_a_correlation` once per horizon.
    """
    M, B, O, labels = _field_pieces(psi_by_country, k_by_country, Q, tenors_by_country, countries, m, z_max)
    X = solve_continuous_lyapunov(M, B)
    eps = np.asarray(eps, dtype=float)
    n_bonds = O.shape[0]
    if eps.shape[0] != n_bonds:
        raise ValueError(f"eps has length {eps.shape[0]}, expected {n_bonds} bonds")

    result = {}
    for dt in horizons_seconds:
        Phi = sm.window_function(M, dt, tau_seconds)
        C_field = sm.TWO_D * (Phi @ X + X @ Phi.T)
        C_obs = O @ C_field @ O.T + dt * np.diag(eps)
        result[float(dt)] = (sm.to_correlation(C_obs), labels)
    return result


# ---------------------------------------------------------------------------
# 4-5. Joint calibration of psi, k, Q, tau, eps against empirical Epps curves
# ---------------------------------------------------------------------------
def _n_base_params(countries: list[str]) -> int:
    n = len(countries)
    return 2 * n + n * (n + 1) // 2


def _pack_joint_params(
    psi: dict[str, float], k: dict[str, float], Q: np.ndarray, countries: list[str],
    tau_seconds: float, eps: np.ndarray,
) -> np.ndarray:
    base = cal.pack_params(psi, k, Q, countries)
    return np.concatenate([base, [np.log(tau_seconds)], np.log1p(np.clip(np.asarray(eps, dtype=float), 0.0, None))])


def _unpack_joint_params(
    x: np.ndarray, countries: list[str], n_bonds: int,
) -> tuple[dict[str, float], dict[str, float], np.ndarray, float, np.ndarray]:
    n_base = _n_base_params(countries)
    psi, k, Q = cal.unpack_params(x[:n_base], countries)
    tau_seconds = float(np.exp(x[n_base]))
    eps = np.clip(np.expm1(x[n_base + 1:n_base + 1 + n_bonds]), 0.0, None)
    return psi, k, Q, tau_seconds, eps


def joint_calibration_loss(
    params: np.ndarray,
    countries: list[str],
    tenors_by_country: dict[str, np.ndarray],
    m: int,
    z_max: float,
    rho_emp_by_horizon: dict,
    n_bonds: int,
) -> float:
    """Fisher-transformed correlation MSE between the analytic model and the
    empirical correlation, across ALL bond pairs and ALL horizons common to
    both (methodology step 4): `np.arctanh` of correlations clipped to
    [-0.999, 0.999], mean squared difference.
    """
    psi, k, Q, tau_seconds, eps = _unpack_joint_params(np.asarray(params), countries, n_bonds)
    horizons = sorted(rho_emp_by_horizon)
    model_curves = noise_augmented_correlation(
        psi, k, Q, tau_seconds, eps, tenors_by_country, countries, m, z_max, horizons
    )
    errs = []
    for h in horizons:
        rho_model, _ = model_curves[float(h)]
        rho_emp = rho_emp_by_horizon[h]
        n = rho_emp.shape[0]
        iu = np.triu_indices(n, k=1)
        a = np.arctanh(np.clip(rho_model[iu], -0.999, 0.999))
        b = np.arctanh(np.clip(rho_emp[iu], -0.999, 0.999))
        errs.append((a - b) ** 2)
    if not errs:
        return float("nan")
    return float(np.mean(np.concatenate(errs)))


def calibrate_epps(
    rho_emp_by_horizon: dict,
    labels: list[tuple[str, float]],
    countries: list[str],
    m: int,
    z_max: float,
    psi0: dict[str, float],
    k0: dict[str, float],
    Q0: np.ndarray,
    tau0_seconds: float,
    eps0: np.ndarray,
    maxiter: int = 150,
    n_restarts: int = 1,
    seed: int = 0,
) -> dict:
    """Joint Nelder-Mead calibration of clocks psi_c, tensions k_c, the
    coupling matrix Q (Cholesky-parameterized, tr=N_c), the global
    relaxation time tau (log-parameterized) and the bond-specific noise
    intensities eps_i (log1p-parameterized, >= 0), minimizing
    `joint_calibration_loss` against the empirical Epps correlation curves.
    """
    tenors_by_country = {c: np.array([t for (cc, t) in labels if cc == c]) for c in countries}
    n_bonds = len(labels)
    eps0 = np.broadcast_to(np.asarray(eps0, dtype=float), (n_bonds,)).copy()

    x0 = _pack_joint_params(psi0, k0, Q0, countries, tau0_seconds, eps0)
    rng = np.random.default_rng(seed)
    best = None
    for r in range(n_restarts):
        x_start = x0 if r == 0 else x0 + rng.normal(scale=0.05, size=x0.shape)
        res = minimize(
            joint_calibration_loss, x_start,
            args=(countries, tenors_by_country, m, z_max, rho_emp_by_horizon, n_bonds),
            method="Nelder-Mead",
            options={"maxiter": maxiter, "xatol": 1e-4, "fatol": 1e-6, "adaptive": True},
        )
        if best is None or res.fun < best.fun:
            best = res

    psi, k, Q, tau_seconds, eps = _unpack_joint_params(best.x, countries, n_bonds)
    mse = float(best.fun)
    return {
        "psi": psi, "k": k, "Q": Q, "tau_seconds": tau_seconds, "eps": eps,
        "fisher_mse": mse, "success": bool(best.success), "n_eval": int(best.nfev),
    }


# ---------------------------------------------------------------------------
# 6. Crossover times (Sec. V.C)
# ---------------------------------------------------------------------------
def crossover_times(tau_seconds: float, eps: np.ndarray, X_obs_diag: np.ndarray) -> np.ndarray:
    """tau_i* = tau * eps_i / X_ii (paper's Sec. V.C formula): the sampling
    horizon below which bond i's microstructure noise dominates its field
    signal, with X_obs_diag the diagonal of the model-implied, noise-free
    observed stationary field variance (`observed_field_variance_diag`).
    """
    eps = np.asarray(eps, dtype=float)
    X_obs_diag = np.asarray(X_obs_diag, dtype=float)
    return tau_seconds * eps / np.clip(X_obs_diag, 1e-300, None)


def fisher_mse(model_curves: dict, emp_curves: dict) -> float:
    """Fisher-transformed correlation mean squared error between two sets of
    per-horizon correlation matrices keyed by horizon (methodology step 4),
    used to score an already-calibrated model against empirical Epps curves
    without rerunning the optimizer."""
    errs = []
    for h, rho_emp in emp_curves.items():
        rho_model = model_curves[float(h)] if isinstance(model_curves.get(float(h)), np.ndarray) else model_curves[h]
        if isinstance(rho_model, tuple):
            rho_model = rho_model[0]
        n = rho_emp.shape[0]
        iu = np.triu_indices(n, k=1)
        a = np.arctanh(np.clip(np.asarray(rho_model)[iu], -0.999, 0.999))
        b = np.arctanh(np.clip(np.asarray(rho_emp)[iu], -0.999, 0.999))
        errs.append((a - b) ** 2)
    if not errs:
        return float("nan")
    return float(np.mean(np.concatenate(errs)))


def spectrally_adjusted_Q(Q: np.ndarray, s: float) -> np.ndarray:
    """Spectrally adjusted geometry Q_tilde = E diag(1, s*w_2/w_1, ..., s*w_N/w_1) E^T
    (Eq. L2): pins the softest (in-phase, level) eigenvalue to 1 and rescales
    every spread eigenvalue by the free scale factor `s` relative to the
    softest one, used by the conditional block-wise recalibration of Sec. V.D."""
    w, E = np.linalg.eigh(Q)
    order = np.argsort(w)
    w, E = w[order], E[:, order]
    w_tilde = np.concatenate([[1.0], s * w[1:] / w[0]])
    return E @ np.diag(w_tilde) @ E.T
