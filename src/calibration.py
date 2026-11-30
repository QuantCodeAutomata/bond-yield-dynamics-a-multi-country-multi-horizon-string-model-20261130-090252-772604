"""Calibration of Model A to an empirical correlation surface (Sec. III.C.1,
Sec. IV.B). Joint estimation of clock scales psi_c, tensions k_c and the
coupling matrix Q by minimizing the typical error Sigma of Eq. 45.

Custom implementation of the paper's calibration recipe; `scipy.optimize` with
method="Nelder-Mead" supplies the simplex optimizer named in the methodology.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from src import string_model as sm


def neutral_factor_proxy(
    yield_changes: dict[str, np.ndarray],
    tenors_by_country: dict[str, np.ndarray],
    psi_by_country: dict[str, float],
    countries: list[str],
    z_support: tuple[float, float],
) -> np.ndarray:
    """Empirical neutral factor r_hat_c(t): volatility-standardized yield
    changes interpolated in latent maturity and averaged over the common
    latent support [z_-, z_+] (methodology step 4, Sec. IV.B init).

    `yield_changes[c]` is an array of shape (T, n_bonds_c).
    Returns an array of shape (T, n_countries).
    """
    z_lo, z_hi = z_support
    T = next(iter(yield_changes.values())).shape[0]
    factors = np.zeros((T, len(countries)))
    for idx, c in enumerate(countries):
        dy = yield_changes[c]
        vol = dy.std(axis=0, ddof=1)
        vol = np.where(vol > 0, vol, 1.0)
        standardized = dy / vol
        z_obs = sm.country_clock(tenors_by_country[c], psi_by_country[c])
        order = np.argsort(z_obs)
        z_sorted, dy_sorted = z_obs[order], standardized[:, order]
        grid = np.linspace(z_lo, z_hi, 25)
        interp = np.vstack([np.interp(grid, z_sorted, dy_sorted[t]) for t in range(T)])
        factors[:, idx] = interp.mean(axis=1)
    return factors


def initial_Q_from_neutral_factors(neutral_factors: np.ndarray, n_countries: int) -> np.ndarray:
    """Q_hat = N_c * Cr^{-1/2} / tr(Cr^{-1/2}) (methodology step 4, isotropic
    source covariance of Model A).
    """
    Cr = np.cov(neutral_factors, rowvar=False)
    Cr = Cr + 1e-8 * np.eye(n_countries)
    eigval, eigvec = np.linalg.eigh(Cr)
    eigval = np.clip(eigval, 1e-10, None)
    Cr_inv_sqrt = eigvec @ np.diag(eigval ** -0.5) @ eigvec.T
    Q = n_countries * Cr_inv_sqrt / np.trace(Cr_inv_sqrt)
    return Q


def pack_params(psi: dict[str, float], k: dict[str, float], Q: np.ndarray, countries: list[str]) -> np.ndarray:
    psi_v = np.log([psi[c] for c in countries])  # log to keep psi_c > 0
    k_v = np.log([k[c] for c in countries])  # log to keep k_c > 0
    q_v = sm.q_to_cholesky_params(Q)
    return np.concatenate([psi_v, k_v, q_v])


def unpack_params(x: np.ndarray, countries: list[str]) -> tuple[dict[str, float], dict[str, float], np.ndarray]:
    n = len(countries)
    psi_v, k_v, q_v = x[:n], x[n:2 * n], x[2 * n:]
    psi = {c: float(np.exp(psi_v[i])) for i, c in enumerate(countries)}
    k = {c: float(np.exp(k_v[i])) for i, c in enumerate(countries)}
    Q = sm.cholesky_to_Q(q_v, n)
    return psi, k, Q


def calibrate_model_a(
    rho_emp: np.ndarray,
    labels: list[tuple[str, float]],
    countries: list[str],
    m: int,
    z_max: float,
    psi0: dict[str, float],
    k0: dict[str, float],
    Q0: np.ndarray,
    fit_mask: np.ndarray | None = None,
    maxiter: int = 500,
    n_restarts: int = 1,
    seed: int = 0,
    dt: float = 1.0,
    tau: float = 1.0,
) -> dict:
    """Jointly fit psi_c, k_c and Q minimizing the typical error Sigma (Eq. 45).

    `labels` fixes the bond ordering of `rho_emp` and must match the tenors
    used to rebuild the observation operator at every evaluation.
    Returns a dict with keys: psi, k, Q, sigma, rho_model, residuals, bias,
    n_eval, success.
    """
    tenors_by_country = {c: np.array([t for (cc, t) in labels if cc == c]) for c in countries}
    n_b = len(labels)
    if fit_mask is None:
        fit_mask = ~np.eye(n_b, dtype=bool)
        fit_mask = np.triu(fit_mask)

    def loss(x: np.ndarray) -> float:
        psi, k, Q = unpack_params(x, countries)
        rho_model, _, _ = sm.model_a_correlation(
            psi, k, Q, tenors_by_country, countries, m, z_max, dt=dt, tau=tau
        )
        sigma, _, _ = sm.typical_error(rho_model, rho_emp, fit_mask)
        return sigma

    rng = np.random.default_rng(seed)
    x0 = pack_params(psi0, k0, Q0, countries)
    best = None
    for r in range(n_restarts):
        x_start = x0 if r == 0 else x0 + rng.normal(scale=0.05, size=x0.shape)
        res = minimize(
            loss, x_start, method="Nelder-Mead",
            options={"maxiter": maxiter, "xatol": 1e-5, "fatol": 1e-7, "adaptive": True},
        )
        if best is None or res.fun < best.fun:
            best = res
    psi, k, Q = unpack_params(best.x, countries)
    rho_model, _, _ = sm.model_a_correlation(psi, k, Q, tenors_by_country, countries, m, z_max, dt=dt, tau=tau)
    sigma, residuals, bias = sm.typical_error(rho_model, rho_emp, fit_mask)
    return {
        "psi": psi, "k": k, "Q": Q, "sigma": float(sigma), "bias": float(bias),
        "rho_model": rho_model, "residuals": residuals, "n_eval": int(best.nfev),
        "success": bool(best.success),
    }
