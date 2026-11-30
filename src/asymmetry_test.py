"""Ordered-block asymmetry test for cross-country yield-change correlation
matrices (Appendix B). Stationary block-bootstrap with Romano-Wolf (2005)
step-down familywise error control.

Uses `arch.bootstrap.StationaryBootstrap` for the resampling (the block-length
selection is set from the automatic rule of Politis and White (2004) with the
Patton et al. (2009) correction, as named in Appendix B.1); the Fisher
transform and Romano-Wolf step-down are custom implementations following
Appendix B.2 (no standard library provides this familywise step-down test).
"""
from __future__ import annotations

import numpy as np
from arch.bootstrap import StationaryBootstrap


def cross_correlation_matrix(y_fr: np.ndarray, y_it: np.ndarray) -> np.ndarray:
    """Pearson cross-correlation rho(Y_FR,i, Y_IT,j) for every (i, j), fully
    vectorized (`scipy.stats.pearsonr` in a double loop over cells is the
    bottleneck of the bootstrap and is avoided here).
    """
    T = y_fr.shape[0]
    zf = (y_fr - y_fr.mean(axis=0)) / y_fr.std(axis=0, ddof=1)
    zi = (y_it - y_it.mean(axis=0)) / y_it.std(axis=0, ddof=1)
    return (zf.T @ zi) / (T - 1)


def fisher_asymmetry_matrix(
    y_fr: np.ndarray, y_it: np.ndarray
) -> np.ndarray:
    """Delta_ij = atanh(rho(Y_FR,i, Y_IT,j)) - atanh(rho(Y_FR,j, Y_IT,i)) for
    all pairs i<j of the n common tenors (methodology step 4). `y_fr`, `y_it`
    have shape (T, n) with matching tenor order.

    Returns an n x n antisymmetric matrix Delta (Delta_ji = -Delta_ij), zero
    on the diagonal.
    """
    rho = cross_correlation_matrix(y_fr, y_it)
    z = np.arctanh(np.clip(rho, -0.999999, 0.999999))
    return z - z.T


def _cell_pairs(n: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def block_bootstrap_test(
    y_fr: np.ndarray,
    y_it: np.ndarray,
    n_bootstrap: int,
    block_length: float,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Stationary-bootstrap Romano-Wolf test of the global null Delta_ij = 0
    for all distinct tenor pairs i<j (Appendix B.1-B.2).

    Returns a dict with per-cell Z statistics, p-values, Romano-Wolf rejections,
    and the global statistics T2, Tmax with their bootstrap p-values.
    """
    n = y_fr.shape[1]
    pairs = _cell_pairs(n)
    n_pairs = len(pairs)
    Delta = fisher_asymmetry_matrix(y_fr, y_it)
    delta_obs = np.array([Delta[i, j] for i, j in pairs])

    joint = np.hstack([y_fr, y_it])  # bootstrap jointly across all bonds
    bs = StationaryBootstrap(block_length, joint, seed=seed)
    delta_boot = np.empty((n_bootstrap, n_pairs))
    b = 0
    for data in bs.bootstrap(n_bootstrap):
        sample = data[0][0]
        yf, yi = sample[:, :n], sample[:, n:]
        D = fisher_asymmetry_matrix(yf, yi)
        delta_boot[b] = [D[i, j] for i, j in pairs]
        b += 1
        if b >= n_bootstrap:
            break

    sigma_star = delta_boot.std(axis=0, ddof=1)
    sigma_star = np.where(sigma_star > 0, sigma_star, 1e-12)
    z_obs = delta_obs / sigma_star
    z_star = (delta_boot - delta_obs[None, :]) / sigma_star[None, :]  # centered replicates

    p_cell = (1 + np.sum(np.abs(z_star) >= np.abs(z_obs)[None, :], axis=0)) / (n_bootstrap + 1)

    T2_obs = float(np.sum(z_obs ** 2))
    Tmax_obs = float(np.max(np.abs(z_obs)))
    T2_star = np.sum(z_star ** 2, axis=1)
    Tmax_star = np.max(np.abs(z_star), axis=1)
    p_T2 = (1 + np.sum(T2_star >= T2_obs)) / (n_bootstrap + 1)
    p_Tmax = (1 + np.sum(Tmax_star >= Tmax_obs)) / (n_bootstrap + 1)

    rejected = romano_wolf_stepdown(z_obs, z_star, alpha)

    return {
        "pairs": pairs, "delta_obs": delta_obs, "z_obs": z_obs, "p_cell": p_cell,
        "T2_obs": T2_obs, "Tmax_obs": Tmax_obs, "p_T2": p_T2, "p_Tmax": p_Tmax,
        "T2_star": T2_star, "Tmax_star": Tmax_star, "rejected": rejected,
        "n_rejected": int(rejected.sum()), "n_pairs": n_pairs,
    }


def romano_wolf_stepdown(z_obs: np.ndarray, z_star: np.ndarray, alpha: float) -> np.ndarray:
    """Romano-Wolf (2005) step-down procedure (Appendix B.2).

    At each step, compute the (1-alpha) quantile of max|Z*_ij| over the
    remaining unrejected cells across all bootstrap replications; reject cells
    whose observed |Z_ij| exceeds this threshold; repeat until no further
    rejection occurs.
    """
    n_pairs = z_obs.shape[0]
    rejected = np.zeros(n_pairs, dtype=bool)
    remaining = np.ones(n_pairs, dtype=bool)
    while True:
        idx = np.where(remaining)[0]
        if idx.size == 0:
            break
        max_abs = np.max(np.abs(z_star[:, idx]), axis=1)
        threshold = np.quantile(max_abs, 1 - alpha)
        newly = idx[np.abs(z_obs[idx]) > threshold]
        if newly.size == 0:
            break
        rejected[newly] = True
        remaining[newly] = False
    return rejected
