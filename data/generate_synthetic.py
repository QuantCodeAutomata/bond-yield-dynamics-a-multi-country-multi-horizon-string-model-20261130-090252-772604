"""Synthetic ground-truth generator for the multi-country elastic string model.

No real daily-close or one-second intraday sovereign-bond yield feed for the
nine euro-area issuers of Sec. II is available through the QuantX Dataloader
(equity/ETF OHLCV only) or the Massive REST API (whose fixed-income coverage
is limited to the single-issuer U.S. Treasury par curve, not euro-area
sovereign bonds at daily or one-second frequency); see
`results/RESULTS.md`, "Deviations from the paper" for the corresponding live
API checks. All experiments therefore calibrate and test the model on data
simulated from a known ground-truth instance of Model A itself, which lets
every experiment validate the implementation (sign, parameter recovery,
properties stated in the paper) against a known answer.

Daily panels are drawn directly from the model's implied single-window
covariance (Sec. III.C.1): because non-overlapping daily changes under the
model are exactly multivariate Gaussian with covariance C_obs_Delta_t, no
path simulation is needed to reproduce the cross-sectional (contemporaneous)
correlation structure that the daily experiments (exp_1, exp_2, exp_4) test.

Intraday paths (exp_3) require an explicit continuous-time simulation because
the Epps effect is a statement about the serial build-up of correlation
across sampling horizons, which a single-window covariance cannot produce:
the velocity field A is simulated as an exact discrete-time
Ornstein-Uhlenbeck process (stationary covariance from the Lyapunov equation
already used for calibration), and the observed yield level is this field's
cumulative (trapezoidal) integral plus independent bond-specific Brownian
microstructure noise with rate eps_i, matching Cov(Delta Y_obs) = C_obs_Delta_t
+ Delta_t * diag(eps) used in `src/string_model.model_a_correlation`.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from src import string_model as sm


def assign_tenors(
    countries: list[str],
    bonds_per_country: dict[str, int],
    tenor_range: dict[str, tuple[int, int]],
) -> dict[str, np.ndarray]:
    """Evenly log-spaced integer-year tenors per country spanning its paper
    tenor range, with the requested bond count (data_requirements: tenors are
    integer years, counts and ranges per country taken from Sec. II/Fig. 4).
    """
    tenors = {}
    for c in countries:
        lo, hi = tenor_range[c]
        n = bonds_per_country[c]
        raw = np.unique(np.round(np.geomspace(lo, hi, n)).astype(int))
        # geomspace rounding can collapse near-duplicate short tenors; pad up
        while raw.size < n:
            raw = np.unique(np.concatenate([raw, [raw.max() + 1]]))
        tenors[c] = raw[:n].astype(float)
    return tenors


def true_coupling_matrix(countries: list[str], seed: int, softest_fraction: float) -> np.ndarray:
    """Synthetic nine-country ground-truth coupling (precision) matrix Q, not a
    paper value: shares the paper's qualitative spectral shape (Sec. IV.B) of
    one much softer "common level" eigenvalue (along the equal-weight vector)
    well separated from larger "spread" eigenvalues, normalized to tr(Q) =
    n_countries (src/string_model.cholesky_to_Q convention). `softest_fraction`
    sets the softest eigenvalue relative to the next smallest (loosely near the
    paper's reported ~35x ratio, see src/config.TRUE_Q_SOFTEST_EIGENVALUE_FRACTION).
    """
    n = len(countries)
    rng = np.random.default_rng(seed)
    ones = np.ones((n, 1)) / np.sqrt(n)
    random_mat = rng.standard_normal((n, n))
    random_mat[:, [0]] = ones
    basis, _ = np.linalg.qr(random_mat)
    if np.dot(basis[:, 0], ones[:, 0]) < 0:
        basis[:, 0] *= -1
    other_eigs = np.sort(rng.uniform(0.6, 1.8, size=n - 1))[::-1]
    softest = other_eigs.min() * softest_fraction
    eigvals = np.concatenate([[softest], other_eigs])
    Q = basis @ np.diag(eigvals) @ basis.T
    Q = 0.5 * (Q + Q.T)
    Q *= n / np.trace(Q)
    return Q


def daily_panel_from_model(
    psi_by_country: dict[str, float],
    k_by_country: dict[str, float],
    Q: np.ndarray,
    tenors_by_country: dict[str, np.ndarray],
    countries: list[str],
    m: int,
    z_max: float,
    n_days: int,
    seed: int = 0,
) -> tuple[np.ndarray, list[tuple[str, float]]]:
    """Draw `n_days` iid daily yield-change vectors from the model's implied
    daily covariance C_obs (dt=tau=1 convention, src/config.py).

    Returns (changes of shape (n_days, n_bonds), bond labels).
    """
    _, labels, C_obs = sm.model_a_correlation(
        psi_by_country, k_by_country, Q, tenors_by_country, countries, m, z_max, dt=1.0, tau=1.0
    )
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(C_obs + 1e-12 * np.eye(C_obs.shape[0]))
    z = rng.standard_normal((n_days, C_obs.shape[0]))
    changes = z @ L.T
    return changes, labels


def simulate_intraday_path(
    psi_by_country: dict[str, float],
    k_by_country: dict[str, float],
    Q: np.ndarray,
    tau_seconds: float,
    eps_by_bond: np.ndarray,
    tenors_by_country: dict[str, np.ndarray],
    countries: list[str],
    m: int,
    z_max: float,
    n_seconds: int,
    seed: int = 0,
) -> tuple[np.ndarray, list[tuple[str, float]]]:
    """Exact discrete-time simulation of the velocity field A as a stationary
    Ornstein-Uhlenbeck process with generator M/tau and stationary covariance
    X solving the Lyapunov equation M X + X M^T = B (Sec. III.C.1), then
    integrates it (trapezoidal rule) into an observed one-second yield path
    with added bond-specific Brownian microstructure noise of rate eps_i.

    Returns (observed yield levels of shape (n_seconds + 1, n_bonds), labels).
    """
    z_grid, dz = sm.build_latent_grid(m, z_max)
    L_grid = sm.neumann_laplacian(m, dz)
    K = sm.build_K(k_by_country, countries)
    M = sm.drift_matrix(Q, K, L_grid)
    J = sm.build_source_loading(len(countries), m)
    B = J @ J.T
    from scipy.linalg import solve_continuous_lyapunov
    X = solve_continuous_lyapunov(M, B)

    h = 1.0  # one-second step
    P = expm(-M * h / tau_seconds)
    Sigma_h = X - P @ X @ P.T
    Sigma_h = 0.5 * (Sigma_h + Sigma_h.T) + 1e-10 * np.eye(X.shape[0])
    L_noise = np.linalg.cholesky(Sigma_h)

    O, labels = sm.observation_matrix(psi_by_country, tenors_by_country, countries, z_grid)
    n_grid = X.shape[0]
    n_bonds = O.shape[0]

    rng = np.random.default_rng(seed)
    A = rng.multivariate_normal(np.zeros(n_grid), X)  # start at stationarity
    Y_grid = np.zeros(n_grid)
    Y_path = np.zeros((n_seconds + 1, n_grid))
    Y_path[0] = Y_grid
    for t in range(n_seconds):
        z = rng.standard_normal(n_grid)
        A_next = P @ A + L_noise @ z
        Y_grid = Y_grid + 0.5 * (A + A_next) * h
        Y_path[t + 1] = Y_grid
        A = A_next

    Y_obs_field = Y_path @ O.T  # (n_seconds+1, n_bonds)
    noise_increments = rng.standard_normal((n_seconds, n_bonds)) * np.sqrt(eps_by_bond * h)
    noise_path = np.vstack([np.zeros(n_bonds), np.cumsum(noise_increments, axis=0)])
    return Y_obs_field + noise_path, labels
