"""Model A (latent-native) multi-country elastic string model.

Implements the continuous-field theory and its discretization described in
Sec. III (model) and Sec. III.C.1 (discretization) of "Bond yield dynamics: a
multi-country multi-horizon string model" (Ruelloux, 2026):

* country clock z_c(theta) = psi_c * log(1 + theta / psi_c);
* drift operator M_z = Q (kron) I_m + K (kron) L_grid (discrete Neumann
  Laplacian, Eq. 28);
* exact finite-window covariance via the Lyapunov equation and the window
  function Phi_{Delta t, tau}(M) = Delta t * M^{-1} + tau * M^{-2} [e^{-Delta t
  M / tau} - I] (Eq. 37 in the methodology summary);
* observation operator O_A(psi) mapping the shared latent grid to the
  observed bond tenors by linear interpolation.

Custom implementation (no portfolio/GARCH/HMM library covers a multi-country
elastic-string field model); `scipy.linalg` supplies the Lyapunov solver and
matrix exponential used below.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov

# 2D is normalized to 1 throughout: correlations (the only quantity compared
# with data) are invariant to the overall diffusion scale D, so D=1/2 is fixed
# by convention (not a paper value) and the noise term 2D*Delta t is written
# simply as Delta t * diag(eps).
TWO_D = 1.0


def country_clock(theta: np.ndarray, psi: float) -> np.ndarray:
    """Latent maturity z_c(theta) = psi * log(1 + theta/psi)."""
    return psi * np.log1p(np.asarray(theta, dtype=float) / psi)


def inverse_clock(z: np.ndarray, psi: float) -> np.ndarray:
    """Physical tenor theta = psi * (exp(z/psi) - 1), the inverse clock map."""
    return psi * (np.expm1(np.asarray(z, dtype=float) / psi))


def neumann_laplacian(m: int, dz: float) -> np.ndarray:
    """Discrete Neumann Laplacian L_grid on m nodes (methodology Eq. 28).

    Interior rows: (2 a_n - a_{n-1} - a_{n+1}) / dz^2.
    Reflecting boundary conditions a_0 = a_2, a_{m+1} = a_{m-1} fold the first
    and last rows into [2, -2, 0, ...] / dz^2 and [..., 0, -2, 2] / dz^2.
    """
    L = np.zeros((m, m))
    idx = np.arange(m)
    L[idx[1:-1], idx[1:-1]] = 2.0
    L[idx[1:-1], idx[:-2]] = -1.0
    L[idx[1:-1], idx[2:]] = -1.0
    L[0, 0] = 2.0
    L[0, 1] = -2.0
    L[-1, -1] = 2.0
    L[-1, -2] = -2.0
    return L / dz**2


def build_latent_grid(m: int, z_max: float) -> tuple[np.ndarray, float]:
    """Regular latent grid of m nodes on [0, z_max], spacing dz = z_max/(m-1)."""
    dz = z_max / (m - 1)
    z_grid = np.linspace(0.0, z_max, m)
    return z_grid, dz


def build_K(k_by_country: dict[str, float], countries: list[str]) -> np.ndarray:
    """Diagonal tension matrix K = diag(k_1, ..., k_{N_c})."""
    return np.diag([k_by_country[c] for c in countries])


def build_source_loading(n_countries: int, m: int) -> np.ndarray:
    """Source loading J = I_{N_c} kron diag(2, 1, ..., 1): doubled short-end weight."""
    j_nat = np.ones(m)
    j_nat[0] = 2.0
    return np.kron(np.eye(n_countries), np.diag(j_nat))


def cholesky_to_Q(chol_params: np.ndarray, n_countries: int) -> np.ndarray:
    """Build Q = L L^T rescaled so that tr(Q) = n_countries, L lower-triangular.

    `chol_params` holds the n_countries*(n_countries+1)/2 free entries of L in
    row-major lower-triangular order; diagonal entries are exponentiated to
    stay positive.
    """
    L = np.zeros((n_countries, n_countries))
    k = 0
    for i in range(n_countries):
        for j in range(i + 1):
            val = chol_params[k]
            L[i, j] = np.exp(val) if i == j else val
            k += 1
    Q = L @ L.T
    Q *= n_countries / np.trace(Q)
    return Q


def q_to_cholesky_params(Q: np.ndarray) -> np.ndarray:
    """Inverse of `cholesky_to_Q` used to initialize the optimizer at a given Q."""
    n = Q.shape[0]
    L = np.linalg.cholesky(Q)
    params = []
    for i in range(n):
        for j in range(i + 1):
            params.append(np.log(L[i, i]) if i == j else L[i, j])
    return np.array(params)


def drift_matrix(Q: np.ndarray, K: np.ndarray, L_grid: np.ndarray) -> np.ndarray:
    """M_z = Q (kron) I_m + K (kron) L_grid."""
    m = L_grid.shape[0]
    return np.kron(Q, np.eye(m)) + np.kron(K, L_grid)


def window_function(M: np.ndarray, dt: float, tau: float) -> np.ndarray:
    """Phi_{dt,tau}(M) = dt * M^{-1} + tau * M^{-2} [e^{-dt M / tau} - I]."""
    Minv = np.linalg.inv(M)
    Minv2 = Minv @ Minv
    expo = expm(-dt * M / tau) - np.eye(M.shape[0])
    return dt * Minv + tau * (Minv2 @ expo)


def field_covariance(M: np.ndarray, B: np.ndarray, dt: float, tau: float) -> np.ndarray:
    """Covariance of the integrated raw velocity field over a window dt.

    Solves the Lyapunov equation M X + X M^T = B, then returns
    C_dt = 2D [Phi X + X Phi^T] with 2D = 1 (see TWO_D).
    """
    X = solve_continuous_lyapunov(M, B)
    Phi = window_function(M, dt, tau)
    return TWO_D * (Phi @ X + X @ Phi.T), X


def observation_matrix(
    psi_by_country: dict[str, float],
    tenors_by_country: dict[str, np.ndarray],
    countries: list[str],
    z_grid: np.ndarray,
) -> tuple[np.ndarray, list[tuple[str, float]]]:
    """Observation operator O_A(psi): linear interpolation of the latent field
    at each country's observed physical tenors, mapped through that country's
    clock z_c(theta).

    Returns O (n_bonds x n_countries*m) and the ordered list of (country, tenor)
    bond labels matching O's rows.
    """
    m = len(z_grid)
    rows = []
    labels = []
    for c_idx, c in enumerate(countries):
        psi = psi_by_country[c]
        thetas = tenors_by_country[c]
        z_obs = country_clock(thetas, psi)
        z_obs = np.clip(z_obs, z_grid[0], z_grid[-1])
        for theta, z in zip(thetas, z_obs):
            row = np.zeros(len(countries) * m)
            pos = np.searchsorted(z_grid, z) - 1
            pos = np.clip(pos, 0, m - 2)
            z0, z1 = z_grid[pos], z_grid[pos + 1]
            w1 = 0.0 if z1 == z0 else (z - z0) / (z1 - z0)
            w0 = 1.0 - w1
            row[c_idx * m + pos] = w0
            row[c_idx * m + pos + 1] = w1
            rows.append(row)
            labels.append((c, float(theta)))
    return np.array(rows), labels


def to_correlation(C: np.ndarray) -> np.ndarray:
    """Normalize a covariance matrix to unit-diagonal Pearson correlation."""
    d = np.sqrt(np.clip(np.diag(C), 1e-300, None))
    return C / np.outer(d, d)


def model_a_correlation(
    psi_by_country: dict[str, float],
    k_by_country: dict[str, float],
    Q: np.ndarray,
    tenors_by_country: dict[str, np.ndarray],
    countries: list[str],
    m: int,
    z_max: float,
    dt: float = 1.0,
    tau: float = 1.0,
    noise_eps: np.ndarray | None = None,
) -> tuple[np.ndarray, list[tuple[str, float]], np.ndarray]:
    """Full Model A pipeline: field covariance -> observation -> correlation.

    Without multi-horizon data, Delta t and tau are not separately identified
    (only their ratio matters because correlations are scale-free); the daily
    calibration (exp_2) therefore fixes dt=tau=1 by convention (see
    src/config.py). `noise_eps`, when given, adds bond-specific microstructure
    noise dt * diag(eps) before normalizing (exp_3).

    Returns (correlation matrix, bond labels, observed field covariance).
    """
    z_grid, dz = build_latent_grid(m, z_max)
    L_grid = neumann_laplacian(m, dz)
    K = build_K(k_by_country, countries)
    M = drift_matrix(Q, K, L_grid)
    B = build_source_loading(len(countries), m)
    B = B @ B.T
    C_field, X = field_covariance(M, B, dt, tau)
    O, labels = observation_matrix(psi_by_country, tenors_by_country, countries, z_grid)
    C_obs = O @ C_field @ O.T
    if noise_eps is not None:
        C_obs = C_obs + dt * np.diag(noise_eps)
    rho = to_correlation(C_obs)
    return rho, labels, C_obs


def typical_error(rho_model: np.ndarray, rho_emp: np.ndarray, mask: np.ndarray) -> tuple[float, np.ndarray, float]:
    """Typical error Sigma (Eq. 45): std. dev. of residuals E_ij = rho_model - rho_emp
    over the fitted set `mask` (boolean, upper triangle without the diagonal).

    Returns (Sigma, residuals E restricted to mask, mean residual bias).
    """
    E = (rho_model - rho_emp)[mask]
    bias = E.mean()
    sigma = np.sqrt(np.mean((E - bias) ** 2))
    return sigma, E, bias
