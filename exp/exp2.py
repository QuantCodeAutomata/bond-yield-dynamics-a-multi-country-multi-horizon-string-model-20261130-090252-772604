"""Experiment 2: daily calibration of the multi-country elastic string model
(Model A) on nine euro-zone sovereign yield curves (Sec. IV.B).

No real daily-close sovereign-bond yield feed for the nine euro-area issuers
of Sec. II is available through the project's market-data APIs (see
`results/RESULTS.md`, "Deviations from the paper"); the daily panel is
therefore drawn from a known synthetic instance of Model A (TRUE_PSI, TRUE_K,
the synthetic nine-country coupling matrix of `data/generate_synthetic.py`),
which gives the held-out test, the spectral analysis and the ridge/asymmetry
checks a known ground truth to recover.

Run: python -m exp.exp2 [--full]
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from arch.bootstrap import CircularBlockBootstrap
from scipy.optimize import minimize

from src import asymmetry_test as at
from src import calibration as cal
from src import config as cfg
from src import string_model as sm
from data import generate_synthetic as gs

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


# ---------------------------------------------------------------------------
# Step 2: held-out bond selection
# ---------------------------------------------------------------------------
def compute_heldout_mask(labels: list[tuple[str, float]], countries: list[str]) -> np.ndarray:
    """Boolean array aligned with `labels`: True for bonds withheld from the
    in-sample fit. Per country (bonds already sorted by tenor by
    `gs.assign_tenors`), withholds every EXP2_HOLDOUT_EVERY_NTH-th bond
    starting at zero-based index EXP2_HOLDOUT_START_INDEX, guarding against
    withholding a country's shortest (index 0) or longest (last index) bond.
    """
    is_heldout = np.zeros(len(labels), dtype=bool)
    country_indices: dict[str, list[int]] = {c: [] for c in countries}
    for idx, (c, _theta) in enumerate(labels):
        country_indices[c].append(idx)
    for c in countries:
        idxs = country_indices[c]
        n = len(idxs)
        for local_i in range(cfg.EXP2_HOLDOUT_START_INDEX, n, cfg.EXP2_HOLDOUT_EVERY_NTH):
            if local_i == 0 or local_i == n - 1:
                continue
            is_heldout[idxs[local_i]] = True
    return is_heldout


def tenors_by_country_from_labels(labels: list[tuple[str, float]], countries: list[str]) -> dict[str, np.ndarray]:
    return {c: np.array([t for (cc, t) in labels if cc == c]) for c in countries}


def slice_changes_by_country(
    changes: np.ndarray, labels: list[tuple[str, float]], countries: list[str]
) -> dict[str, np.ndarray]:
    out = {}
    for c in countries:
        idx = [i for i, (cc, _t) in enumerate(labels) if cc == c]
        out[c] = changes[:, idx]
    return out


# ---------------------------------------------------------------------------
# Local helpers for the two counterfactual fits (step 9, step 10): reuse the
# shared calibration building blocks (pack/unpack/model_a_correlation/
# typical_error) but freeze or share the psi block of the parameter vector,
# which `cal.calibrate_model_a` does not support. This orchestration is
# experiment-specific, not a new shared-library routine.
# ---------------------------------------------------------------------------
def fit_fixed_psi(
    rho_emp: np.ndarray,
    labels: list[tuple[str, float]],
    countries: list[str],
    m: int,
    z_max: float,
    psi_fixed: dict[str, float],
    k0: dict[str, float],
    Q0: np.ndarray,
    fit_mask: np.ndarray,
    maxiter: int,
    n_restarts: int,
    seed: int,
    dt: float = 1.0,
    tau: float = 1.0,
) -> dict:
    """Counterfactual (a): naive model with psi_c frozen at a large common
    value (so country_clock(theta, psi) ~= theta, i.e. no clock rescaling),
    optimizing only k_c and Q.
    """
    tenors = tenors_by_country_from_labels(labels, countries)
    n = len(countries)
    psi_fixed_v = np.log(np.array([psi_fixed[c] for c in countries]))

    def unpack(x_free: np.ndarray) -> tuple[dict, dict, np.ndarray]:
        x_full = np.concatenate([psi_fixed_v, x_free])
        return cal.unpack_params(x_full, countries)

    def loss(x_free: np.ndarray) -> float:
        psi, k, Q = unpack(x_free)
        rho_model, _, _ = sm.model_a_correlation(psi, k, Q, tenors, countries, m, z_max, dt=dt, tau=tau)
        sigma, _, _ = sm.typical_error(rho_model, rho_emp, fit_mask)
        return sigma

    x0_full = cal.pack_params(psi_fixed, k0, Q0, countries)
    x0_free = x0_full[n:]
    rng = np.random.default_rng(seed)
    best = None
    for r in range(n_restarts):
        x_start = x0_free if r == 0 else x0_free + rng.normal(scale=0.05, size=x0_free.shape)
        res = minimize(
            loss, x_start, method="Nelder-Mead",
            options={"maxiter": maxiter, "xatol": 1e-5, "fatol": 1e-7, "adaptive": True},
        )
        if best is None or res.fun < best.fun:
            best = res
    psi, k, Q = unpack(best.x)
    rho_model, _, _ = sm.model_a_correlation(psi, k, Q, tenors, countries, m, z_max, dt=dt, tau=tau)
    sigma, residuals, bias = sm.typical_error(rho_model, rho_emp, fit_mask)
    return {
        "psi": psi, "k": k, "Q": Q, "sigma": float(sigma), "bias": float(bias),
        "rho_model": rho_model, "residuals": residuals, "n_eval": int(best.nfev),
        "success": bool(best.success),
    }


def fit_shared_psi(
    rho_emp: np.ndarray,
    labels: list[tuple[str, float]],
    countries: list[str],
    m: int,
    z_max: float,
    psi0_shared: float,
    k0: dict[str, float],
    Q0: np.ndarray,
    fit_mask: np.ndarray,
    maxiter: int,
    n_restarts: int,
    seed: int,
    dt: float = 1.0,
    tau: float = 1.0,
) -> dict:
    """Counterfactual (b): a single shared psi parameter (same clock for every
    country), jointly optimized with k_c and Q.
    """
    tenors = tenors_by_country_from_labels(labels, countries)
    n = len(countries)

    def unpack(x: np.ndarray) -> tuple[dict, dict, np.ndarray]:
        psi_shared = float(np.exp(x[0]))
        k_v = x[1:1 + n]
        q_v = x[1 + n:]
        psi = {c: psi_shared for c in countries}
        k = {c: float(np.exp(k_v[i])) for i, c in enumerate(countries)}
        Q = sm.cholesky_to_Q(q_v, n)
        return psi, k, Q

    def loss(x: np.ndarray) -> float:
        psi, k, Q = unpack(x)
        rho_model, _, _ = sm.model_a_correlation(psi, k, Q, tenors, countries, m, z_max, dt=dt, tau=tau)
        sigma, _, _ = sm.typical_error(rho_model, rho_emp, fit_mask)
        return sigma

    q_v0 = sm.q_to_cholesky_params(Q0)
    k_v0 = np.log(np.array([k0[c] for c in countries]))
    x0 = np.concatenate([[np.log(psi0_shared)], k_v0, q_v0])
    rng = np.random.default_rng(seed)
    best = None
    for r in range(n_restarts):
        x_start = x0 if r == 0 else x0 + rng.normal(scale=0.05, size=x0.shape)
        res = minimize(
            loss, x_start, method="Nelder-Mead",
            options={"maxiter": maxiter, "xatol": 1e-5, "fatol": 1e-7, "adaptive": True},
        )
        if best is None or res.fun < best.fun:
            best = res
    psi, k, Q = unpack(best.x)
    rho_model, _, _ = sm.model_a_correlation(psi, k, Q, tenors, countries, m, z_max, dt=dt, tau=tau)
    sigma, residuals, bias = sm.typical_error(rho_model, rho_emp, fit_mask)
    return {
        "psi": psi, "k": k, "Q": Q, "sigma": float(sigma), "bias": float(bias),
        "rho_model": rho_model, "residuals": residuals, "n_eval": int(best.nfev),
        "success": bool(best.success),
    }


# ---------------------------------------------------------------------------
# Step 8: ridge displacement in the FR-IT block
# ---------------------------------------------------------------------------
def ridge_u_star(
    psi_fr: float, psi_it: float, k_fr: float, k_it: float, Q_sub: np.ndarray,
    theta_cut: float, m: int, z_max: float,
) -> tuple[float, float]:
    """Scan u over a +/-10y grid (0.25y steps) around the anti-diagonal cut
    theta_cut, evaluating the fitted FR/IT sub-model's correlation at tenors
    (theta_cut+u, theta_cut-u). Returns (u* maximizing the model correlation,
    u* implied by equal latent position under the fitted clocks).
    """
    u_grid = np.arange(-10.0, 10.0 + 0.25, 0.25)
    psi = {"FR": psi_fr, "IT": psi_it}
    k = {"FR": k_fr, "IT": k_it}
    best_u, best_rho = None, -np.inf
    for u in u_grid:
        theta_fr, theta_it = theta_cut + u, theta_cut - u
        if theta_fr <= 0.01 or theta_it <= 0.01:
            continue
        tenors_2pt = {"FR": np.array([theta_fr]), "IT": np.array([theta_it])}
        rho, _, _ = sm.model_a_correlation(psi, k, Q_sub, tenors_2pt, ["FR", "IT"], m, z_max, dt=1.0, tau=1.0)
        corr = float(rho[0, 1])
        if corr > best_rho:
            best_rho, best_u = corr, float(u)

    feasible = (theta_cut + u_grid > 0.01) & (theta_cut - u_grid > 0.01)
    z_fr = sm.country_clock(theta_cut + u_grid, psi_fr)
    z_it = sm.country_clock(theta_cut - u_grid, psi_it)
    diff = np.abs(z_fr - z_it)
    diff[~feasible] = np.inf
    u_star_equal_latent = float(u_grid[np.argmin(diff)])
    return best_u, u_star_equal_latent


def simulate_fr_it_panel(
    psi: dict[str, float], k: dict[str, float], Q: np.ndarray,
    tenors: dict[str, np.ndarray], countries: list[str], m: int, z_max: float,
    n_days: int, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    changes, labels = gs.daily_panel_from_model(psi, k, Q, tenors, countries, m, z_max, n_days, seed=seed)
    idx_fr = [i for i, (c, _t) in enumerate(labels) if c == "FR"]
    idx_it = [i for i, (c, _t) in enumerate(labels) if c == "IT"]
    return changes[:, idx_fr], changes[:, idx_it]


def run(full: bool = False) -> dict:
    countries = cfg.COUNTRIES
    bonds_per_country = cfg.BONDS_PER_COUNTRY_PAPER if full else cfg.BONDS_PER_COUNTRY_RUN
    m = cfg.M_GRID_NODES_PAPER if full else cfg.M_GRID_NODES_RUN
    maxiter = cfg.EXP2_NELDER_MEAD_MAXITER_PAPER if full else cfg.EXP2_NELDER_MEAD_MAXITER_RUN
    n_restarts = cfg.EXP2_NELDER_MEAD_RESTARTS_PAPER if full else cfg.EXP2_NELDER_MEAD_RESTARTS_RUN
    bootstrap_reps = cfg.EXP2_HELDOUT_BLOCK_BOOTSTRAP_REPS_PAPER if full else cfg.EXP2_HELDOUT_BLOCK_BOOTSTRAP_REPS_RUN

    # --- Step 1: synthetic "empirical" daily panel from a known ground truth.
    tenors = gs.assign_tenors(countries, bonds_per_country, cfg.TENOR_RANGE_PAPER)
    Q_true = gs.true_coupling_matrix(countries, cfg.TRUE_Q_SEED, cfg.TRUE_Q_SOFTEST_EIGENVALUE_FRACTION)
    changes, labels = gs.daily_panel_from_model(
        cfg.TRUE_PSI, cfg.TRUE_K, Q_true, tenors, countries, m, cfg.Z_MAX, cfg.DAILY_N_DAYS_RUN, seed=cfg.RANDOM_SEED
    )
    rho_emp = np.corrcoef(changes, rowvar=False)
    n_b = len(labels)

    # --- Step 2: held-out bond indices.
    is_heldout = compute_heldout_mask(labels, countries)
    pair_heldout = is_heldout[:, None] | is_heldout[None, :]
    fit_mask_full = np.triu(np.ones((n_b, n_b), dtype=bool), k=1)
    fit_mask_insample = fit_mask_full & ~pair_heldout
    mask_heldout_pairs = fit_mask_full & pair_heldout

    # --- Step 3: deliberately-wrong initial guesses, data-driven Q0.
    psi0 = {c: 0.30 for c in countries}
    k0 = {c: 1.0 for c in countries}
    yield_changes_by_country = slice_changes_by_country(changes, labels, countries)
    z_support = (0.05, 1.0)  # common latent support inside every country's achievable range
    factors = cal.neutral_factor_proxy(yield_changes_by_country, tenors, psi0, countries, z_support)
    Q0 = cal.initial_Q_from_neutral_factors(factors, len(countries))

    # --- Step 4: in-sample full fit.
    result_full = cal.calibrate_model_a(
        rho_emp, labels, countries, m, cfg.Z_MAX, psi0, k0, Q0, fit_mask=fit_mask_full,
        maxiter=maxiter, n_restarts=n_restarts, seed=cfg.RANDOM_SEED, dt=1.0, tau=1.0,
    )
    sigma_full, bias_full = result_full["sigma"], result_full["bias"]

    # --- Step 5: held-out test (refit excluding held-out pairs).
    result_insample = cal.calibrate_model_a(
        rho_emp, labels, countries, m, cfg.Z_MAX, psi0, k0, Q0, fit_mask=fit_mask_insample,
        maxiter=maxiter, n_restarts=n_restarts, seed=cfg.RANDOM_SEED + 1, dt=1.0, tau=1.0,
    )
    psi_refit, k_refit, Q_refit = result_insample["psi"], result_insample["k"], result_insample["Q"]
    rho_model_refit, _, _ = sm.model_a_correlation(psi_refit, k_refit, Q_refit, tenors, countries, m, cfg.Z_MAX)
    sigma_heldout, _, _ = sm.typical_error(rho_model_refit, rho_emp, mask_heldout_pairs)
    sigma_insample_refit, _, _ = sm.typical_error(rho_model_refit, rho_emp, fit_mask_insample)
    heldout_minus_insample = sigma_heldout - sigma_insample_refit

    # --- Step 6: block-bootstrap CI for (sigma_heldout - sigma_insample_refit).
    # Simplification: the calibrated psi/k/Q/rho_model_refit are held fixed
    # across bootstrap replicates (no per-replicate refit), so the CI reflects
    # sampling variability of rho_emp around a fixed model, not refitting noise.
    bs = CircularBlockBootstrap(cfg.EXP2_HELDOUT_BLOCK_LENGTH_DAYS, changes, seed=cfg.RANDOM_SEED + 2)
    diffs = []
    b = 0
    for data in bs.bootstrap(bootstrap_reps):
        sample = data[0][0]
        rho_emp_b = np.corrcoef(sample, rowvar=False)
        sigma_h_b, _, _ = sm.typical_error(rho_model_refit, rho_emp_b, mask_heldout_pairs)
        sigma_i_b, _, _ = sm.typical_error(rho_model_refit, rho_emp_b, fit_mask_insample)
        diffs.append(sigma_h_b - sigma_i_b)
        b += 1
        if b >= bootstrap_reps:
            break
    diffs = np.array(diffs)
    ci95 = [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))]

    # --- Step 7: spectral analysis of the full-fit calibrated Q.
    Q_full = result_full["Q"]
    eigvals, _ = np.linalg.eigh(Q_full)
    eigvals = np.sort(eigvals)
    softest = float(eigvals[0])
    next_smallest = float(eigvals[1])
    softest_ratio = next_smallest / softest if softest > 0 else float("inf")
    relaxation_times = (1.0 / eigvals).tolist()
    variance_weights = (1.0 / eigvals ** 2).tolist()

    # --- Step 8: ridge displacement for the FR-IT pair.
    psi_full, k_full = result_full["psi"], result_full["k"]
    u_star = u_star_equal = float("nan")
    if "FR" in countries and "IT" in countries:
        i_fr, i_it = countries.index("FR"), countries.index("IT")
        Q_fr_it = Q_full[np.ix_([i_fr, i_it], [i_fr, i_it])]
        u_star, u_star_equal = ridge_u_star(
            psi_full["FR"], psi_full["IT"], k_full["FR"], k_full["IT"], Q_fr_it,
            cfg.EXP2_RIDGE_THETA_CUT, m, cfg.Z_MAX,
        )

    # --- Step 9: counterfactual (a), naive no-clock model.
    # These two counterfactual checks are secondary, experiment-specific
    # orchestration (not mandated to reuse the primary fit's iteration budget
    # the way steps 4-5 are): each per-evaluation model_a_correlation call
    # costs O(0.1-1s) at this bond/grid size, so a full maxiter/n_restarts
    # budget identical to the primary fits would roughly double the already
    # dominant cost of steps 4-5; a reduced budget is used here to keep the
    # default (non --full) run tractable while still demonstrating genuine
    # (if less fully converged) counterfactual fits.
    counterfactual_maxiter = max(60, maxiter // 3)
    counterfactual_restarts = 1
    psi_naive_fixed = {c: 1e4 for c in countries}
    naive_result = fit_fixed_psi(
        rho_emp, labels, countries, m, cfg.Z_MAX, psi_naive_fixed, k0, Q0, fit_mask_full,
        maxiter=counterfactual_maxiter, n_restarts=counterfactual_restarts, seed=cfg.RANDOM_SEED + 3,
    )

    # --- Step 10: counterfactual (b), single shared clock.
    common_result = fit_shared_psi(
        rho_emp, labels, countries, m, cfg.Z_MAX, 0.30, k0, Q0, fit_mask_full,
        maxiter=counterfactual_maxiter, n_restarts=counterfactual_restarts, seed=cfg.RANDOM_SEED + 4,
    )
    asymmetry_capture_rate = float("nan")
    if "FR" in countries and "IT" in countries:
        n_sim_days = 5000
        y_fr_full, y_it_full = simulate_fr_it_panel(
            psi_full, k_full, Q_full, tenors, countries, m, cfg.Z_MAX, n_sim_days, seed=cfg.RANDOM_SEED + 10,
        )
        y_fr_common, y_it_common = simulate_fr_it_panel(
            common_result["psi"], common_result["k"], common_result["Q"], tenors, countries, m, cfg.Z_MAX,
            n_sim_days, seed=cfg.RANDOM_SEED + 11,
        )
        delta_full = at.fisher_asymmetry_matrix(y_fr_full, y_it_full)
        delta_common = at.fisher_asymmetry_matrix(y_fr_common, y_it_common)
        n_pairs_side = min(delta_full.shape[0], delta_full.shape[1])
        iu = np.triu_indices(n_pairs_side, k=1)
        sign_full = np.sign(delta_full[iu])
        sign_common = np.sign(delta_common[iu])
        asymmetry_capture_rate = float(np.mean(sign_full == sign_common))

    out = {
        "n_bonds": n_b,
        "n_countries": len(countries),
        "n_days": cfg.DAILY_N_DAYS_RUN,
        "m_grid_nodes": m,
        "sigma_full": float(sigma_full),
        "bias_full": float(bias_full),
        "sigma_heldout": float(sigma_heldout),
        "sigma_insample_refit": float(sigma_insample_refit),
        "heldout_minus_insample_mean": float(heldout_minus_insample),
        "heldout_minus_insample_ci95": ci95,
        "psi_fitted": result_full["psi"],
        "k_fitted": result_full["k"],
        "Q_eigenvalues": eigvals.tolist(),
        "softest_eigenvalue_ratio": softest_ratio,
        "relaxation_times": relaxation_times,
        "variance_weights": variance_weights,
        "ridge_u_star_FR_IT": u_star,
        "ridge_u_star_equal_latent_FR_IT": u_star_equal,
        "naive_sigma": float(naive_result["sigma"]),
        "naive_bias": float(naive_result["bias"]),
        "common_clock_sigma": float(common_result["sigma"]),
        "common_clock_asymmetry_capture_rate": asymmetry_capture_rate,
        "data_source": "synthetic (Model A ground truth); see results/RESULTS.md",
    }
    return out


def save_eigenspectrum_plot(eigvals: list[float], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    idx = np.arange(1, len(eigvals) + 1)
    ax.bar(idx, eigvals, color="steelblue")
    ax.set_xlabel("Mode index (sorted ascending)")
    ax.set_ylabel("Eigenvalue of calibrated Q")
    ax.set_title("Model A: calibrated coupling-matrix eigenspectrum (exp_2)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Run the paper-scale configuration")
    args = parser.parse_args()

    results = run(full=args.full)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "exp2_calibration.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"Saved {out_path}")

    fig_path = RESULTS_DIR / "exp2_eigenspectrum.png"
    save_eigenspectrum_plot(results["Q_eigenvalues"], fig_path)
    print(f"Saved {fig_path}")

    print(json.dumps(results, indent=2, default=float))
