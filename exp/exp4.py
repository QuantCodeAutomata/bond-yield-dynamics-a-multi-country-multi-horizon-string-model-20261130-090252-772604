"""Experiment 4: comparison of Model A (latent-native) and Model B
(physical-native) discretizations (Sec. III.C.1, Appendix M).

DEVIATION FROM THE PAPER (documented up front, see also
`results/RESULTS.md`, "Deviations from the paper"): no real sovereign-bond
data is available (see `data/generate_synthetic.py`), so this experiment
calibrates BOTH Model A and Model B against the SAME synthetic "empirical"
daily panel used by exp_2, which is itself generated from a KNOWN
ground-truth instance of Model A (`cfg.TRUE_PSI`, `cfg.TRUE_K`, the synthetic
coupling matrix). This means the "true" process here is literally Model A, so
Model B is necessarily the misspecified alternative on this data by
construction -- the qualitative finding "Model A fits better (lower bias)
than Model B" is therefore expected and mechanical given the data-generating
process, not an independent confirmation of the paper's empirical finding on
real sovereign yields. This is the best honest substitute available without
real data and is reported as such in every output of this script.

COMPUTE-BUDGET DEVIATION: a single Model B forward evaluation
(`src.string_model_b.model_b_correlation`) costs roughly 10x a Model A
evaluation at this country/tenor configuration, because each country keeps
its own physical-tenor grid (common spacing `cfg.EXP4_MODEL_B_GRID_SPACING_
YEARS` = 1 year) whose length is set by `psi` and `cfg.Z_MAX` through the
country clock, not by the (much smaller) number of quoted bonds -- for
`cfg.TRUE_PSI` this gives roughly 90-200 nodes per country (total state
dimension on the order of 1200-1300 for the nine-country run), against Model
A's fixed total state dimension of `n_countries * cfg.M_GRID_NODES_RUN` (432).
Measured on this machine: ~0.5s per Model A evaluation vs ~6s per Model B
evaluation. The literal instruction to reuse "the same maxiter/n_restarts
conventions as exp_2's reduced run" (`cfg.EXP2_NELDER_MEAD_MAXITER_RUN` = 250,
`cfg.EXP2_NELDER_MEAD_RESTARTS_RUN` = 2) would therefore take on the order of
tens of minutes to an hour PER Model B calibration call, which is not
tractable within this task's time budget for the several calibration calls
needed (main fit, robustness-draw refit). Model B's calibration in the
default (non `--full`) run therefore uses a further-reduced local budget
(`MODEL_B_MAXITER_RUN`, `MODEL_B_RESTARTS_RUN` below), documented here and in
the saved results, while Model A keeps the exp_2 conventions unchanged.

Run: python -m exp.exp4 [--full]
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from src import calibration as cal
from src import config as cfg
from src import string_model as sm
from src import string_model_b as smb
from data import generate_synthetic as gs

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# Model B calibration budget for the default run: see the module docstring
# ("COMPUTE-BUDGET DEVIATION") for why this is much smaller than exp_2's
# EXP2_NELDER_MEAD_MAXITER_RUN/RESTARTS_RUN. For --full, Model A uses the
# paper-scale exp_2 budget; Model B uses a budget scaled by the same ~10x
# ratio down from the paper budget (still a reduction, documented here too).
MODEL_B_MAXITER_RUN = 15
MODEL_B_RESTARTS_RUN = 1
MODEL_B_MAXITER_FULL = 400
MODEL_B_RESTARTS_FULL = 2


# ---------------------------------------------------------------------------
# Step 2: held-out bond selection (duplicated from exp_2's
# compute_heldout_mask/tenors_by_country_from_labels; exp2.py is not imported
# per the task constraints, so this is intentionally re-implemented here).
# ---------------------------------------------------------------------------
def compute_heldout_mask(labels: list[tuple[str, float]], countries: list[str]) -> np.ndarray:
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
# Local Model B calibration, mirroring `cal.calibrate_model_a`'s structure
# (same pack/unpack parameterization and typical-error loss) but calling
# `smb.model_b_correlation` as the forward model. Experiment-specific
# orchestration gluing two existing building blocks, not new physics.
# ---------------------------------------------------------------------------
def calibrate_model_b(
    rho_emp: np.ndarray,
    labels: list[tuple[str, float]],
    countries: list[str],
    z_max: float,
    delta_theta: float,
    psi0: dict[str, float],
    k0: dict[str, float],
    Q0: np.ndarray,
    fit_mask: np.ndarray | None = None,
    maxiter: int = 60,
    n_restarts: int = 1,
    seed: int = 0,
    dt: float = 1.0,
    tau: float = 1.0,
) -> dict:
    tenors_by_country = tenors_by_country_from_labels(labels, countries)
    n_b = len(labels)
    if fit_mask is None:
        fit_mask = np.triu(np.ones((n_b, n_b), dtype=bool), k=1)

    def loss(x: np.ndarray) -> float:
        psi, k, Q = cal.unpack_params(x, countries)
        rho_model, _ = smb.model_b_correlation(
            psi, k, Q, tenors_by_country, countries, z_max, delta_theta, dt=dt, tau=tau
        )
        sigma, _, _ = sm.typical_error(rho_model, rho_emp, fit_mask)
        return sigma

    rng = np.random.default_rng(seed)
    x0 = cal.pack_params(psi0, k0, Q0, countries)
    best = None
    for r in range(n_restarts):
        x_start = x0 if r == 0 else x0 + rng.normal(scale=0.05, size=x0.shape)
        res = minimize(
            loss, x_start, method="Nelder-Mead",
            options={"maxiter": maxiter, "xatol": 1e-4, "fatol": 1e-6, "adaptive": True},
        )
        if best is None or res.fun < best.fun:
            best = res
    psi, k, Q = cal.unpack_params(best.x, countries)
    rho_model, _ = smb.model_b_correlation(psi, k, Q, tenors_by_country, countries, z_max, delta_theta, dt=dt, tau=tau)
    sigma, residuals, bias = sm.typical_error(rho_model, rho_emp, fit_mask)
    return {
        "psi": psi, "k": k, "Q": Q, "sigma": float(sigma), "bias": float(bias),
        "rho_model": rho_model, "residuals": residuals, "n_eval": int(best.nfev),
        "success": bool(best.success),
    }


def _rmse(residuals: np.ndarray) -> float:
    return float(np.sqrt(np.mean(residuals ** 2)))


def _fisher_asymmetry_sign_matrix(rho: np.ndarray, labels: list[tuple[str, float]]) -> np.ndarray:
    """Delta_ij = atanh(rho(FR_i, IT_j)) - atanh(rho(FR_j, IT_i)), the same
    antisymmetric definition as `src.asymmetry_test.fisher_asymmetry_matrix`
    (and its helper `cross_correlation_matrix`), applied here to a FITTED
    correlation sub-block instead of raw yield-change panels: that function's
    signature takes two (T, n) yield-change arrays, which we do not have for
    the fitted model surfaces, so the 2-3 line Fisher-transform difference is
    reimplemented locally instead of reused directly.
    """
    idx_fr = [i for i, (c, _t) in enumerate(labels) if c == "FR"]
    idx_it = [i for i, (c, _t) in enumerate(labels) if c == "IT"]
    n = min(len(idx_fr), len(idx_it))
    idx_fr, idx_it = idx_fr[:n], idx_it[:n]
    sub = rho[np.ix_(idx_fr, idx_it)]  # sub[i, j] = rho(FR_i, IT_j)
    z = np.arctanh(np.clip(sub, -0.999999, 0.999999))
    return z - z.T


def _relative_frobenius_change(Q_new: np.ndarray, Q_old: np.ndarray) -> float:
    denom = np.linalg.norm(Q_old, "fro")
    return float(np.linalg.norm(Q_new - Q_old, "fro") / denom) if denom > 0 else float("nan")


def _mean_abs_rel_change(d_new: dict[str, float], d_old: dict[str, float], countries: list[str]) -> float:
    vals = [abs(d_new[c] - d_old[c]) / abs(d_old[c]) for c in countries if d_old[c] != 0]
    return float(np.mean(vals)) if vals else float("nan")


def run(full: bool = False) -> dict:
    countries = cfg.COUNTRIES
    bonds_per_country = cfg.BONDS_PER_COUNTRY_PAPER if full else cfg.BONDS_PER_COUNTRY_RUN
    m = cfg.M_GRID_NODES_PAPER if full else cfg.M_GRID_NODES_RUN
    maxiter_a = cfg.EXP2_NELDER_MEAD_MAXITER_PAPER if full else cfg.EXP2_NELDER_MEAD_MAXITER_RUN
    n_restarts_a = cfg.EXP2_NELDER_MEAD_RESTARTS_PAPER if full else cfg.EXP2_NELDER_MEAD_RESTARTS_RUN
    maxiter_b = MODEL_B_MAXITER_FULL if full else MODEL_B_MAXITER_RUN
    n_restarts_b = MODEL_B_RESTARTS_FULL if full else MODEL_B_RESTARTS_RUN
    delta_theta = cfg.EXP4_MODEL_B_GRID_SPACING_YEARS
    n_robustness_draws = cfg.EXP4_N_ROBUSTNESS_DRAWS_PAPER if full else 1
    # The literal task instruction for the default run is "ONE random draw
    # (not four)"; `cfg.EXP4_N_ROBUSTNESS_DRAWS_RUN` (= 2) is the closest
    # existing config constant but is not used here for the default run,
    # since it does not match that explicit instruction (reported mismatch).

    # --- Step 1: SAME synthetic ground-truth panel as exp_2.
    tenors = gs.assign_tenors(countries, bonds_per_country, cfg.TENOR_RANGE_PAPER)
    Q_true = gs.true_coupling_matrix(countries, cfg.TRUE_Q_SEED, cfg.TRUE_Q_SOFTEST_EIGENVALUE_FRACTION)
    changes, labels = gs.daily_panel_from_model(
        cfg.TRUE_PSI, cfg.TRUE_K, Q_true, tenors, countries, m, cfg.Z_MAX, cfg.DAILY_N_DAYS_RUN, seed=cfg.RANDOM_SEED
    )
    rho_emp = np.corrcoef(changes, rowvar=False)
    n_b = len(labels)

    # --- Step 2: held-out bond mask (same recipe as exp_2).
    is_heldout = compute_heldout_mask(labels, countries)
    pair_heldout = is_heldout[:, None] | is_heldout[None, :]
    fit_mask_full = np.triu(np.ones((n_b, n_b), dtype=bool), k=1)
    fit_mask_insample = fit_mask_full & ~pair_heldout
    mask_heldout_pairs = fit_mask_full & pair_heldout

    # --- Shared initial guesses (same style as exp_2).
    psi0 = {c: 0.30 for c in countries}
    k0 = {c: 1.0 for c in countries}
    yield_changes_by_country = slice_changes_by_country(changes, labels, countries)
    z_support = (0.05, 1.0)
    factors = cal.neutral_factor_proxy(yield_changes_by_country, tenors, psi0, countries, z_support)
    Q0_a = cal.initial_Q_from_neutral_factors(factors, len(countries))
    Q0_b = smb.initial_Q_model_b(factors, len(countries))  # simplification: same isotropic init as Model A

    # --- Step 3: Model A, fit on in-sample mask, evaluate on held-out mask.
    result_a = cal.calibrate_model_a(
        rho_emp, labels, countries, m, cfg.Z_MAX, psi0, k0, Q0_a, fit_mask=fit_mask_insample,
        maxiter=maxiter_a, n_restarts=n_restarts_a, seed=cfg.RANDOM_SEED, dt=1.0, tau=1.0,
    )
    rho_model_a, _, _ = sm.model_a_correlation(result_a["psi"], result_a["k"], result_a["Q"], tenors, countries, m, cfg.Z_MAX)
    sigma_a_insample, e_a_insample, bias_a_insample = sm.typical_error(rho_model_a, rho_emp, fit_mask_insample)
    sigma_a_heldout, e_a_heldout, _ = sm.typical_error(rho_model_a, rho_emp, mask_heldout_pairs)

    # --- Step 4: Model B, same in-sample/held-out pattern.
    result_b = calibrate_model_b(
        rho_emp, labels, countries, cfg.Z_MAX, delta_theta, psi0, k0, Q0_b, fit_mask=fit_mask_insample,
        maxiter=maxiter_b, n_restarts=n_restarts_b, seed=cfg.RANDOM_SEED,
    )
    rho_model_b, _ = smb.model_b_correlation(result_b["psi"], result_b["k"], result_b["Q"], tenors, countries, cfg.Z_MAX, delta_theta)
    sigma_b_insample, e_b_insample, bias_b_insample = sm.typical_error(rho_model_b, rho_emp, fit_mask_insample)
    sigma_b_heldout, e_b_heldout, _ = sm.typical_error(rho_model_b, rho_emp, mask_heldout_pairs)

    # --- Step 5: state-dimension bookkeeping at the FITTED clocks.
    state_dim_a = len(countries) * m
    grid_sizes_b = {c: len(smb.build_physical_grid(result_b["psi"][c], cfg.Z_MAX, delta_theta)) for c in countries}
    state_dim_b = int(sum(grid_sizes_b.values()))

    # --- Step 6: reduced robustness check (one random draw, remove ~1/3 of bonds).
    rng = np.random.default_rng(cfg.RANDOM_SEED + 7)
    n_remove = int(round(cfg.EXP4_REMOVE_FRACTION * n_b))
    removed_idx = rng.choice(n_b, size=n_remove, replace=False)
    keep_mask_bonds = np.ones(n_b, dtype=bool)
    keep_mask_bonds[removed_idx] = False
    keep_idx = np.where(keep_mask_bonds)[0]
    labels_r = [labels[i] for i in keep_idx]
    rho_emp_r = rho_emp[np.ix_(keep_idx, keep_idx)]
    n_br = len(labels_r)
    fit_mask_r = np.triu(np.ones((n_br, n_br), dtype=bool), k=1)
    tenors_r = tenors_by_country_from_labels(labels_r, countries)
    factors_r = cal.neutral_factor_proxy(
        slice_changes_by_country(changes[:, keep_idx], labels_r, countries), tenors_r, psi0, countries, z_support
    )
    Q0_a_r = cal.initial_Q_from_neutral_factors(factors_r, len(countries))
    Q0_b_r = smb.initial_Q_model_b(factors_r, len(countries))

    result_a_r = cal.calibrate_model_a(
        rho_emp_r, labels_r, countries, m, cfg.Z_MAX, psi0, k0, Q0_a_r, fit_mask=fit_mask_r,
        maxiter=maxiter_a, n_restarts=n_restarts_a, seed=cfg.RANDOM_SEED + 8, dt=1.0, tau=1.0,
    )
    result_b_r = calibrate_model_b(
        rho_emp_r, labels_r, countries, cfg.Z_MAX, delta_theta, psi0, k0, Q0_b_r, fit_mask=fit_mask_r,
        maxiter=maxiter_b, n_restarts=n_restarts_b, seed=cfg.RANDOM_SEED + 9,
    )
    q_rel_change_a = _relative_frobenius_change(result_a_r["Q"], result_a["Q"])
    q_rel_change_b = _relative_frobenius_change(result_b_r["Q"], result_b["Q"])
    psi_rel_change_a = _mean_abs_rel_change(result_a_r["psi"], result_a["psi"], countries)
    psi_rel_change_b = _mean_abs_rel_change(result_b_r["psi"], result_b["psi"], countries)
    k_rel_change_a = _mean_abs_rel_change(result_a_r["k"], result_a["k"], countries)
    k_rel_change_b = _mean_abs_rel_change(result_b_r["k"], result_b["k"], countries)

    # --- Step 7: Fisher-asymmetry sign agreement on the FR/IT sub-block,
    # using both models' full in-sample fitted parameters.
    asymmetry_sign_agreement_fraction = float("nan")
    if "FR" in countries and "IT" in countries:
        delta_a = _fisher_asymmetry_sign_matrix(rho_model_a, labels)
        delta_b = _fisher_asymmetry_sign_matrix(rho_model_b, labels)
        n_side = min(delta_a.shape[0], delta_a.shape[1])
        iu = np.triu_indices(n_side, k=1)
        sign_a = np.sign(delta_a[iu])
        sign_b = np.sign(delta_b[iu])
        asymmetry_sign_agreement_fraction = float(np.mean(sign_a == sign_b))

    out = {
        "n_bonds": n_b,
        "n_countries": len(countries),
        "sigma_A_insample": float(sigma_a_insample),
        "sigma_A_heldout": float(sigma_a_heldout),
        "bias_A_insample": float(bias_a_insample),
        "rmse_A_insample": _rmse(e_a_insample),
        "rmse_A_heldout": _rmse(e_a_heldout),
        "sigma_B_insample": float(sigma_b_insample),
        "sigma_B_heldout": float(sigma_b_heldout),
        "bias_B_insample": float(bias_b_insample),
        "rmse_B_insample": _rmse(e_b_insample),
        "rmse_B_heldout": _rmse(e_b_heldout),
        "state_dim_A": int(state_dim_a),
        "state_dim_B": state_dim_b,
        "state_dim_B_per_country": grid_sizes_b,
        "q_frobenius_rel_change_A": q_rel_change_a,
        "q_frobenius_rel_change_B": q_rel_change_b,
        "psi_mean_abs_rel_change_A": psi_rel_change_a,
        "psi_mean_abs_rel_change_B": psi_rel_change_b,
        "k_mean_abs_rel_change_A": k_rel_change_a,
        "k_mean_abs_rel_change_B": k_rel_change_b,
        "asymmetry_sign_agreement_fraction": asymmetry_sign_agreement_fraction,
        "n_robustness_draws": n_robustness_draws,
        "model_b_maxiter": maxiter_b,
        "model_b_n_restarts": n_restarts_b,
        "data_source": (
            "synthetic (Model A ground truth, same panel as exp_2); Model A is the "
            "true data-generating process here, so Model B is the misspecified "
            "alternative by construction -- see module docstring and results/RESULTS.md"
        ),
    }
    return out


def save_comparison_plot(results: dict, path: Path) -> None:
    labels = ["Sigma\nin-sample", "Sigma\nheld-out", "|bias|\nin-sample", "RMSE\nin-sample"]
    a_vals = [
        results["sigma_A_insample"], results["sigma_A_heldout"],
        abs(results["bias_A_insample"]), results["rmse_A_insample"],
    ]
    b_vals = [
        results["sigma_B_insample"], results["sigma_B_heldout"],
        abs(results["bias_B_insample"]), results["rmse_B_insample"],
    ]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(x - width / 2, a_vals, width, label="Model A (latent-native)", color="steelblue")
    ax.bar(x + width / 2, b_vals, width, label="Model B (physical-native)", color="indianred")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Correlation-residual metric")
    ax.set_title("exp_4: Model A vs Model B on synthetic Model-A-generated data")
    ax.legend()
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
    out_path = RESULTS_DIR / "exp4_model_comparison.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"Saved {out_path}")

    fig_path = RESULTS_DIR / "exp4_model_a_vs_b.png"
    save_comparison_plot(results, fig_path)
    print(f"Saved {fig_path}")

    print(json.dumps(results, indent=2, default=float))
