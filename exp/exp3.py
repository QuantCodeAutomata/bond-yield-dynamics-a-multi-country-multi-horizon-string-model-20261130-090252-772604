"""Experiment 3: intraday calibration -- Epps effect, relaxation time, and
bond-specific microstructure noise (Sec. V, Appendix L).

No real one-second (or any sub-daily) euro-area sovereign-bond yield feed is
available through the project's market-data APIs (see `results/RESULTS.md`,
"Deviations from the paper"); the intraday panel is therefore simulated from
a KNOWN synthetic ground-truth instance of Model A's continuous-time field
(`src.epps.simulate_intraday_path`, reusing `src/string_model.py` for the
field physics) with added bond-specific microstructure noise, which gives the
Epps-curve fit and the recovered global relaxation time tau and per-bond
noise intensities eps_i a known answer to check the calibration against.

Run: python -m exp.exp3 [--full]

Config-name mapping (several EXP3_* names assumed by the task description
are not present verbatim in `src/config.py`; the closest existing constant is
used instead, or a local default is defined in this file when no analogue
exists at all):
  * EXP3_HORIZONS_SECONDS_PAPER -> cfg.EXP3_HORIZONS_SECONDS (the single list
    already in config.py; used unchanged under --full).
  * EXP3_HORIZONS_SECONDS_RUN -> no analogue; HORIZONS_RUN below is a
    log-spaced subset of cfg.EXP3_HORIZONS_SECONDS, defined locally.
  * EXP3_DT_SECONDS_SIM -> no analogue; DT_SECONDS_SIM = 1.0 second below
    (matches cfg.EXP3_N_SECONDS_RUN's "one-second intraday sample" comment).
  * EXP3_NELDER_MEAD_RESTARTS_RUN -> no analogue; NELDER_MEAD_RESTARTS_RUN
    below. cfg.EXP3_NELDER_MEAD_MAXITER_RUN is used as-is for maxiter.
  * EXP3_NELDER_MEAD_MAXITER_PAPER / EXP3_NELDER_MEAD_RESTARTS_PAPER -> no
    analogue; local defaults below, used only under --full.
  * EXP3_BLOCK_BOOTSTRAP_REPS_RUN/PAPER -> cfg.EXP3_BLOCKWISE_BOOTSTRAP_REPS_
    RUN/PAPER (note the "BLOCKWISE" spelling already in config.py). Unused
    here: the optional step 8 block-wise bootstrap is skipped in this run,
    see `run()` docstring.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import generate_synthetic as gs
from src import calibration as cal
from src import config as cfg
from src import epps

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

DT_SECONDS_SIM = 1.0  # one-second sampling instant; cfg.EXP3_DT_SECONDS_SIM not present
HORIZONS_RUN = [1, 20, 100, 600]  # reduced log-spaced subset of cfg.EXP3_HORIZONS_SECONDS
NELDER_MEAD_RESTARTS_RUN = 1  # cfg.EXP3_NELDER_MEAD_RESTARTS_RUN not present
NELDER_MEAD_MAXITER_PAPER = 1500  # cfg.EXP3_NELDER_MEAD_MAXITER_PAPER not present
NELDER_MEAD_RESTARTS_PAPER = 4  # cfg.EXP3_NELDER_MEAD_RESTARTS_PAPER not present
N_SECONDS_PAPER = 6 * 3600  # one simulated six-hour trading session; cfg has no paper-scale analogue
Z_SUPPORT = (0.05, 1.0)  # common latent support for the neutral-factor Q0 proxy (as in exp_2)

# Latent grid resolution used by this experiment only: the joint tau/eps
# Nelder-Mead calibration re-solves the field Lyapunov equation and several
# matrix exponentials (one per horizon) at EVERY function evaluation, many
# hundreds of times; at cfg.M_GRID_NODES_RUN (48, the daily-experiment
# resolution) a single evaluation costs ~2.5s (dim = 9*48 = 432), making the
# full calibration intractable within this task's time budget. This
# experiment therefore uses a much coarser grid (dim = 9*8 = 72), cutting the
# per-evaluation Lyapunov/expm cost by roughly (432/72)**3 ~= 216x; the
# simulated path, the Epps curves and the calibration all consistently use
# this same resolution.
M_GRID_NODES_EXP3 = 8


def indices_by_country(labels: list[tuple[str, float]], countries: list[str]) -> dict[str, list[int]]:
    idx: dict[str, list[int]] = {c: [] for c in countries}
    for i, (c, _t) in enumerate(labels):
        idx[c].append(i)
    return idx


def build_ground_truth(
    countries: list[str], bonds_per_country: dict[str, int], tenor_range: dict[str, tuple[int, int]], seed: int,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Synthetic tenors, coupling matrix, and bond-heterogeneous microstructure
    noise ground truth (step 1 of the methodology)."""
    tenors = gs.assign_tenors(countries, bonds_per_country, tenor_range)
    Q_true = gs.true_coupling_matrix(countries, cfg.TRUE_Q_SEED, cfg.TRUE_Q_SOFTEST_EIGENVALUE_FRACTION)
    n_bonds = sum(len(t) for t in tenors.values())
    rng = np.random.default_rng(seed)
    eps_true = cfg.EXP3_TRUE_EPS_SCALE * (1.0 + 0.5 * rng.random(n_bonds))
    return tenors, Q_true, eps_true


def initial_Q_from_longest_horizon(
    yield_path: np.ndarray, labels: list[tuple[str, float]], tenors_by_country: dict[str, np.ndarray],
    countries: list[str], psi0: dict[str, float], longest_horizon_seconds: float,
) -> np.ndarray:
    """Q0 via the shared neutral-factor recipe (`cal.neutral_factor_proxy` +
    `cal.initial_Q_from_neutral_factors`), using the longest available
    horizon's non-overlapping yield changes as a daily-like proxy
    (methodology step 4 init)."""
    step = max(int(round(longest_horizon_seconds / DT_SECONDS_SIM)), 1)
    idx = np.arange(0, yield_path.shape[0], step)
    changes = np.diff(yield_path[idx], axis=0)
    by_country_idx = indices_by_country(labels, countries)
    changes_by_country = {c: changes[:, by_country_idx[c]] for c in countries}
    factors = cal.neutral_factor_proxy(changes_by_country, tenors_by_country, psi0, countries, Z_SUPPORT)
    return cal.initial_Q_from_neutral_factors(factors, len(countries))


def save_epps_curve_plot(curves_agg: dict, path: Path) -> None:
    group_style = {
        "within_curve": ("steelblue", "Within-curve (same country)"),
        "same_tenor_cross_country": ("darkorange", "Same tenor, cross-country"),
        "cross_tenor_cross_country": ("seagreen", "Cross tenor, cross-country"),
    }
    fig, ax = plt.subplots(figsize=(7, 5))
    for g, (color, label) in group_style.items():
        data = curves_agg.get(g, {})
        h = data.get("horizons_seconds", [])
        if not h:
            continue
        ax.plot(h, data["median"], marker="o", color=color, label=label)
        ax.fill_between(h, data["p25"], data["p75"], color=color, alpha=0.2)
    ax.set_xscale("log")
    ax.set_xlabel("Sampling horizon (seconds, log scale)")
    ax.set_ylabel("Median Pearson correlation of yield changes")
    ax.set_title("exp_3: simulated intraday Epps curves by bond-pair group")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run(full: bool = False) -> dict:
    """Steps 1-7 of the exp_3 methodology (simulate -> empirical Epps curves
    -> joint calibration of psi/k/Q/tau/eps -> crossover times -> compare to
    ground truth). Step 8 (reduced block-wise tau_cd/eps_cd fit) is SKIPPED
    here as the optional supplementary scenario explicitly allowed by the
    task description when time/compute budget does not allow it; no
    block-level numbers are fabricated.
    """
    countries = cfg.COUNTRIES
    m = M_GRID_NODES_EXP3
    z_max = cfg.Z_MAX
    bonds_per_country = cfg.BONDS_PER_COUNTRY_RUN

    tenors, Q_true, eps_true = build_ground_truth(countries, bonds_per_country, cfg.TENOR_RANGE_PAPER, cfg.RANDOM_SEED)
    psi_true, k_true = cfg.TRUE_PSI, cfg.TRUE_K
    tau_true = cfg.EXP3_TRUE_TAU_SECONDS

    n_seconds = N_SECONDS_PAPER if full else cfg.EXP3_N_SECONDS_RUN
    horizons = cfg.EXP3_HORIZONS_SECONDS if full else HORIZONS_RUN
    maxiter = NELDER_MEAD_MAXITER_PAPER if full else cfg.EXP3_NELDER_MEAD_MAXITER_RUN
    n_restarts = NELDER_MEAD_RESTARTS_PAPER if full else NELDER_MEAD_RESTARTS_RUN

    yields, labels = epps.simulate_intraday_path(
        psi_true, k_true, Q_true, tau_true, eps_true, tenors, countries, m, z_max,
        n_seconds, DT_SECONDS_SIM, seed=cfg.RANDOM_SEED + 100,
    )
    n_bonds = len(labels)

    curves_agg = epps.epps_correlation_curve(yields, labels, horizons, DT_SECONDS_SIM)
    rho_emp_by_horizon = epps.full_correlation_by_horizon(yields, horizons, DT_SECONDS_SIM)

    psi0 = {c: 0.30 for c in countries}
    k0 = {c: 1.0 for c in countries}
    Q0 = initial_Q_from_longest_horizon(yields, labels, tenors, countries, psi0, max(horizons))
    tau0 = 60.0
    eps0 = np.full(n_bonds, 1e-6)

    result = epps.calibrate_epps(
        rho_emp_by_horizon, labels, countries, m, z_max, psi0, k0, Q0, tau0, eps0,
        maxiter=maxiter, n_restarts=n_restarts, seed=cfg.RANDOM_SEED + 200,
    )

    X_obs_diag, _ = epps.observed_field_variance_diag(result["psi"], result["k"], result["Q"], tenors, countries, m, z_max)
    tau_star = epps.crossover_times(result["tau_seconds"], result["eps"], X_obs_diag)
    by_country_idx = indices_by_country(labels, countries)
    country_median_crossover = {
        c: float(np.median(tau_star[by_country_idx[c]])) if by_country_idx[c] else float("nan")
        for c in countries
    }

    tau_rel_error = float(abs(result["tau_seconds"] - tau_true) / tau_true)
    eps_rel_errors = np.abs(result["eps"] - eps_true) / np.clip(eps_true, 1e-300, None)
    eps_rel_error_mean = float(np.mean(eps_rel_errors))

    representative_bonds = []
    seen = set()
    for c, t in labels:
        if c not in seen:
            seen.add(c)
            representative_bonds.append((c, t))
    rep_idx = {f"{c}_{t:g}y": i for i, (c, t) in enumerate(labels) if (c, t) in representative_bonds}

    out = {
        "n_bonds": n_bonds,
        "n_countries": len(countries),
        "m_grid_nodes": m,
        "n_seconds_simulated": n_seconds,
        "dt_sim_seconds": DT_SECONDS_SIM,
        "horizons_seconds": [float(h) for h in horizons],
        "true_tau_seconds": float(tau_true),
        "fitted_tau_seconds": float(result["tau_seconds"]),
        "tau_relative_error": tau_rel_error,
        "eps_true_summary": {
            "mean": float(eps_true.mean()), "median": float(np.median(eps_true)),
            "min": float(eps_true.min()), "max": float(eps_true.max()),
        },
        "eps_fitted_summary": {
            "mean": float(result["eps"].mean()), "median": float(np.median(result["eps"])),
            "min": float(result["eps"].min()), "max": float(result["eps"].max()),
        },
        "eps_mean_relative_error": eps_rel_error_mean,
        "eps_fitted_representative_bonds": {k: float(result["eps"][i]) for k, i in rep_idx.items()},
        "eps_true_representative_bonds": {k: float(eps_true[i]) for k, i in rep_idx.items()},
        "fisher_mse": float(result["fisher_mse"]),
        "calibration_success": bool(result["success"]),
        "calibration_n_eval": int(result["n_eval"]),
        "country_median_crossover_seconds": country_median_crossover,
        "epps_curves": curves_agg,
        "blockwise_step": "skipped (optional supplementary scenario, see run() docstring)",
        "data_source": "synthetic (Model A ground truth + bond-specific microstructure noise); "
                       "see results/RESULTS.md, 'Deviations from the paper'",
    }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Run the paper-scale configuration")
    args = parser.parse_args()

    results = run(full=args.full)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "exp3_intraday_calibration.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"Saved {out_path}")

    fig_path = RESULTS_DIR / "exp3_epps_curves.png"
    save_epps_curve_plot(results["epps_curves"], fig_path)
    print(f"Saved {fig_path}")

    print(json.dumps({k: v for k, v in results.items() if k != "epps_curves"}, indent=2, default=float))
