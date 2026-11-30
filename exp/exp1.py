"""Experiment 1: ordered-block asymmetry test in the France-Italy daily
yield-change correlation block (Sec. I.A, Appendix B).

No real daily-close sovereign-bond yield feed for France and Italy is
available through the QuantX Dataloader or the Massive REST API (see
`results/RESULTS.md`, "Deviations from the paper"); the France/Italy panel is
therefore drawn from a known synthetic instance of Model A (country clocks
psi_FR != psi_IT), which gives the test a known ground-truth asymmetry to
recover and lets every step of the bootstrap and step-down procedure be
checked against a known answer.

Run: python -m exp.exp1
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from arch.bootstrap import optimal_block_length

from src import asymmetry_test as at
from src import config as cfg
from data import generate_synthetic as gs

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def build_fr_it_panel(labels: list[float], n_days: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw the daily FR/IT yield-change panel at the given common tenor
    labels from Model A with the synthetic ground-truth clocks of
    `src/config.py` (TRUE_PSI, TRUE_K differ by country, giving the model a
    genuine ordered-block asymmetry to test for)."""
    countries = ["FR", "IT"]
    psi = {c: cfg.TRUE_PSI[c] for c in countries}
    k = {c: cfg.TRUE_K[c] for c in countries}
    Q = np.array([[1.0, cfg.EXP1_Q_OFFDIAG], [cfg.EXP1_Q_OFFDIAG, 1.0]])  # ground-truth FR-IT coupling
    tenors = {c: np.array(labels, dtype=float) for c in countries}
    changes, out_labels = gs.daily_panel_from_model(
        psi, k, Q, tenors, countries, cfg.M_GRID_NODES_RUN, cfg.Z_MAX, n_days, seed=seed
    )
    n = len(labels)
    y_fr = changes[:, :n]
    y_it = changes[:, n:2 * n]
    return y_fr, y_it


def automatic_block_length(y_fr: np.ndarray, y_it: np.ndarray) -> float:
    """Median stationary-bootstrap block length of Politis and White (2004)
    with the Patton, Politis and White (2009) correction, applied to every
    FR x IT cross-product series (Appendix B.1: "median block length of 4.13
    days across 484 FR x IT cross-product series")."""
    n_fr, n_it = y_fr.shape[1], y_it.shape[1]
    products = np.empty((y_fr.shape[0], n_fr * n_it))
    col = 0
    for i in range(n_fr):
        for j in range(n_it):
            products[:, col] = y_fr[:, i] * y_it[:, j]
            col += 1
    table = optimal_block_length(products)
    return float(table["stationary"].median())


def summarize(result: dict) -> dict:
    n = result["n_pairs"]
    pos_dir = float(np.mean(result["delta_obs"] > 0))
    return {
        "n_pairs": n,
        "n_rejected": result["n_rejected"],
        "rejection_rate": result["n_rejected"] / n,
        "T2_obs": result["T2_obs"],
        "T2_null_q999": float(np.quantile(result["T2_star"], 0.999)),
        "p_T2": result["p_T2"],
        "Tmax_obs": result["Tmax_obs"],
        "Tmax_null_q999": float(np.quantile(result["Tmax_star"], 0.999)),
        "p_Tmax": result["p_Tmax"],
        "fraction_delta_positive": pos_dir,
    }


def run(full: bool = False) -> dict:
    n_bootstrap = cfg.EXP1_N_BOOTSTRAP_PAPER if full else cfg.EXP1_N_BOOTSTRAP_RUN
    labels = cfg.EXP1_TENOR_LABELS
    n_days = cfg.DAILY_N_DAYS_RUN
    y_fr, y_it = build_fr_it_panel(labels, n_days, seed=cfg.RANDOM_SEED)

    block_length = automatic_block_length(y_fr, y_it)
    primary = at.block_bootstrap_test(y_fr, y_it, n_bootstrap, block_length, cfg.EXP1_FAMILYWISE_ALPHA, seed=1)
    primary_summary = summarize(primary)
    primary_summary["block_length_days"] = block_length

    # Robustness 1: fixed block lengths L = 1,2,5,10,20 (methodology step 12).
    robustness_L = {}
    for L in cfg.EXP1_ROBUSTNESS_BLOCK_LENGTHS:
        res = at.block_bootstrap_test(y_fr, y_it, n_bootstrap, float(L), cfg.EXP1_FAMILYWISE_ALPHA, seed=2)
        robustness_L[str(L)] = summarize(res)

    # Robustness 2: non-overlapping two-day yield changes (methodology step 12).
    n_pairs_days = y_fr.shape[0] // 2
    y_fr_2d = y_fr[:2 * n_pairs_days].reshape(n_pairs_days, 2, -1).sum(axis=1)
    y_it_2d = y_it[:2 * n_pairs_days].reshape(n_pairs_days, 2, -1).sum(axis=1)
    block_length_2d = automatic_block_length(y_fr_2d, y_it_2d)
    res_2d = at.block_bootstrap_test(y_fr_2d, y_it_2d, n_bootstrap, block_length_2d, cfg.EXP1_FAMILYWISE_ALPHA, seed=3)
    two_day_summary = summarize(res_2d)
    two_day_summary["block_length_days"] = block_length_2d

    # Robustness 3: exact-maturity alignment via linear interpolation in actual
    # time-to-maturity, built from a denser synthetic panel of all fixed-rate
    # bonds per country (methodology step 13). The denser panel samples
    # BONDS_PER_COUNTRY_RUN bonds spanning each country's full paper tenor
    # range; interpolating *changes* linearly in tenor is equivalent to
    # interpolating yield levels and differencing up to a roll-down term of
    # order (curve slope)/365, as stated in the implementation notes.
    exact_summary = run_exact_maturity_robustness(labels, n_days, n_bootstrap)

    # Robustness 4: bond substitution at 11 labels, using a second synthetic
    # realization drawn from an independent country-clock shock (methodology
    # step 14); compares mean squared asymmetry on the log-ratio scale.
    substitution_summary = run_bond_substitution_robustness(labels, n_days)

    out = {
        "block_length_mean_paper": cfg.EXP1_BLOCK_LENGTH_MEAN_PAPER,
        "block_length_automatic_days": block_length,
        "n_bootstrap": n_bootstrap,
        "n_bootstrap_paper": cfg.EXP1_N_BOOTSTRAP_PAPER,
        "primary": primary_summary,
        "robustness_block_lengths": robustness_L,
        "robustness_two_day_changes": two_day_summary,
        "robustness_exact_maturity": exact_summary,
        "robustness_bond_substitution": substitution_summary,
        "data_source": "synthetic (Model A ground truth); see results/RESULTS.md",
    }
    return out


def run_exact_maturity_robustness(labels: list[float], n_days: int, n_bootstrap: int) -> dict:
    countries = ["FR", "IT"]
    psi = {c: cfg.TRUE_PSI[c] for c in countries}
    k = {c: cfg.TRUE_K[c] for c in countries}
    Q = np.array([[1.0, cfg.EXP1_Q_OFFDIAG], [cfg.EXP1_Q_OFFDIAG, 1.0]])
    dense_tenors = gs.assign_tenors(countries, cfg.BONDS_PER_COUNTRY_RUN, cfg.TENOR_RANGE_PAPER)
    dense_tenors = {c: dense_tenors[c] for c in countries}
    changes, out_labels = gs.daily_panel_from_model(
        psi, k, Q, dense_tenors, countries, cfg.M_GRID_NODES_RUN, cfg.Z_MAX, n_days, seed=cfg.RANDOM_SEED + 1
    )
    n_fr = len(dense_tenors["FR"])
    y_fr_dense, y_it_dense = changes[:, :n_fr], changes[:, n_fr:]

    def interpolate_to_labels(y_dense: np.ndarray, dense_theta: np.ndarray, labels: list[float]) -> np.ndarray:
        order = np.argsort(dense_theta)
        theta_sorted, y_sorted = dense_theta[order], y_dense[:, order]
        out = np.empty((y_dense.shape[0], len(labels)))
        for li, lab in enumerate(labels):
            pos = np.searchsorted(theta_sorted, lab)
            pos = np.clip(pos, 1, len(theta_sorted) - 1)
            t0, t1 = theta_sorted[pos - 1], theta_sorted[pos]
            w1 = 0.0 if t1 == t0 else (lab - t0) / (t1 - t0)
            out[:, li] = (1 - w1) * y_sorted[:, pos - 1] + w1 * y_sorted[:, pos]
        return out

    y_fr_cm = interpolate_to_labels(y_fr_dense, dense_tenors["FR"], labels)
    y_it_cm = interpolate_to_labels(y_it_dense, dense_tenors["IT"], labels)
    block_length = automatic_block_length(y_fr_cm, y_it_cm)
    res = at.block_bootstrap_test(y_fr_cm, y_it_cm, n_bootstrap, block_length, cfg.EXP1_FAMILYWISE_ALPHA, seed=4)
    summary = summarize(res)
    summary["block_length_days"] = block_length
    return summary


def run_bond_substitution_robustness(labels: list[float], n_days: int) -> dict:
    countries = ["FR", "IT"]
    sub_labels = cfg.EXP1_SUBSTITUTION_LABELS
    psi = {c: cfg.TRUE_PSI[c] for c in countries}
    k = {c: cfg.TRUE_K[c] for c in countries}
    Q = np.array([[1.0, cfg.EXP1_Q_OFFDIAG], [cfg.EXP1_Q_OFFDIAG, 1.0]])
    tenors_primary = {c: np.array(labels, dtype=float) for c in countries}
    # Second-closest bonds: offset the substitution labels by +0.4y, sharing no
    # bond with the primary panel (methodology step 14).
    tenors_secondary = {c: np.array([lab + 0.4 for lab in sub_labels], dtype=float) for c in countries}
    primary_changes, _ = gs.daily_panel_from_model(
        psi, k, Q, tenors_primary, countries, cfg.M_GRID_NODES_RUN, cfg.Z_MAX, n_days, seed=cfg.RANDOM_SEED + 2
    )
    secondary_changes, _ = gs.daily_panel_from_model(
        psi, k, Q, tenors_secondary, countries, cfg.M_GRID_NODES_RUN, cfg.Z_MAX, n_days, seed=cfg.RANDOM_SEED + 2
    )
    n = len(labels)
    y_fr_p, y_it_p = primary_changes[:, :n], primary_changes[:, n:2 * n]
    delta_primary_full = at.fisher_asymmetry_matrix(y_fr_p, y_it_p)
    idx = [labels.index(lab) for lab in sub_labels]
    delta_primary = delta_primary_full[np.ix_(idx, idx)]

    n_sub = len(sub_labels)
    y_fr_s, y_it_s = secondary_changes[:, :n_sub], secondary_changes[:, n_sub:2 * n_sub]
    delta_secondary = at.fisher_asymmetry_matrix(y_fr_s, y_it_s)

    iu = np.triu_indices(n_sub, k=1)
    a, b = delta_primary[iu], delta_secondary[iu]
    shared_mse_fraction = 1.0 - np.sum((a - b) ** 2) / np.sum(a ** 2) if np.sum(a ** 2) > 0 else np.nan
    corr = float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 else np.nan
    return {
        "labels": sub_labels,
        "shared_mean_squared_asymmetry_fraction": float(shared_mse_fraction),
        "correlation_primary_vs_secondary_delta": corr,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Run the paper's full B=10,000 bootstrap replications")
    args = parser.parse_args()

    results = run(full=args.full)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "exp1_asymmetry_test.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"Saved {out_path}")
    print(json.dumps(results["primary"], indent=2))
