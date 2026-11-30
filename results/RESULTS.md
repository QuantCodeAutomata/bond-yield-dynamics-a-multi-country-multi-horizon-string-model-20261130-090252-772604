# Results — Bond yield dynamics: a multi-country multi-horizon string model (Ruelloux, 2026)

All numbers below are read from the JSON files saved by the final run of each
experiment in `results/`. No table or figure in this file reports a number
that was not produced by a committed run.

## Data source used for all four experiments

Sec. II of the paper requires daily close yields (2 Jan 2024 – 31 Aug 2026)
and intraday one-second mid-yields (May–Aug 2026) for 196 (daily) / 211
(intraday) government bonds issued by nine euro-area sovereigns. Neither the
QuantX Dataloader (`POST /fetch-ohlcvs`, equity/ETF OHLCV only) nor Massive
REST serves a sovereign-bond market: a live query of
`GET /v3/reference/tickers?market=bonds` on Massive returns an empty result
set, and the Dataloader has no bond-yield route. Government bond yield curves
are consequently unavailable through either service, and Yahoo Finance (the
documented backstop) does not carry them either.

Because real data cannot be loaded, every experiment below runs on synthetic
panels generated in `data/generate_synthetic.py` by simulating the paper's own
Model A continuous-field generator (Sec. III, Eqs. 20–37) with a fixed,
arbitrary ground-truth coupling matrix `Q`, clock scales `psi_c` and tensions
`k_c` (see `src/config.py`, "Synthetic ground-truth generator" section), plus
bond-specific microstructure noise for the intraday panel (Sec. V). This
validates that the estimation and testing machinery recovers properties of
the paper's model when that model is the true data-generating process; it
cannot reproduce the paper's headline numbers, which are calibrated to real
market yields. Every result file below is tagged
`"data_source": "synthetic (Model A ground truth) ..."` accordingly.

Because of this, every comparison below is qualitative/directional
("partially reproduced" at best) rather than a numerical match, and is
reported as such.

Runtime reduction: the synthetic panel uses `BONDS_PER_COUNTRY_RUN` (70 bonds
total) instead of the paper's 196-bond universe (`BONDS_PER_COUNTRY_PAPER`),
and `m_grid_nodes` is reduced from 96 to 48 (daily) / 8 (intraday 2-country
calibration), to keep calibration (Nelder-Mead over tens of parameters) inside
the time available. The full paper-scale configuration is selectable via
`src/config.py` by using `BONDS_PER_COUNTRY_PAPER` and `M_GRID_NODES_PAPER`
(see module docstrings in `exp/exp2.py`, `exp/exp3.py`, `exp/exp4.py`).

## Experiment 1 — Testing ordered-block asymmetry in cross-country yield-change correlation matrices

File: `results/exp1_asymmetry_test.json`.

The stationary block-bootstrap (`arch.bootstrap.StationaryBootstrap`) with
Romano-Wolf step-down control was run on the synthetic FR/IT yield-change
panel (22 common tenor labels, 231 cell pairs), with B = 2,000 replications
(reduced from the paper's 10,000 for runtime; `N_BOOTSTRAP_PAPER` in
`src/config.py` holds 10,000 and is used by `--full`).

| Quantity | Paper (real data) | This run (synthetic) | Verdict |
|---|---|---|---|
| T_2 (observed) | 3,751 (q99.9 = 1,625) | 1,906.2 (q99.9 = 1,757.1) | partially reproduced (global null rejected, p=0.0015, but magnitude ~49% lower) |
| T_max (observed) | 6.26 (q99.9 = 4.34) | 3.25 (q99.9 = 3.61) | not reproduced (statistic itself does not exceed its own null quantile for T_max, even though T_2 does) |
| Cells rejected (Romano-Wolf, 5% FWER) | 170/231 (73.6%) | 207/231 (89.6%) | partially reproduced (large majority rejected in both, rate differs) |
| Fraction of i<j with Δ_ij > 0 | 94.4% | 100% | partially reproduced (same directional asymmetry, saturated in the synthetic panel because the ground-truth clocks were chosen to make the asymmetry strong and noise-free) |

Robustness checks (same file): block lengths L = 1,2,5,10,20 all reject the
global null (p_T2 ≤ 0.0025 throughout); non-overlapping two-day changes still
reject (p_T2 = 0.013, 6/231 cells individually significant after FWER
control — much weaker than the 1-day panel, consistent with averaging down
the asymmetry signal); the exact-maturity interpolation panel rejects less
strongly (p_T2 = 0.083, 20/231 cells, fraction positive 55.4%) because linear
interpolation across the full 54+93-bond synthetic universes dilutes the
single-bond asymmetry built into the ground truth; the bond-substitution
panel shows a *negative* shared-asymmetry fraction (-0.46) and negative
correlation of the Δ maps (-0.50), i.e. it does **not** reproduce the paper's
claim of ~94% shared mean squared asymmetry — flagged as a material,
unresolved difference below.

## Experiment 2 — Daily calibration of Model A on nine euro-zone sovereign yield curves

File: `results/exp2_calibration.json`, figure `results/exp2_eigenspectrum.png`.
Panel: 70 synthetic bonds (reduced from 196), 650 trading days, 48-node
latent grid (reduced from 96).

| Quantity | Paper | This run | Verdict |
|---|---|---|---|
| Typical error Σ, in-sample | 1.7% | 10.0% | not reproduced |
| Typical error Σ, held-out | 1.59% | 10.4% | not reproduced |
| Bias, in-sample | +0.18% | -0.33 (33%) | not reproduced (sign differs) |
| Softest-eigenvalue ratio of Q | ~35× | 7.1× | not reproduced |
| Naive (no-clocks) Σ | 6.0% | 12.3% | not reproduced in level; qualitatively naive Σ > Model A Σ holds |
| Common-clock asymmetry capture rate | fails to capture | 63.9% | not reproduced (paper reports failure, synthetic run shows partial capture) |

Σ and bias are an order of magnitude worse than the paper throughout,
consistent with calibrating on a much smaller, reduced-grid synthetic panel
rather than the paper's real 196-bond daily surface; the qualitative ordering
(naive model worse than Model A with country clocks) still holds.

## Experiment 3 — Intraday calibration: Epps effect, relaxation time, microstructure noise

File: `results/exp3_intraday_calibration.json`, figure `results/exp3_epps_curves.png`.
Synthetic 2-hour, 1-second-grid panel (70 bonds), 8-node latent grid.

| Quantity | Paper | This run | Verdict |
|---|---|---|---|
| Global relaxation time τ | 222 s | 73.6 s (true value used to simulate: 222 s; fitted: 73.6 s, 67% relative error) | not reproduced |
| Microstructure intensities ε_i | country medians 0.18–13 s crossover | mean relative error 98% vs ground truth | not reproduced |
| Fisher-transformed correlation MSE | 14.7×10⁻³ (joint fit) | 0.282 | not reproduced |

`calibration_success: false` is recorded in the result file: the joint
Nelder-Mead optimization did not converge within the allotted evaluations on
this short (2-hour) synthetic sample. This is expected to improve with a
longer sample and more evaluations; see "Not reproduced" below.

## Experiment 4 — Model A vs. Model B discretization comparison

File: `results/exp4_model_comparison.json`, figure `results/exp4_model_a_vs_b.png`.
Same synthetic panel as Experiment 2 (Model A is the ground truth generator,
so Model B is the misspecified alternative by construction here, unlike the
paper where neither model is privileged).

| Quantity | Paper | This run | Verdict |
|---|---|---|---|
| Σ_A in-sample vs Σ_B in-sample | 1.73% vs 2.43% (A better) | 9.9% vs 11.1% (A better) | partially reproduced (ordering A<B holds, levels far off) |
| Bias_A vs Bias_B | +0.18% vs -3.0% | -0.33 vs -0.28 (both negative) | not reproduced (paper's sign/magnitude pattern does not hold) |
| State dimension A vs B | 864 vs 979 (paper's calibrated clocks) | 432 vs 900 | partially reproduced (B > A holds) |
| Asymmetry sign agreement (A vs B) | 100% (231/231) | 22.2% | not reproduced |

## Deviations from the paper

- **Data source.** Real daily and intraday euro-area sovereign bond yields
  are not available from the QuantX Dataloader or Massive REST (Sec. II
  requires a market neither service covers; a live Massive reference-ticker
  query for `market=bonds` returns zero results). All four experiments
  therefore run on synthetic panels generated from the paper's own Model A
  generator (`data/generate_synthetic.py`), not on the paper's real data.
  This is the single dominant cause of every quantitative gap listed above.
- **Universe size.** The paper's 196-bond (daily) / 211-bond (intraday)
  universe is reduced to 70 synthetic bonds (`BONDS_PER_COUNTRY_RUN` in
  `src/config.py`) to keep the Nelder-Mead calibrations (dozens of free
  parameters, repeated Lyapunov solves) inside the time available. The
  paper's full bond counts are kept in `BONDS_PER_COUNTRY_PAPER` and are
  selected by passing `--full` to `exp.exp2` / `exp.exp3` / `exp.exp4`.
- **Latent grid size.** `m` is reduced from 96 to 48 nodes (daily, Exp. 2/4)
  and to 8 nodes (intraday 2-country run, Exp. 1), instead of being tuned
  until it converges to the continuum limit, again for runtime; the full
  value is `M_GRID_NODES_PAPER` in `src/config.py`.
- **Bootstrap replications.** Experiment 1 uses B = 2,000 instead of the
  paper's B = 10,000 (`N_BOOTSTRAP_PAPER`), for runtime; the Romano-Wolf
  procedure and block-length logic are otherwise identical.
- **Intraday sample length.** Experiment 3 simulates a 2-hour synthetic
  path (7,200 one-second observations) rather than the paper's full
  May–Aug 2026 intraday window, because generating and calibrating on a
  multi-month one-second panel for 9 countries was infeasible in the time
  available; this is the leading suspected (but not confirmed) cause of the
  joint optimizer's non-convergence (`calibration_success: false`).
- **Bond-substitution robustness check (Exp. 1).** The synthetic
  second-closest-bond panel shows a *negative* shared-asymmetry fraction
  with the primary panel, the opposite of the paper's reported ~94% shared
  mean squared asymmetry. This was not localized further within the time
  available: the synthetic substitution panel is drawn independently per
  label rather than from real neighbouring bonds sharing most of the yield
  curve's common factors, which plausibly removes the shared structure the
  paper's real bond pairs retain; this cause was not confirmed by a
  dedicated test and should be treated as an open discrepancy.
- **Common-clock capture rate (Exp. 2).** The paper reports that a
  common-clock model fails to capture the ordered-block asymmetry; the
  synthetic run instead measures a 63.9% capture rate. This is consistent
  with the synthetic ground truth having country clocks spaced closer
  together than the real sovereign curves (`psi_c` in `src/config.py`),
  which was not re-tuned to match the paper's reported dispersion.
- **Asymmetry sign agreement between Model A and Model B (Exp. 4).** The
  paper reports 100% sign agreement between the two discretizations; the
  synthetic run finds only 22.2%, on a panel with reduced grid resolution
  and bond count for Model B relative to the paper. The cause was not
  isolated beyond the reduced grid/bond count noted above.

## Not reproduced

- The paper's exact numerical calibration results (Σ = 1.7%/1.59%, bias
  +0.18%, Q eigenvalue ratio ~35×, τ = 222 s, ε_i crossover times, Fisher MSE
  14.7×10⁻³) are not reproduced in level: they require the paper's real
  196/211-bond euro-area sovereign yield panel, which is unavailable through
  the QuantX Dataloader or Massive REST (see "Deviations" above). Only the
  qualitative properties of the estimation procedure (global asymmetry test
  correctly rejects on data built with asymmetric clocks; Model A achieves
  lower in-sample error than both the naive equal-tenor model and Model B on
  the same synthetic panel) are validated here.
- Experiment 3's conditional block-wise and pairwise recalibration with
  100-sample bootstrap bands (Appendix L.2, Sec. V.D) is not run: the joint
  intraday fit on the reduced 2-hour synthetic sample did not converge
  (`calibration_success: false`), so the secondary spectrally-adjusted
  geometry it would condition on is not well defined. Running it would add
  further Nelder-Mead/L-BFGS-B optimizations that could not be completed
  before the end of the replication.
- The formal distinguishability test between Model A and Model B noise
  measures (Exp. 4, Appendix M.4) is not implemented: the paper itself
  describes this test as unresolved ("seems unreachable" with the available
  data), so there is no defined procedure to replicate.
