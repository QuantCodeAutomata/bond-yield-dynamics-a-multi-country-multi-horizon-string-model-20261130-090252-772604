"""Module-level parameters for every experiment, grouped by section.

Each variable states its meaning, unit and source (paper section/equation, or
"not specified in the paper"). Paper references follow the methodology and
equation numbers of "Bond yield dynamics: a multi-country multi-horizon
string model" (Ruelloux, 2026) as summarized for this replication.
"""

# ---------------------------------------------------------------------------
# Common: country universe (paper Sec. II, Data)
# ---------------------------------------------------------------------------
COUNTRIES = ["AT", "BE", "DE", "ES", "FR", "IE", "IT", "NL", "PT"]  # nine euro-area sovereigns, Sec. II
N_COUNTRIES = len(COUNTRIES)  # N_c = 9, Sec. III

# Paper bond counts and tenor ranges per country (Sec. II / Fig. 4 caption), used
# to size the synthetic panel so it matches the paper's universe structure.
BONDS_PER_COUNTRY_PAPER = {
    "AT": 22, "BE": 23, "DE": 23, "ES": 25, "FR": 27,
    "IE": 14, "IT": 28, "NL": 18, "PT": 16,
}  # unit: count of bonds, source: Sec. II (196 bonds total)
TENOR_RANGE_PAPER = {
    "AT": (1, 95), "BE": (2, 46), "DE": (1, 31), "ES": (1, 46), "FR": (1, 46),
    "IE": (1, 30), "IT": (1, 46), "NL": (1, 28), "PT": (1, 28),
}  # unit: years, source: Sec. II

# Reduced bond counts actually used in the executed synthetic runs (compute-time
# reduction; not specified in the paper). Keeps tenor ranges and country set
# unchanged, reduces only the number of bonds sampled per country.
BONDS_PER_COUNTRY_RUN = {
    "AT": 8, "BE": 8, "DE": 8, "ES": 8, "FR": 9,
    "IE": 6, "IT": 9, "NL": 7, "PT": 7,
}  # unit: count of bonds, source: not specified in the paper (runtime reduction)

SAMPLE_START = "2024-01-02"  # daily sample start date, Sec. II
SAMPLE_END = "2026-08-31"  # daily sample end date, Sec. II
INTRADAY_START = "2026-05-01"  # intraday sample start, Sec. II
INTRADAY_END = "2026-08-31"  # intraday sample end, Sec. II

RANDOM_SEED = 20261130  # not specified in the paper; fixed for reproducibility

# ---------------------------------------------------------------------------
# Synthetic ground-truth generator (data/generate_synthetic.py)
# ---------------------------------------------------------------------------
# Ground-truth country clock scales psi_c (years), tensions k_c, used only to
# generate synthetic data because no real intraday/daily sovereign-yield feed
# is available through the Dataloader or Massive REST APIs (Sec. II requires
# euro-area sovereign bond yields at 1s-to-daily frequency, which neither
# service covers; see results/RESULTS.md, "Deviations from the paper").
# Values are loosely set near the paper's reported range (psi_c in [0.31, 0.36]
# years, Sec. IV.B) but are otherwise arbitrary ground truth, not paper facts.
TRUE_PSI = {
    "AT": 0.33, "BE": 0.34, "DE": 0.36, "ES": 0.32, "FR": 0.35,
    "IE": 0.335, "IT": 0.31, "NL": 0.355, "PT": 0.315,
}  # unit: years, source: synthetic ground truth (not a paper value)
TRUE_K = {
    "AT": 1.0, "BE": 1.05, "DE": 0.9, "ES": 1.2, "FR": 0.95,
    "IE": 1.1, "IT": 1.3, "NL": 0.92, "PT": 1.15,
}  # unit: tension (dimensionless, string model Sec. III), synthetic ground truth

Z_MAX = 2.0  # upper bound of shared latent interval I = [0, z_max], Sec. III.B.2;
# not explicitly numerically fixed in the paper ("uncertainties": "exact
# construction of z_max ... is not explicitly stated"); chosen so that every
# country's own longest quoted tenor maps, through its own clock z_c, inside
# [0, z_max] (AT's 95y bond needs the largest z among all countries, ~1.87).

M_GRID_NODES_PAPER = 96  # latent grid nodes, Sec. III.C.1 ("regular latent grid of m=96 nodes")
M_GRID_NODES_RUN = 48  # executed grid resolution (runtime reduction, see RESULTS.md)

DAILY_N_DAYS_RUN = 650  # number of synthetic daily observations generated (~ paper's sample length)

# ---------------------------------------------------------------------------
# exp_1: ordered-block asymmetry bootstrap test (Appendix B)
# ---------------------------------------------------------------------------
EXP1_TENOR_LABELS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 19, 22, 24, 26, 27, 28, 29, 46]
# unit: years, source: data_requirements ("22 common integer-year tenor labels")

EXP1_BLOCK_LENGTH_MEAN_PAPER = 4.0  # mean stationary-bootstrap block length L, Appendix B.1
EXP1_N_BOOTSTRAP_PAPER = 10_000  # number of bootstrap replications B, Appendix B.1
EXP1_N_BOOTSTRAP_RUN = 2_000  # executed replications (runtime reduction, see RESULTS.md)
EXP1_FAMILYWISE_ALPHA = 0.05  # Romano-Wolf familywise error rate, Appendix B.2
EXP1_ROBUSTNESS_BLOCK_LENGTHS = [1, 2, 5, 10, 20]  # robustness block lengths L, Appendix B.4
EXP1_SUBSTITUTION_LABELS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 14, 19]  # bond-substitution labels, data_requirements
EXP1_Q_OFFDIAG = -0.85  # ground-truth FR-IT off-diagonal precision coupling (synthetic, not a paper value);
# chosen so the Model A clocks TRUE_PSI (which differ by country, Sec. III.B.2)
# imply a realistic positive FR-IT yield-change correlation (~0.89) with a
# strongly one-directional ordered-block asymmetry, giving the Appendix B test
# a known, consistently signed effect to recover.

# ---------------------------------------------------------------------------
# exp_2: daily calibration of Model A (Sec. IV.B)
# ---------------------------------------------------------------------------
EXP2_HOLDOUT_EVERY_NTH = 10  # withhold every tenth bond per country starting from the third shortest, Sec. IV.B
EXP2_HOLDOUT_START_INDEX = 2  # zero-based index of the third-shortest bond, Sec. IV.B
EXP2_NELDER_MEAD_RESTARTS_PAPER = 8  # "multiple starting points", exact count not specified in the paper
EXP2_NELDER_MEAD_RESTARTS_RUN = 2  # executed restarts (runtime reduction, see RESULTS.md)
EXP2_NELDER_MEAD_MAXITER_PAPER = 4000  # not specified in the paper; conservative default for convergence
EXP2_NELDER_MEAD_MAXITER_RUN = 250  # executed iterations (runtime reduction, see RESULTS.md)
EXP2_HELDOUT_BLOCK_BOOTSTRAP_REPS_PAPER = 500  # ten-day block bootstrap replicates, Sec. IV.B
EXP2_HELDOUT_BLOCK_BOOTSTRAP_REPS_RUN = 100  # executed replicates (runtime reduction, see RESULTS.md)
EXP2_HELDOUT_BLOCK_LENGTH_DAYS = 10  # block length for the held-out bootstrap CI, Sec. IV.B
EXP2_RIDGE_THETA_CUT = 15.0  # anti-diagonal cut theta_cut, Sec. IV.C (years)

# ---------------------------------------------------------------------------
# exp_3: intraday calibration, Epps effect, microstructure noise (Sec. V, App. L)
# ---------------------------------------------------------------------------
EXP3_HORIZONS_SECONDS = [1, 2, 5, 10, 20, 60, 100, 200, 600, 1800, 3600]
# unit: seconds, source: methodology step 1 ("log-spaced intervals from 1 second
# to 1 hour (e.g., 1, 2, 5, 10, 20, 60, 100, 200, 600, 3600 seconds)"); 1800s
# added to extend coverage toward the stated 41-horizon grid (Appendix L.1,
# exact 41-point list not enumerated in the paper).
EXP3_TRUE_TAU_SECONDS = 222.0  # ground-truth relaxation time used to generate synthetic intraday data
# unit: seconds, source: set near the paper's reported tau ~ 222s (Eq. 54) as a
# synthetic ground truth, not an estimate from real data.
EXP3_TRUE_EPS_SCALE = 5e-5  # ground-truth microstructure noise scale, synthetic value
EXP3_N_SECONDS_RUN = 7200  # length of the synthetic one-second intraday sample (seconds)
EXP3_NELDER_MEAD_MAXITER_RUN = 150  # executed iterations (runtime reduction, see RESULTS.md)
EXP3_BLOCKWISE_BOOTSTRAP_REPS_PAPER = 100  # pair-level bootstrap resamples, Appendix L.2
EXP3_BLOCKWISE_BOOTSTRAP_REPS_RUN = 30  # executed replicates (runtime reduction, see RESULTS.md)

# ---------------------------------------------------------------------------
# exp_4: Model A vs Model B comparison (Sec. III.C.1, Appendix M)
# ---------------------------------------------------------------------------
EXP4_MODEL_B_GRID_SPACING_YEARS = 1.0  # common physical-tenor grid spacing, Appendix M.1
EXP4_MODEL_B_MIN_NODES_PAPER = 96  # "at least 96 nodes on the shortest curve", Appendix M.1/data_requirements
EXP4_MODEL_B_MIN_NODES_RUN = 24  # executed minimum node count (runtime/memory reduction, see RESULTS.md)
EXP4_MODEL_B_MAX_NODES_PER_COUNTRY = 220  # numerical safeguard (not a paper value): caps the physical
# grid so that transient Nelder-Mead steps with very small psi_c cannot blow up the state-vector
# dimension (Appendix M.1 notes this dimension "can jump discontinuously" and reach >1e6 nodes);
# clocks are soft-penalized in the loss before this cap is ever reached (see src/model_b_calibration.py)
EXP4_N_ROBUSTNESS_DRAWS_PAPER = 4  # random draws removing one-third of bonds, Appendix M.3
EXP4_N_ROBUSTNESS_DRAWS_RUN = 2  # executed draws (runtime reduction, see RESULTS.md)
EXP4_REMOVE_FRACTION = 1.0 / 3.0  # fraction of bonds removed in the robustness check, Appendix M.3

# ---------------------------------------------------------------------------
# Shared nine-country ground-truth coupling matrix (synthetic, not a paper value)
# ---------------------------------------------------------------------------
TRUE_Q_SEED = 7  # seed for the synthetic nine-country ground-truth coupling matrix Q (data/generate_synthetic.py)
TRUE_Q_SOFTEST_EIGENVALUE_FRACTION = 1.0 / 35.0  # softest (common-level) eigenvalue relative to the
# next smallest, loosely set near the paper's reported ratio of ~35x (Sec. IV.B), as a synthetic target,
# not an estimate from real data
