# AGENTS.md

Guide for coding agents and contributors working on this repository.

## What this repository implements

Replication of "Bond yield dynamics: a multi-country multi-horizon string
model" (Ruelloux, 2026): a continuous-field ("elastic string") model of
sovereign yield-curve dynamics across euro-area countries, coupled through a
country precision matrix Q and country-specific logarithmic maturity clocks
`z_c(theta) = psi_c * log(1 + theta/psi_c)`.

Four experiments are implemented:

- `exp.exp1` — ordered-block asymmetry test between the France/Italy
  cross-country correlation block, via a stationary block-bootstrap with
  Romano-Wolf step-down familywise error control.
- `exp.exp2` — daily calibration of Model A (latent-native discretization)
  on a multi-country sovereign yield panel: country clocks `psi_c`, tensions
  `k_c`, coupling matrix `Q`, held-out validation, spectral analysis.
- `exp.exp3` — intraday calibration of the Epps effect: global relaxation
  time `tau` and bond-specific microstructure noise intensities `eps_i`.
- `exp.exp4` — comparison of Model A (latent-native) and Model B
  (physical-native, Galerkin-coupled) discretizations on the same panel.

See `results/RESULTS.md` for the numbers produced by the latest run next to
the paper's reported values, with verdicts, deviations and what is not
reproduced.

## Layout

- `src/` — flat library modules: `config.py` (all parameters),
  `string_model.py` (Model A discretization, drift operator, Lyapunov
  covariance, observation map), `string_model_b.py` (Model B Galerkin
  discretization), `calibration.py` (joint Nelder-Mead calibration of
  clocks/tensions/Q, Sigma/bias/RMSE metrics, held-out protocol), `epps.py`
  (intraday multi-horizon correlation, microstructure noise, joint
  tau/epsilon calibration, crossover times), `asymmetry_test.py` (Fisher-
  transformed asymmetry statistic, stationary bootstrap, Romano-Wolf
  step-down), `model_b.py` (Model B calibration helpers).
- `exp/` — one script per experiment (`exp1.py`..`exp4.py`), callable as
  `python -m exp.exp1` etc.
- `data/` — `generate_synthetic.py` builds the synthetic Model A ground-truth
  panels used by every experiment (see "Data" below); no `data_loader.py` is
  present because no real-data path could be implemented.
- `tests/` — pytest tests for every `src/` module and a reduced-scale smoke
  test per experiment.
- `results/` — JSON metrics and `.png` figures saved by the latest run of
  each experiment, plus `RESULTS.md`.

## Commands

Setup:

```bash
pip install -r requirements.txt
```

Tests:

```bash
python -m pytest -m "not market_data"
```

(There are currently no `market_data`-marked tests: see "Data" below.)

Experiments (reduced configuration used for the committed results):

```bash
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4
```

Full paper-scale configuration (larger universe/grid/bootstrap counts, much
longer runtime):

```bash
python -m exp.exp1 --full
python -m exp.exp2 --full
python -m exp.exp3 --full
python -m exp.exp4 --full
```

`reproduce.sh` runs the test suite followed by all four experiments in their
committed (reduced) configuration.

## Data

Daily and intraday euro-area sovereign bond yields (Sec. II of the paper) are
not served by the QuantX Dataloader (`fetch-ohlcvs`, equities/ETFs only) or by
Massive REST (a live `market=bonds` reference-ticker query returns no
results). No `data/data_loader.py` is therefore included. All experiments run
on synthetic panels generated in `data/generate_synthetic.py` by simulating
the paper's own Model A generator with a fixed ground-truth `Q`, `psi_c`,
`k_c` (see `src/config.py`). This is recorded in every result file's
`data_source` field and explained in `results/RESULTS.md`.

If a real sovereign-yield feed becomes available, implement
`data/data_loader.py` following the same pattern as other QuantX/Massive
loaders (keys from `DATALOADER_API_KEY` / `MASSIVE_API_KEY` via
`load_dotenv()`, used only in requests to those APIs) and route `exp/*.py`
through it instead of `data/generate_synthetic.py`.

## Conventions

- All experiment parameters live in `src/config.py` as module-level
  UPPER_CASE variables with a comment stating meaning, unit and source (a
  paper section/equation, or "not specified in the paper"). No parameter
  classes or dicts.
- Market or synthetic data is produced only through `data/`; `src/` and
  `exp/` never generate or fetch data themselves.
- Tests run on small fixtures/synthetic inputs; there are no real-data tests
  because no real-data path exists (see "Data").
- API keys, if a real data path is added later, are read only from an
  uncommitted `.env` (see `.env.example`) and never appear in code, logs or
  commits.
- After rerunning any `exp.*` command, the files it writes under `results/`
  are overwritten. The numbers and verdicts in `results/RESULTS.md` are not
  regenerated automatically: check them against the new files and update the
  table and verdicts by hand.
