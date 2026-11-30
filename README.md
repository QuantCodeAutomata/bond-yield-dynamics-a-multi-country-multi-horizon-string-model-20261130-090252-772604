# Bond yield dynamics: a multi-country multi-horizon string model

Replication of "Bond yield dynamics: a multi-country multi-horizon string
model" (Ruelloux, 2026).

This repository implements four experiments from the paper: the ordered-block
asymmetry test between France and Italy (Sec. I.A, Appendix B), the daily
calibration of the multi-country elastic string model "Model A" on nine
euro-area sovereign yield curves (Sec. III-IV), the intraday calibration of
the Epps effect and microstructure noise (Sec. V), and the comparison of
Model A against the physical-native discretization "Model B" (Sec. III.C.1,
Appendix M). See `results/RESULTS.md` for the numbers produced by the latest
run next to the paper's reported values, and `AGENTS.md` for the repository
layout and conventions.

Daily and intraday euro-area sovereign bond yields are not served by the
QuantX Dataloader or by Massive REST (see `results/RESULTS.md`, "Data source
used for all four experiments"), so every experiment below runs on synthetic
panels generated from the paper's own Model A generator; this is recorded in
every result file's `data_source` field.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill DATALOADER_API_KEY / MASSIVE_API_KEY if real
                        # government-bond yield data becomes available
```

## Tests

```bash
python -m pytest -m "not market_data"
```

## Experiments

Reduced configuration used for the committed results (see
`results/RESULTS.md` for the runtime reductions):

```bash
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4
```

Full paper-scale configuration (larger universe, latent grid, and bootstrap
counts; much longer runtime):

```bash
python -m exp.exp1 --full
python -m exp.exp2 --full
python -m exp.exp3 --full
python -m exp.exp4 --full
```

`reproduce.sh` runs the test suite followed by all four experiments
(`reproduce.sh --full` for the paper-scale configuration).
