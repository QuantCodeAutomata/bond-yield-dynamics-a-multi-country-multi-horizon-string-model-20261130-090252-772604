# Bond yield dynamics: a multi-country multi-horizon string model

Replication of "Bond yield dynamics: a multi-country multi-horizon string
model" (Ruelloux, 2026).

This repository is under active construction. See `results/RESULTS.md` for
the current state of each experiment and `AGENTS.md` for the repository
layout and commands.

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

```bash
python -m exp.exp1
```

Further experiment entry points (`exp.exp2`, `exp.exp3`, `exp.exp4`) are
being added; see `results/RESULTS.md` for their status.
