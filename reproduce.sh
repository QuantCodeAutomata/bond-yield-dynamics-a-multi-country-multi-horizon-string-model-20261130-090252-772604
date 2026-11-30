#!/usr/bin/env bash
# Runs the test suite and every experiment in its committed (reduced)
# configuration. Pass --full as the only argument to run the paper-scale
# configuration of every experiment instead.
set -uo pipefail

MODE="${1:-}"

python -m pytest -m "not market_data"

if [ "$MODE" = "--full" ]; then
    python -m exp.exp1 --full
    python -m exp.exp2 --full
    python -m exp.exp3 --full
    python -m exp.exp4 --full
else
    python -m exp.exp1
    python -m exp.exp2
    python -m exp.exp3
    python -m exp.exp4
fi
