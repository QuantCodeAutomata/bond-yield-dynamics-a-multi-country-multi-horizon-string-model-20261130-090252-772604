"""Shared pytest fixtures and marker registration.

Synthetic data generation for the tests lives here (no real market data is
used by this replication; see `data/generate_synthetic.py` and
`results/RESULTS.md`, "Deviations from the paper").
"""
from __future__ import annotations

import numpy as np
import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "market_data: test depends on a live QuantX/Massive API call"
    )


@pytest.fixture
def two_country_setup() -> dict:
    """A small two-country Model A configuration for fast unit tests."""
    countries = ["FR", "IT"]
    psi = {"FR": 0.35, "IT": 0.31}
    k = {"FR": 0.95, "IT": 1.30}
    Q = np.array([[1.0, -0.6], [-0.6, 1.0]])
    tenors = {
        "FR": np.array([1.0, 2.0, 5.0, 10.0, 20.0]),
        "IT": np.array([1.0, 2.0, 5.0, 10.0, 20.0]),
    }
    return {
        "countries": countries, "psi": psi, "k": k, "Q": Q,
        "tenors": tenors, "m": 48, "z_max": 2.0,
    }
