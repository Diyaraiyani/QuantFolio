# tests/test_portfolio.py
import os
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from portfolio import PortfolioBacktester
from portfolio_optimizer import optimize_portfolio_weights
from strategies.sma_crossover import SMACrossoverStrategy


@pytest.fixture
def mock_portfolio_data():
    """Creates deterministic 100-day price series for 3 synthetic assets."""
    dates = pd.date_range(start="2023-01-01", periods=100)
    rng = np.random.default_rng(42)

    asset_a = 100 * np.cumprod(1 + rng.normal(0.0015, 0.01, 100))
    asset_b = 100 * np.cumprod(1 + rng.normal(0.0008, 0.015, 100))
    asset_c = 100 * np.cumprod(1 + rng.normal(0.0005, 0.008, 100))

    return {
        "AAA": pd.DataFrame({"Close": asset_a}, index=dates),
        "BBB": pd.DataFrame({"Close": asset_b}, index=dates),
        "CCC": pd.DataFrame({"Close": asset_c}, index=dates),
    }


def test_equal_weight_portfolio_runs(mock_portfolio_data):
    """Verifies equal-weight portfolio backtest produces valid equity and asset summary."""
    engine = PortfolioBacktester(initial_capital=10000.0, commission=0.001)
    strategy = SMACrossoverStrategy(short_window=5, long_window=15)

    port_df, summary = engine.run(mock_portfolio_data, strategy)

    assert len(port_df) == 100
    assert len(summary) == 3
    assert "Portfolio_Value" in port_df.columns
    assert port_df["Portfolio_Value"].iloc[0] == pytest.approx(10000.0, rel=1e-2)


def test_invalid_weights_raise_error(mock_portfolio_data):
    """Verifies PortfolioBacktester rejects weights that do not sum to 1.0."""
    engine = PortfolioBacktester(weights={"AAA": 0.5, "BBB": 0.5, "CCC": 0.5})
    strategy = SMACrossoverStrategy(short_window=5, long_window=15)

    with pytest.raises(ValueError, match="Weights must sum to 1.0"):
        engine.run(mock_portfolio_data, strategy)


def test_mpt_optimizer_weights_valid(mock_portfolio_data):
    """Verifies MPT optimizer returns long-only weights summing to 1.0."""
    weights = optimize_portfolio_weights(mock_portfolio_data)

    assert set(weights.keys()) == {"AAA", "BBB", "CCC"}
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-4)
    assert all(0.0 <= w <= 1.0 for w in weights.values())