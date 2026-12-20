# tests/test_backtester.py
import os
import sys
import numpy as np
import pandas as pd
import pytest

# Point Python to the src folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from backtester import Backtester
from metrics import calculate_max_drawdown, calculate_sharpe_ratio
from strategies.base import TradingStrategy
from strategies.sma_crossover import SMACrossoverStrategy
from strategies.rsi_mean_reversion import RSIMeanReversionStrategy


class DummyBuyOnDayTwoStrategy(TradingStrategy):
    """Minimal mock strategy that triggers a single Buy signal on index 1."""
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        signals = pd.Series(0, index=data.index, dtype=int)
        signals.iloc[1] = 1
        return signals


@pytest.fixture
def sample_price_data():
    """Creates 60 days of deterministic oscillating price data."""
    dates = pd.date_range(start="2023-01-01", periods=60)
    # Sine wave + slight upward trend to trigger both crossovers and RSI swings
    prices = 100 + np.linspace(0, 15, 60) + 10 * np.sin(np.linspace(0, 4 * np.pi, 60))
    return pd.DataFrame({'Close': prices}, index=dates)


def test_no_lookahead_bias():
    """Verifies a Buy signal on day t only enters a Position on day t+1."""
    dates = pd.date_range(start="2023-01-01", periods=5)
    df = pd.DataFrame({'Close': [100.0, 105.0, 110.0, 115.0, 120.0]}, index=dates)

    engine = Backtester(initial_capital=10000.0, commission=0.0)
    results = engine.run(df, DummyBuyOnDayTwoStrategy())

    # Signal triggers on day 1 (index 1), so Position must still be 0 on day 1
    assert results['Signal'].iloc[1] == 1
    assert results['Position'].iloc[1] == 0
    # Position becomes 1 starting on day 2 (index 2)
    assert results['Position'].iloc[2] == 1


def test_commission_reduces_final_equity():
    """Verifies that transaction fees strictly reduce ending portfolio value when trades occur."""
    dates = pd.date_range(start="2023-01-01", periods=5)
    df = pd.DataFrame({'Close': [100.0, 105.0, 110.0, 115.0, 120.0]}, index=dates)

    no_fee_engine = Backtester(initial_capital=10000.0, commission=0.0)
    fee_engine = Backtester(initial_capital=10000.0, commission=0.01)  # 1% fee

    res_no_fee = no_fee_engine.run(df, DummyBuyOnDayTwoStrategy())
    res_with_fee = fee_engine.run(df, DummyBuyOnDayTwoStrategy())

    assert res_with_fee['Portfolio_Value'].iloc[-1] < res_no_fee['Portfolio_Value'].iloc[-1]


def test_strategy_signal_contracts(sample_price_data):
    """Verifies both concrete strategies only output valid signals (-1, 0, 1)."""
    valid_signals = {-1, 0, 1}

    sma_signals = SMACrossoverStrategy(short_window=5, long_window=15).generate_signals(sample_price_data)
    rsi_signals = RSIMeanReversionStrategy(window=14, oversold=30, overbought=70).generate_signals(sample_price_data)

    assert set(sma_signals.unique()).issubset(valid_signals)
    assert set(rsi_signals.unique()).issubset(valid_signals)
    assert len(sma_signals) == len(sample_price_data)
    assert len(rsi_signals) == len(sample_price_data)


def test_max_drawdown_accuracy():
    """Verifies Max Drawdown calculation on a known 50% peak-to-trough drop."""
    portfolio = pd.Series([100.0, 200.0, 100.0, 150.0])
    max_dd = calculate_max_drawdown(portfolio)
    assert np.isclose(max_dd, -0.50), f"Expected -0.50, got {max_dd}"


def test_sharpe_ratio_zero_volatility():
    """Verifies Sharpe Ratio safely returns 0.0 instead of NaN/inf on flat returns."""
    flat_returns = pd.Series([0.0, 0.0, 0.0, 0.0, 0.0])
    assert calculate_sharpe_ratio(flat_returns) == 0.0