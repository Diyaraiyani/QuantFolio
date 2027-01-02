# tests/test_metrics.py
import os
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from metrics import (
    calculate_annualized_return,
    calculate_calmar_ratio,
    calculate_cvar,
    calculate_max_drawdown,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
    calculate_var,
    generate_tearsheet,
)


def test_sortino_exceeds_sharpe_for_upside_volatility():
    """Sortino should exceed Sharpe when volatility is driven mostly by upside spikes."""
    returns = pd.Series([0.05, 0.002, -0.005, 0.06, 0.001, -0.004, 0.04, 0.002] * 10)
    sharpe = calculate_sharpe_ratio(returns)
    sortino = calculate_sortino_ratio(returns)

    assert sortino > sharpe


def test_sortino_zero_downside_returns_zero():
    """Returns strictly above the daily risk-free rate should return 0.0 safely (no div-by-zero)."""
    returns = pd.Series([0.01, 0.02, 0.015, 0.01] * 10)
    assert calculate_sortino_ratio(returns) == 0.0


def test_calmar_ratio_accuracy():
    """Verifies Calmar equals CAGR divided by absolute Max Drawdown."""
    # 252 trading days: starts at 100, drops to 80 (-20% DD), recovers to 120 (+20% CAGR)
    equity_values = np.concatenate([
        np.linspace(100.0, 80.0, 63),
        np.linspace(80.0, 120.0, 190)[1:],
    ])
    equity = pd.Series(equity_values)
    returns = equity.pct_change().dropna()

    cagr = calculate_annualized_return(returns)
    max_dd = calculate_max_drawdown(equity)
    calmar = calculate_calmar_ratio(returns, equity)

    assert max_dd == pytest.approx(-0.20, rel=1e-4)
    assert calmar == pytest.approx(cagr / 0.20, rel=1e-4)


def test_var_and_cvar_tail_properties():
    """Verifies CVaR is always <= VaR and matches the mean of tail losses."""
    # 20 daily returns: worst 2 are -0.10 and -0.05
    returns = pd.Series(
        [-0.10, -0.05, -0.02, -0.01] + [0.005] * 16
    )
    var_95 = calculate_var(returns, confidence_level=0.95)
    cvar_95 = calculate_cvar(returns, confidence_level=0.95)

    assert var_95 < 0
    assert cvar_95 <= var_95
    assert cvar_95 == pytest.approx(-0.10, rel=1e-4)


def test_generate_tearsheet_contains_institutional_metrics():
    """Verifies generate_tearsheet returns all core and institutional risk keys."""
    dates = pd.date_range("2023-01-01", periods=30)
    rng = np.random.default_rng(7)
    strat_rets = pd.Series(rng.normal(0.001, 0.015, 30), index=dates)
    equity = 10000.0 * (1.0 + strat_rets).cumprod()

    df = pd.DataFrame({
        "Portfolio_Value": equity,
        "Strategy_Return": strat_rets,
        "Position": np.ones(30, dtype=int),
    })

    tearsheet = generate_tearsheet(df)
    expected_keys = {
        "Sharpe Ratio",
        "Sortino Ratio",
        "Calmar Ratio",
        "Max Drawdown",
        "Daily Historical VaR (95%)",
        "Daily CVaR / ES (95%)",
    }
    assert expected_keys.issubset(tearsheet.keys())