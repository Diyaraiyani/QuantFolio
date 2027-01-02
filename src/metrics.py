# src/metrics.py
import numpy as np
import pandas as pd


def calculate_annualized_return(returns: pd.Series, trading_days: int = 252) -> float:
    """Calculates Compound Annual Growth Rate (CAGR) from a series of daily returns."""
    clean = returns.dropna()
    if len(clean) == 0:
        return 0.0
    compounded = float((1.0 + clean).prod())
    if compounded <= 0:
        return -1.0
    return float(compounded ** (trading_days / len(clean)) - 1.0)


def calculate_annualized_volatility(returns: pd.Series, trading_days: int = 252) -> float:
    """Calculates annualized standard deviation of daily returns."""
    clean = returns.dropna()
    if len(clean) < 2:
        return 0.0
    return float(clean.std() * np.sqrt(trading_days))


def calculate_sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.02,
    trading_days: int = 252,
) -> float:
    """Calculates the annualized Sharpe Ratio."""
    clean = returns.dropna()
    if len(clean) < 2:
        return 0.0
    std = float(clean.std())
    if np.isclose(std, 0.0) or np.isnan(std):
        return 0.0
    daily_rf = risk_free_rate / trading_days
    excess_mean = float((clean - daily_rf).mean())
    return float(np.sqrt(trading_days) * excess_mean / std)


def calculate_sortino_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.02,
    trading_days: int = 252,
) -> float:
    """
    Calculates the annualized Sortino Ratio using full-sample target downside deviation
    (penalizing only returns below the daily risk-free threshold).
    """
    clean = returns.dropna()
    if len(clean) < 2:
        return 0.0
    daily_rf = risk_free_rate / trading_days
    excess = clean - daily_rf
    downside_diff = np.minimum(excess.to_numpy(dtype=float), 0.0)
    downside_dev = float(np.sqrt(np.mean(downside_diff ** 2)))
    if np.isclose(downside_dev, 0.0):
        return 0.0
    return float(np.sqrt(trading_days) * float(excess.mean()) / downside_dev)


def calculate_max_drawdown(equity_curve: pd.Series) -> float:
    """Calculates maximum peak-to-trough percentage drawdown (returned as a negative float)."""
    clean = equity_curve.dropna()
    if len(clean) == 0:
        return 0.0
    rolling_max = clean.cummax()
    drawdowns = (clean - rolling_max) / rolling_max
    return float(drawdowns.min())


def calculate_calmar_ratio(
    returns: pd.Series,
    equity_curve: pd.Series,
    trading_days: int = 252,
) -> float:
    """Calculates the Calmar Ratio (CAGR divided by absolute Maximum Drawdown)."""
    max_dd = abs(calculate_max_drawdown(equity_curve))
    if np.isclose(max_dd, 0.0):
        return 0.0
    cagr = calculate_annualized_return(returns, trading_days=trading_days)
    return float(cagr / max_dd)


def calculate_var(returns: pd.Series, confidence_level: float = 0.95) -> float:
    """
    Calculates Historical daily Value at Risk (VaR) at the given confidence level.
    Returned as a decimal (e.g., -0.025 indicates a 2.5% worst daily loss threshold).
    """
    clean = returns.dropna().to_numpy(dtype=float)
    if len(clean) == 0:
        return 0.0
    alpha = (1.0 - confidence_level) * 100.0
    return float(np.percentile(clean, alpha))


def calculate_cvar(returns: pd.Series, confidence_level: float = 0.95) -> float:
    """
    Calculates Historical daily Conditional Value at Risk (CVaR / Expected Shortfall):
    the average return across all days worse than or equal to the VaR threshold.
    """
    clean = returns.dropna().to_numpy(dtype=float)
    if len(clean) == 0:
        return 0.0
    var_threshold = calculate_var(returns, confidence_level=confidence_level)
    tail_losses = clean[clean <= var_threshold]
    if len(tail_losses) == 0:
        return var_threshold
    return float(tail_losses.mean())


def generate_tearsheet(
    results: pd.DataFrame,
    risk_free_rate: float = 0.02,
    confidence_level: float = 0.95,
) -> dict:
    """Prints and returns a full institutional risk & performance tearsheet."""
    strat_returns = results["Strategy_Return"]
    equity = results["Portfolio_Value"]

    cagr = calculate_annualized_return(strat_returns) * 100
    ann_vol = calculate_annualized_volatility(strat_returns) * 100
    sharpe = calculate_sharpe_ratio(strat_returns, risk_free_rate=risk_free_rate)
    sortino = calculate_sortino_ratio(strat_returns, risk_free_rate=risk_free_rate)
    max_dd = calculate_max_drawdown(equity) * 100
    calmar = calculate_calmar_ratio(strat_returns, equity)
    var_95 = calculate_var(strat_returns, confidence_level=confidence_level) * 100
    cvar_95 = calculate_cvar(strat_returns, confidence_level=confidence_level) * 100

    if "Position" in results.columns:
        active_returns = strat_returns[results["Position"] != 0]
    else:
        active_returns = strat_returns.iloc[1:]
    win_rate = float((active_returns > 0).mean() * 100) if len(active_returns) > 0 else 0.0

    conf_pct = int(round(confidence_level * 100))
    tearsheet = {
        "Annualized Return (CAGR)": f"{cagr:.2f}%",
        "Annualized Volatility": f"{ann_vol:.2f}%",
        "Sharpe Ratio": f"{sharpe:.2f}",
        "Sortino Ratio": f"{sortino:.2f}",
        "Calmar Ratio": f"{calmar:.2f}",
        "Max Drawdown": f"{max_dd:.2f}%",
        f"Daily Historical VaR ({conf_pct}%)": f"{var_95:.2f}%",
        f"Daily CVaR / ES ({conf_pct}%)": f"{cvar_95:.2f}%",
        "Active-Day Win Rate": f"{win_rate:.2f}%",
    }

    print("\n--- Institutional Risk & Performance Tearsheet ---")
    for metric, value in tearsheet.items():
        print(f"{metric:<30}: {value}")

    return tearsheet