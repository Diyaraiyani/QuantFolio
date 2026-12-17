# src/metrics.py
import numpy as np
import pandas as pd


def calculate_annualized_return(returns: pd.Series, trading_days: int = 252) -> float:
    """Calculates the Compound Annual Growth Rate (CAGR) from daily returns."""
    total_return = (1 + returns).prod()
    num_years = len(returns) / trading_days
    if num_years == 0:
        return 0.0
    return (total_return ** (1 / num_years)) - 1


def calculate_annualized_volatility(returns: pd.Series, trading_days: int = 252) -> float:
    """Calculates the annualized standard deviation of daily returns."""
    return returns.std() * np.sqrt(trading_days)


def calculate_sharpe_ratio(
    returns: pd.Series, risk_free_rate: float = 0.02, trading_days: int = 252
) -> float:
    """Calculates the annualized Sharpe Ratio."""
    excess_returns = returns - (risk_free_rate / trading_days)
    std = excess_returns.std()
    if std == 0 or np.isnan(std):
        return 0.0
    return (excess_returns.mean() / std) * np.sqrt(trading_days)


def calculate_max_drawdown(portfolio_values: pd.Series) -> float:
    """Calculates the Maximum Drawdown (largest peak-to-trough percentage drop)."""
    rolling_max = portfolio_values.cummax()
    drawdown = (portfolio_values - rolling_max) / rolling_max
    return drawdown.min()


def calculate_win_rate(returns: pd.Series, positions: pd.Series) -> float:
    """Calculates the percentage of active trading days with positive returns."""
    active_returns = returns[positions != 0]
    if len(active_returns) == 0:
        return 0.0
    return (active_returns > 0).sum() / len(active_returns)


def generate_tearsheet(results: pd.DataFrame, risk_free_rate: float = 0.02) -> dict:
    """Compiles all risk and performance metrics into a formatted tearsheet."""
    strat_returns = results['Strategy_Return']
    port_values = results['Portfolio_Value']
    positions = results['Position']

    cagr = calculate_annualized_return(strat_returns)
    volatility = calculate_annualized_volatility(strat_returns)
    sharpe = calculate_sharpe_ratio(strat_returns, risk_free_rate=risk_free_rate)
    max_dd = calculate_max_drawdown(port_values)
    win_rate = calculate_win_rate(strat_returns, positions)

    metrics = {
        "Annualized Return (CAGR)": f"{cagr * 100:.2f}%",
        "Annualized Volatility": f"{volatility * 100:.2f}%",
        "Sharpe Ratio": f"{sharpe:.2f}",
        "Maximum Drawdown": f"{max_dd * 100:.2f}%",
        "Active-Day Win Rate": f"{win_rate * 100:.2f}%",
    }

    print("\n--- Risk & Performance Tearsheet ---")
    for key, value in metrics.items():
        print(f"{key:<28}: {value}")

    return metrics


if __name__ == "__main__":
    from data_fetcher import fetch_data
    from features import add_moving_averages
    from strategies.sma_crossover import SMACrossoverStrategy
    from backtester import Backtester

    print("Running full backtest & risk analysis for AAPL (2023)...")
    df = fetch_data(["AAPL"], "2023-01-01", "2024-01-01")
    df = add_moving_averages(df, short_window=20, long_window=50)

    strategy = SMACrossoverStrategy(short_window=20, long_window=50)
    engine = Backtester(initial_capital=10000.0, commission=0.001)

    results = engine.run(df, strategy)
    engine.summarize(results)
    generate_tearsheet(results)