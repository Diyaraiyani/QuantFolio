# src/portfolio_optimizer.py
import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def optimize_portfolio_weights(
    data_dict: dict[str, pd.DataFrame],
    risk_free_rate: float = 0.02,
    trading_days: int = 252,
) -> dict[str, float]:
    """
    Solves for the long-only portfolio weights that maximize the annualized Sharpe Ratio
    using Modern Portfolio Theory (mean-variance optimization).
    """
    tickers = list(data_dict.keys())
    num_assets = len(tickers)

    # Align closing prices and compute daily returns
    prices = pd.DataFrame({t: df['Close'] for t, df in data_dict.items()}).dropna()
    daily_returns = prices.pct_change().dropna()

    # Annualized expected returns and covariance matrix
    mean_returns = daily_returns.mean() * trading_days
    cov_matrix = daily_returns.cov() * trading_days

    def negative_sharpe(weights: np.ndarray) -> float:
        port_return = np.dot(weights, mean_returns)
        port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        if port_vol == 0:
            return 0.0
        return -(port_return - risk_free_rate) / port_vol

    # Constraints: weights must sum to 1.0; Bounds: 0% to 100% per asset (long-only)
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},)
    bounds = tuple((0.0, 1.0) for _ in range(num_assets))
    initial_guess = np.array([1.0 / num_assets] * num_assets)

    result = minimize(
        negative_sharpe,
        initial_guess,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
    )

    if not result.success:
        raise RuntimeError(f"Optimization failed: {result.message}")

    return {ticker: float(weight) for ticker, weight in zip(tickers, result.x)}


if __name__ == "__main__":
    from data_fetcher import fetch_data
    from portfolio import PortfolioBacktester
    from strategies.sma_crossover import SMACrossoverStrategy

    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN"]
    data_dict = {}
    os.makedirs("data_cache", exist_ok=True)

    for ticker in tickers:
        cache_path = f"data_cache/{ticker}_2022_2024.csv"
        if os.path.exists(cache_path):
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        else:
            print(f"Fetching {ticker} (2022–2024)...")
            df = fetch_data([ticker], "2022-01-01", "2024-01-01")
            if not df.empty:
                df.to_csv(cache_path)

        if not df.empty:
            data_dict[ticker] = df

    # 1. Solve for Max-Sharpe weights
    optimal_weights = optimize_portfolio_weights(data_dict)
    print("\n--- Optimal Max-Sharpe Weights ---")
    for t, w in optimal_weights.items():
        print(f"{t:<8}: {w * 100:.2f}%")

    strategy = SMACrossoverStrategy(short_window=20, long_window=50)

    # 2. Compare Equal-Weight vs. Optimized Portfolio
    print("\n================ EQUAL-WEIGHT PORTFOLIO ================")
    eq_engine = PortfolioBacktester(initial_capital=10000.0, commission=0.001)
    eq_port, eq_summary = eq_engine.run(data_dict, strategy)
    eq_engine.summarize(eq_port, eq_summary)

    print("\n============== MAX-SHARPE OPTIMIZED PORTFOLIO ==============")
    opt_engine = PortfolioBacktester(
        initial_capital=10000.0, commission=0.001, weights=optimal_weights
    )
    opt_port, opt_summary = opt_engine.run(data_dict, strategy)
    opt_engine.summarize(opt_port, opt_summary)