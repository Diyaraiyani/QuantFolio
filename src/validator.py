# src/validator.py
import os
import pandas as pd
from backtester import Backtester
from metrics import calculate_max_drawdown, calculate_sharpe_ratio
from optimizer import optimize_sma_crossover
from strategies.sma_crossover import SMACrossoverStrategy


def train_test_validate(
    data: pd.DataFrame,
    short_windows: list[int],
    long_windows: list[int],
    train_ratio: float = 0.7,
    initial_capital: float = 10000.0,
    commission: float = 0.001,
) -> dict:
    """
    Splits data chronologically into In-Sample (Train) and Out-of-Sample (Test).
    Optimizes SMA parameters on Train, then evaluates the winner on unseen Test data.
    """
    if data.empty:
        raise ValueError("Input DataFrame is empty. Check your internet/DNS or cached CSV.")

    # 1. Chronological Split (NEVER shuffle time-series data!)
    split_idx = int(len(data) * train_ratio)
    train_df = data.iloc[:split_idx].copy()
    test_df = data.iloc[split_idx:].copy()

    print(f"Train (In-Sample) : {train_df.index[0].date()} -> {train_df.index[-1].date()} ({len(train_df)} days)")
    print(f"Test (Out-of-Sample): {test_df.index[0].date()} -> {test_df.index[-1].date()} ({len(test_df)} days)")

    # 2. Optimize ONLY on the Train set
    leaderboard = optimize_sma_crossover(
        train_df, short_windows, long_windows, initial_capital=initial_capital, commission=commission
    )
    best = leaderboard.iloc[0]
    best_short = int(best['Short_Window'])
    best_long = int(best['Long_Window'])

    print(f"\nBest In-Sample Parameters: SMA({best_short}/{best_long}) | Train Sharpe: {best['Sharpe_Ratio']:.2f}")

    # 3. Evaluate the winning parameters on the unseen Test set
    engine = Backtester(initial_capital=initial_capital, commission=commission)
    best_strategy = SMACrossoverStrategy(short_window=best_short, long_window=best_long)
    test_results = engine.run(test_df, best_strategy)

    test_return = (test_results['Portfolio_Value'].iloc[-1] / initial_capital - 1) * 100
    bench_return = (test_results['Benchmark_Value'].iloc[-1] / initial_capital - 1) * 100
    test_sharpe = calculate_sharpe_ratio(test_results['Strategy_Return'])
    test_max_dd = calculate_max_drawdown(test_results['Portfolio_Value']) * 100

    report = {
        "Best Params": f"SMA({best_short}/{best_long})",
        "Train Sharpe": round(float(best['Sharpe_Ratio']), 2),
        "Test Sharpe": round(test_sharpe, 2),
        "Test Strategy Return": f"{test_return:.2f}%",
        "Test Buy & Hold Return": f"{bench_return:.2f}%",
        "Test Max Drawdown": f"{test_max_dd:.2f}%",
    }

    print("\n--- Out-of-Sample Validation Report ---")
    for key, value in report.items():
        print(f"{key:<24}: {value}")

    return report


if __name__ == "__main__":
    from data_fetcher import fetch_data

    cache_file = "aapl_2020_2024.csv"

    # Load from local cache if available; otherwise download and cache it
    if os.path.exists(cache_file):
        print(f"Loading cached data from {cache_file}...")
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
    else:
        print("Fetching AAPL data (2020–2024)...")
        df = fetch_data(["AAPL"], "2020-01-01", "2024-01-01")
        if not df.empty:
            df.to_csv(cache_file)

    short_grid = [5, 10, 15, 20, 30]
    long_grid = [30, 50, 75, 100, 150]

    train_test_validate(df, short_grid, long_grid, train_ratio=0.7)