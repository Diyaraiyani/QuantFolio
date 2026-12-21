# src/optimizer.py
import itertools
import pandas as pd
from backtester import Backtester
from metrics import calculate_max_drawdown, calculate_sharpe_ratio
from strategies.sma_crossover import SMACrossoverStrategy


def optimize_sma_crossover(
    data: pd.DataFrame,
    short_windows: list[int],
    long_windows: list[int],
    initial_capital: float = 10000.0,
    commission: float = 0.001,
) -> pd.DataFrame:
    """
    Runs a grid search over all valid (short_window, long_window) pairs
    and ranks them by annualized Sharpe Ratio.
    """
    engine = Backtester(initial_capital=initial_capital, commission=commission)
    records = []

    for short_w, long_w in itertools.product(short_windows, long_windows):
        # Skip invalid combinations where the fast window isn't shorter than the slow window
        if short_w >= long_w:
            continue

        strategy = SMACrossoverStrategy(short_window=short_w, long_window=long_w)
        results = engine.run(data, strategy)

        total_return = (results['Portfolio_Value'].iloc[-1] / initial_capital - 1) * 100
        sharpe = calculate_sharpe_ratio(results['Strategy_Return'])
        max_dd = calculate_max_drawdown(results['Portfolio_Value']) * 100
        num_trades = int(results['Position'].diff().abs().sum())

        records.append({
            'Short_Window': short_w,
            'Long_Window': long_w,
            'Return (%)': round(total_return, 2),
            'Sharpe_Ratio': round(sharpe, 2),
            'Max_Drawdown (%)': round(max_dd, 2),
            'Trades': num_trades,
        })

    results_df = pd.DataFrame(records)
    return results_df.sort_values(by='Sharpe_Ratio', ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    from data_fetcher import fetch_data

    print("Fetching AAPL data (2022–2024) for grid search...")
    df = fetch_data(["AAPL"], "2022-01-01", "2024-01-01")

    short_grid = [5, 10, 15, 20, 30]
    long_grid = [30, 50, 75, 100, 150]

    print("Running Grid Search across parameter combinations...")
    leaderboard = optimize_sma_crossover(df, short_grid, long_grid)

    print("\n--- Top 5 SMA Crossover Parameter Sets (Ranked by Sharpe Ratio) ---")
    print(leaderboard.head(5).to_string(index=False))