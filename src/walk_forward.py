# src/walk_forward.py
import os
import pandas as pd
from backtester import Backtester
from metrics import (
    calculate_annualized_return,
    calculate_max_drawdown,
    calculate_sharpe_ratio,
)
from optimizer import optimize_sma_crossover
from strategies.sma_crossover import SMACrossoverStrategy


def run_walk_forward(
    data: pd.DataFrame,
    short_windows: list[int],
    long_windows: list[int],
    train_size: int = 252,
    test_size: int = 63,
    initial_capital: float = 10000.0,
    commission: float = 0.001,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Performs rolling Walk-Forward Validation:
    - Optimizes SMA parameters on `train_size` days (default: ~1 trading year)
    - Evaluates the best parameters on the next `test_size` unseen days (default: ~1 quarter)
    - Rolls forward by `test_size` days and stitches all out-of-sample returns together.
    """
    if len(data) < train_size + test_size:
        raise ValueError(
            f"Not enough data ({len(data)} rows) for train_size={train_size} + test_size={test_size}."
        )

    engine = Backtester(initial_capital=initial_capital, commission=commission)
    oos_segments = []
    fold_records = []

    start_idx = 0
    fold = 1

    while start_idx + train_size + test_size <= len(data):
        train_df = data.iloc[start_idx : start_idx + train_size].copy()
        test_df = data.iloc[start_idx + train_size : start_idx + train_size + test_size].copy()

        # 1. Optimize ONLY on the rolling training window
        leaderboard = optimize_sma_crossover(
            train_df,
            short_windows,
            long_windows,
            initial_capital=initial_capital,
            commission=commission,
        )
        best = leaderboard.iloc[0]
        best_short = int(best["Short_Window"])
        best_long = int(best["Long_Window"])

        # 2. Test the winning parameters on the unseen out-of-sample window
        strategy = SMACrossoverStrategy(short_window=best_short, long_window=best_long)
        test_res = engine.run(test_df, strategy)

        oos_segments.append(test_res[["Strategy_Return", "Market_Return"]])

        fold_return = ((1 + test_res["Strategy_Return"]).prod() - 1) * 100
        fold_sharpe = calculate_sharpe_ratio(test_res["Strategy_Return"])

        fold_records.append({
            "Fold": fold,
            "Test_Start": test_df.index[0].strftime("%Y-%m-%d"),
            "Test_End": test_df.index[-1].strftime("%Y-%m-%d"),
            "Best_Params": f"SMA({best_short}/{best_long})",
            "Train_Sharpe": round(float(best["Sharpe_Ratio"]), 2),
            "Test_Return (%)": round(fold_return, 2),
            "Test_Sharpe": round(fold_sharpe, 2),
        })

        start_idx += test_size
        fold += 1

    # 3. Stitch all out-of-sample returns into one continuous equity curve
    stitched_df = pd.concat(oos_segments)
    stitched_df["Portfolio_Value"] = initial_capital * (1 + stitched_df["Strategy_Return"]).cumprod()
    stitched_df["Benchmark_Value"] = initial_capital * (1 + stitched_df["Market_Return"]).cumprod()

    folds_summary = pd.DataFrame(fold_records)
    return stitched_df, folds_summary


def print_walk_forward_report(
    stitched_df: pd.DataFrame, folds_summary: pd.DataFrame, initial_capital: float = 10000.0
):
    print("\n--- Walk-Forward Fold Breakdown ---")
    print(folds_summary.to_string(index=False))

    final_val = stitched_df["Portfolio_Value"].iloc[-1]
    bench_val = stitched_df["Benchmark_Value"].iloc[-1]
    total_ret = (final_val / initial_capital - 1) * 100
    bench_ret = (bench_val / initial_capital - 1) * 100
    cagr = calculate_annualized_return(stitched_df["Strategy_Return"]) * 100
    sharpe = calculate_sharpe_ratio(stitched_df["Strategy_Return"])
    max_dd = calculate_max_drawdown(stitched_df["Portfolio_Value"]) * 100

    print("\n--- Stitched Out-of-Sample Summary ---")
    print(f"{'Total Folds':<25}: {len(folds_summary)}")
    print(f"{'Final Portfolio Value':<25}: ${final_val:,.2f}")
    print(f"{'OOS Strategy Return':<25}: {total_ret:.2f}%")
    print(f"{'OOS Buy & Hold Return':<25}: {bench_ret:.2f}%")
    print(f"{'OOS CAGR':<25}: {cagr:.2f}%")
    print(f"{'OOS Sharpe Ratio':<25}: {sharpe:.2f}")
    print(f"{'OOS Max Drawdown':<25}: {max_dd:.2f}%")


if __name__ == "__main__":
    from data_fetcher import fetch_data

    cache_file = "aapl_2020_2024.csv"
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

    print("Running Rolling Walk-Forward Validation (1-year train / 1-quarter test)...")
    stitched, summary = run_walk_forward(
        df, short_grid, long_grid, train_size=252, test_size=63
    )
    print_walk_forward_report(stitched, summary)