# main.py
import argparse
import os
import sys
import pandas as pd

# Add src/ to Python's module search path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

from backtester import Backtester
from dashboard import plot_backtest
from data_fetcher import fetch_data
from efficient_frontier import simulate_efficient_frontier
from metrics import generate_tearsheet
from portfolio import PortfolioBacktester
from portfolio_optimizer import optimize_portfolio_weights
from strategies.bollinger_bands import BollingerBandsStrategy
from strategies.rsi_mean_reversion import RSIMeanReversionStrategy
from strategies.sma_crossover import SMACrossoverStrategy
from validator import train_test_validate
from walk_forward import print_walk_forward_report, run_walk_forward
from compare import compare_strategies, plot_strategy_comparison
from cost_sensitivity import plot_cost_sensitivity, run_cost_sensitivity
from monte_carlo import plot_monte_carlo, print_monte_carlo_report, run_monte_carlo_stress_test


def load_ticker_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Loads market data from local cache if available, otherwise fetches and caches it."""
    os.makedirs("data_cache", exist_ok=True)
    cache_path = f"data_cache/{ticker}_{start}_{end}.csv"

    if os.path.exists(cache_path):
        return pd.read_csv(cache_path, index_col=0, parse_dates=True)

    print(f"Fetching {ticker} ({start} to {end})...")
    df = fetch_data([ticker], start, end)
    if df.empty:
        raise ValueError(f"Failed to download data for {ticker}. Check your internet/DNS.")
    df.to_csv(cache_path)
    return df


def get_strategy(name: str):
    if name == "sma":
        return SMACrossoverStrategy(short_window=20, long_window=50), "SMA Crossover (20/50)"
    elif name == "rsi":
        return RSIMeanReversionStrategy(window=14, oversold=30, overbought=70), "RSI Mean Reversion (14)"
    elif name == "bb":
        return BollingerBandsStrategy(window=20, num_std=2.0), "Bollinger Bands (20, 2σ)"
    raise ValueError(f"Unknown strategy: {name}")


def main():
    parser = argparse.ArgumentParser(description="QuantFolio — Modular Quantitative Trading Engine")
    parser.add_argument(
        "--mode",
        choices=["backtest", "validate", "walk_forward", "portfolio", "frontier","compare","costs","stress"],
        default="backtest",
        help="Execution mode (default: backtest)",
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=["AAPL"],
        help="One or more stock tickers (e.g., --tickers AAPL MSFT GOOGL AMZN)",
    )
    parser.add_argument("--start", default="2022-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2024-01-01", help="End date (YYYY-MM-DD)")
    parser.add_argument("--strategy", choices=["sma", "rsi", "bb"], default="sma", help="Trading strategy")
    parser.add_argument("--capital", type=float, default=10000.0, help="Initial capital in USD")
    parser.add_argument("--optimize", action="store_true", help="Use MPT Max-Sharpe weights in portfolio mode")
    parser.add_argument("--plot", action="store_true", help="Open interactive Plotly dashboard")
    parser.add_argument("--sims", type=int, default=1000, help="Number of Monte Carlo simulations (stress mode)")
    parser.add_argument("--block-size", type=int, default=5, help="Bootstrap block length in days (stress mode)")
    args = parser.parse_args()
    strategy, strategy_label = get_strategy(args.strategy)

    if args.mode == "backtest":
        ticker = args.tickers[0]
        df = load_ticker_data(ticker, args.start, args.end)
        engine = Backtester(initial_capital=args.capital, commission=0.001)
        results = engine.run(df, strategy)
        engine.summarize(results)
        generate_tearsheet(results)
        if args.plot:
            plot_backtest(results, ticker=ticker, strategy_name=strategy_label)

    elif args.mode == "validate":
        ticker = args.tickers[0]
        df = load_ticker_data(ticker, args.start, args.end)
        train_test_validate(df, short_windows=[5, 10, 15, 20, 30], long_windows=[30, 50, 75, 100, 150])

    elif args.mode == "walk_forward":
        ticker = args.tickers[0]
        df = load_ticker_data(ticker, args.start, args.end)
        stitched, summary = run_walk_forward(
            df,
            short_windows=[5, 10, 15, 20, 30],
            long_windows=[30, 50, 75, 100, 150],
            train_size=252,
            test_size=63,
            initial_capital=args.capital,
        )
        print_walk_forward_report(stitched, summary, initial_capital=args.capital)

    elif args.mode == "portfolio":
        data_dict = {t: load_ticker_data(t, args.start, args.end) for t in args.tickers}
        weights = optimize_portfolio_weights(data_dict) if args.optimize else None
        if weights:
            print("\n--- Optimal Max-Sharpe Weights ---")
            for t, w in weights.items():
                print(f"{t:<8}: {w * 100:.2f}%")
        engine = PortfolioBacktester(initial_capital=args.capital, commission=0.001, weights=weights)
        port_df, asset_summary = engine.run(data_dict, strategy)
        engine.summarize(port_df, asset_summary)

    elif args.mode == "frontier":
        data_dict = {t: load_ticker_data(t, args.start, args.end) for t in args.tickers}
        simulate_efficient_frontier(data_dict, num_portfolios=5000)

    elif args.mode == "compare":
        ticker = args.tickers[0]
        df = load_ticker_data(ticker, args.start, args.end)
        leaderboard, results_map = compare_strategies(df, initial_capital=args.capital)
        print(f"\n--- Strategy Comparison Matrix: {ticker} ({args.start} to {args.end}) ---")
        print(leaderboard.to_string(index=False))
        if args.plot:
            plot_strategy_comparison(results_map, ticker=ticker)

    elif args.mode == "costs":
        ticker = args.tickers[0]
        df = load_ticker_data(ticker, args.start, args.end)
        results_df, summary_df, bench_returns = run_cost_sensitivity(df, initial_capital=args.capital)
        print(f"\n--- Cost Sensitivity Summary: {ticker} ({args.start} to {args.end}) ---")
        print(summary_df.to_string(index=False))
        if args.plot:
            plot_cost_sensitivity(results_df, bench_returns, ticker=ticker)
    elif args.mode == "stress":
        ticker = args.tickers[0]
        df = load_ticker_data(ticker, args.start, args.end)
        engine = Backtester(initial_capital=args.capital, commission=0.001)
        results = engine.run(df, strategy)
        paths, summary = run_monte_carlo_stress_test(
            results,
            num_simulations=args.sims,
            initial_capital=args.capital,
            block_size=args.block_size,
        )
        print_monte_carlo_report(summary, ticker=ticker, strategy_name=strategy_label)
        if args.plot:
            plot_monte_carlo(
                results,
                paths,
                initial_capital=args.capital,
                ticker=ticker,
                strategy_name=strategy_label,
            )

if __name__ == "__main__":
    main()