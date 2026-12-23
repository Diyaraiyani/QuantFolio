# src/portfolio.py
import os
import pandas as pd
from backtester import Backtester
from metrics import (
    calculate_annualized_return,
    calculate_max_drawdown,
    calculate_sharpe_ratio,
)
from strategies.base import TradingStrategy


class PortfolioBacktester:
    """
    Runs a TradingStrategy across multiple assets with capital allocation
    and aggregates portfolio-level equity and risk metrics.
    """

    def __init__(
        self,
        initial_capital: float = 10000.0,
        commission: float = 0.001,
        weights: dict[str, float] | None = None,
    ):
        self.initial_capital = initial_capital
        self.commission = commission
        self.weights = weights

    def run(self, data_dict: dict[str, pd.DataFrame], strategy: TradingStrategy) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Executes the strategy across all tickers in data_dict.

        Returns:
            portfolio_df: Combined daily Portfolio_Value, Benchmark_Value, and Strategy_Return.
            asset_summary: Per-asset breakdown of returns, Sharpe, and Max Drawdown.
        """
        tickers = list(data_dict.keys())
        if not tickers:
            raise ValueError("data_dict cannot be empty.")

        # Default to equal-weight allocation if custom weights aren't provided
        if self.weights is None:
            weights = {t: 1.0 / len(tickers) for t in tickers}
        else:
            total_w = sum(self.weights.values())
            if not (0.999 <= total_w <= 1.001):
                raise ValueError(f"Weights must sum to 1.0 (got {total_w:.4f}).")
            weights = self.weights

        equity_curves = {}
        benchmark_curves = {}
        asset_records = []

        for ticker, df in data_dict.items():
            allocated_capital = self.initial_capital * weights[ticker]
            engine = Backtester(initial_capital=allocated_capital, commission=self.commission)
            res = engine.run(df, strategy)

            equity_curves[ticker] = res['Portfolio_Value']
            benchmark_curves[ticker] = res['Benchmark_Value']

            asset_return = (res['Portfolio_Value'].iloc[-1] / allocated_capital - 1) * 100
            asset_sharpe = calculate_sharpe_ratio(res['Strategy_Return'])
            asset_dd = calculate_max_drawdown(res['Portfolio_Value']) * 100

            asset_records.append({
                'Ticker': ticker,
                'Weight': f"{weights[ticker] * 100:.1f}%",
                'Allocated ($)': round(allocated_capital, 2),
                'Final Value ($)': round(res['Portfolio_Value'].iloc[-1], 2),
                'Return (%)': round(asset_return, 2),
                'Sharpe': round(asset_sharpe, 2),
                'Max DD (%)': round(asset_dd, 2),
            })

        # Align all asset equity curves by date and sum them into the total portfolio
        combined_equity = pd.DataFrame(equity_curves).ffill().sum(axis=1)
        combined_benchmark = pd.DataFrame(benchmark_curves).ffill().sum(axis=1)

        portfolio_df = pd.DataFrame({
            'Portfolio_Value': combined_equity,
            'Benchmark_Value': combined_benchmark,
        })
        portfolio_df['Strategy_Return'] = portfolio_df['Portfolio_Value'].pct_change().fillna(0)
        portfolio_df['Market_Return'] = portfolio_df['Benchmark_Value'].pct_change().fillna(0)

        asset_summary = pd.DataFrame(asset_records)
        return portfolio_df, asset_summary

    def summarize(self, portfolio_df: pd.DataFrame, asset_summary: pd.DataFrame):
        """Prints both the per-asset breakdown and the combined portfolio tearsheet."""
        print("\n--- Per-Asset Breakdown ---")
        print(asset_summary.to_string(index=False))

        final_val = portfolio_df['Portfolio_Value'].iloc[-1]
        bench_val = portfolio_df['Benchmark_Value'].iloc[-1]
        total_ret = (final_val / self.initial_capital - 1) * 100
        bench_ret = (bench_val / self.initial_capital - 1) * 100
        cagr = calculate_annualized_return(portfolio_df['Strategy_Return']) * 100
        sharpe = calculate_sharpe_ratio(portfolio_df['Strategy_Return'])
        max_dd = calculate_max_drawdown(portfolio_df['Portfolio_Value']) * 100

        print("\n--- Combined Portfolio Summary ---")
        print(f"{'Initial Capital':<25}: ${self.initial_capital:,.2f}")
        print(f"{'Final Portfolio Value':<25}: ${final_val:,.2f}")
        print(f"{'Portfolio Return':<25}: {total_ret:.2f}%")
        print(f"{'Buy & Hold Benchmark':<25}: {bench_ret:.2f}%")
        print(f"{'Portfolio CAGR':<25}: {cagr:.2f}%")
        print(f"{'Portfolio Sharpe Ratio':<25}: {sharpe:.2f}")
        print(f"{'Portfolio Max Drawdown':<25}: {max_dd:.2f}%")


if __name__ == "__main__":
    from data_fetcher import fetch_data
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

    strategy = SMACrossoverStrategy(short_window=20, long_window=50)
    portfolio = PortfolioBacktester(initial_capital=10000.0, commission=0.001)

    portfolio_df, asset_summary = portfolio.run(data_dict, strategy)
    portfolio.summarize(portfolio_df, asset_summary)