# src/backtester.py
import numpy as np
import pandas as pd
from strategies.base import TradingStrategy


class Backtester:
    """
    Vectorized backtesting engine for evaluating TradingStrategy implementations.
    """

    def __init__(self, initial_capital: float = 10000.0, commission: float = 0.001):
        """
        Args:
            initial_capital (float): Starting cash in USD.
            commission (float): Transaction fee per trade (0.001 = 0.1%).
        """
        self.initial_capital = initial_capital
        self.commission = commission

    def run(self, data: pd.DataFrame, strategy: TradingStrategy) -> pd.DataFrame:
        """
        Executes the strategy on historical market data and computes portfolio equity.
        """
        df = data.copy()

        # 1. Generate trade signals (1 = Buy, -1 = Sell, 0 = Hold)
        df['Signal'] = strategy.generate_signals(df)

        # 2. Convert discrete signals into continuous holdings (1 = Invested, 0 = Cash)
        holdings = df['Signal'].replace({1: 1, -1: 0, 0: np.nan}).ffill().fillna(0)

        # 3. Shift by 1 day to prevent Look-Ahead Bias (act on today's signal tomorrow)
        df['Position'] = holdings.shift(1).fillna(0)

        # 4. Calculate daily market returns and strategy returns
        df['Market_Return'] = df['Close'].pct_change().fillna(0)
        df['Strategy_Return'] = df['Market_Return'] * df['Position']

        # 5. Deduct commission on days when a trade is executed
        trades = df['Position'].diff().abs().fillna(0)
        df['Strategy_Return'] = df['Strategy_Return'] - (trades * self.commission)

        # 6. Compute cumulative equity curves
        df['Portfolio_Value'] = self.initial_capital * (1 + df['Strategy_Return']).cumprod()
        df['Benchmark_Value'] = self.initial_capital * (1 + df['Market_Return']).cumprod()

        return df

    def summarize(self, results: pd.DataFrame) -> dict:
        """Prints and returns high-level performance metrics."""
        final_value = results['Portfolio_Value'].iloc[-1]
        benchmark_final = results['Benchmark_Value'].iloc[-1]

        total_return = (final_value / self.initial_capital - 1) * 100
        benchmark_return = (benchmark_final / self.initial_capital - 1) * 100
        num_trades = int(results['Position'].diff().abs().sum())

        summary = {
            "Initial Capital": f"${self.initial_capital:,.2f}",
            "Final Portfolio Value": f"${final_value:,.2f}",
            "Strategy Return": f"{total_return:.2f}%",
            "Buy & Hold Return": f"{benchmark_return:.2f}%",
            "Total Trades Executed": num_trades,
        }

        print("\n--- Backtest Summary ---")
        for key, value in summary.items():
            print(f"{key:<25}: {value}")

        return summary


if __name__ == "__main__":
    from data_fetcher import fetch_data
    from features import add_moving_averages
    from strategies.sma_crossover import SMACrossoverStrategy

    print("Running backtest for AAPL (2023)...")
    df = fetch_data(["AAPL"], "2023-01-01", "2024-01-01")
    df = add_moving_averages(df, short_window=20, long_window=50)

    strategy = SMACrossoverStrategy(short_window=20, long_window=50)
    engine = Backtester(initial_capital=10000.0, commission=0.001)

    results = engine.run(df, strategy)
    engine.summarize(results)