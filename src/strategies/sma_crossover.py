# src/strategies/sma_crossover.py
import os
import sys
import numpy as np
import pandas as pd

# Ensure the 'src' directory is in the path so imports work cleanly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from strategies.base import TradingStrategy


class SMACrossoverStrategy(TradingStrategy):
    """
    Simple Moving Average (SMA) Crossover Strategy.
    Generates a Buy signal (1) on a Golden Cross (Short SMA crosses above Long SMA)
    and a Sell signal (-1) on a Death Cross (Short SMA crosses below Long SMA).
    """

    def __init__(self, short_window: int = 20, long_window: int = 50):
        self.short_window = short_window
        self.long_window = long_window

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        df = data.copy()
        short_col = f'SMA_{self.short_window}'
        long_col = f'SMA_{self.long_window}'

        # Calculate SMAs automatically if they aren't already in the DataFrame
        if short_col not in df.columns:
            df[short_col] = df['Close'].rolling(window=self.short_window).mean()
        if long_col not in df.columns:
            df[long_col] = df['Close'].rolling(window=self.long_window).mean()

        # Track desired state: 1 when short > long, 0 otherwise
        position = np.where(df[short_col] > df[long_col], 1, 0)

        # Find exact crossover days using .diff():
        # 0 -> 1 becomes  1 (Buy / Golden Cross)
        # 1 -> 0 becomes -1 (Sell / Death Cross)
        # No change becomes 0 (Hold)
        signals = pd.Series(position, index=df.index).diff().fillna(0).astype(int)
        return signals


if __name__ == "__main__":
    from data_fetcher import fetch_data
    from features import add_moving_averages

    print("Fetching AAPL data...")
    df = fetch_data(["AAPL"], "2023-01-01", "2024-01-01")
    df = add_moving_averages(df, short_window=20, long_window=50)

    strategy = SMACrossoverStrategy(short_window=20, long_window=50)
    df['Signal'] = strategy.generate_signals(df)

    # Filter to show only the exact dates where a Buy (1) or Sell (-1) triggered
    trades = df[df['Signal'] != 0]
    print("\nGenerated Trade Signals (1 = Buy, -1 = Sell):")
    print(trades[['Close', 'SMA_20', 'SMA_50', 'Signal']])