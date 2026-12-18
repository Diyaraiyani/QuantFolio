# src/strategies/rsi_mean_reversion.py
import os
import sys
import numpy as np
import pandas as pd

# Ensure the 'src' directory is in the path so imports work cleanly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from strategies.base import TradingStrategy
from features import add_rsi


class RSIMeanReversionStrategy(TradingStrategy):
    """
    RSI Mean Reversion Strategy.
    Generates a Buy signal (1) when RSI drops below the oversold threshold,
    and a Sell signal (-1) when RSI rises above the overbought threshold.
    """

    def __init__(self, window: int = 14, oversold: float = 30.0, overbought: float = 70.0):
        self.window = window
        self.oversold = oversold
        self.overbought = overbought

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        df = data.copy()

        # Calculate RSI automatically if it isn't already in the DataFrame
        if 'RSI' not in df.columns:
            df = add_rsi(df, window=self.window)

        # Generate discrete signals: 1 (Buy), -1 (Sell), 0 (Hold)
        signals = np.where(
            df['RSI'] < self.oversold, 1,
            np.where(df['RSI'] > self.overbought, -1, 0)
        )

        return pd.Series(signals, index=df.index, dtype=int)


if __name__ == "__main__":
    from data_fetcher import fetch_data
    from features import add_moving_averages
    from strategies.sma_crossover import SMACrossoverStrategy
    from backtester import Backtester
    from metrics import generate_tearsheet

    print("Fetching AAPL data (2023)...")
    df = fetch_data(["AAPL"], "2023-01-01", "2024-01-01")
    df = add_moving_averages(df, short_window=20, long_window=50)
    df = add_rsi(df, window=14)

    engine = Backtester(initial_capital=10000.0, commission=0.001)

    # 1. Run SMA Crossover
    print("\n================ SMA CROSSOVER ================")
    sma_strategy = SMACrossoverStrategy(short_window=20, long_window=50)
    sma_results = engine.run(df, sma_strategy)
    engine.summarize(sma_results)
    generate_tearsheet(sma_results)

    # 2. Run RSI Mean Reversion
    print("\n============= RSI MEAN REVERSION ==============")
    rsi_strategy = RSIMeanReversionStrategy(window=14, oversold=30, overbought=70)
    rsi_results = engine.run(df, rsi_strategy)
    engine.summarize(rsi_results)
    generate_tearsheet(rsi_results)