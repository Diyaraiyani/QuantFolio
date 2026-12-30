# src/strategies/bollinger_bands.py
import os
import sys
import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from strategies.base import TradingStrategy
from strategies.bollinger_bands import BollingerBandsStrategy


class BollingerBandsStrategy(TradingStrategy):
    """
    Bollinger Bands Mean Reversion Strategy.
    Generates a Buy signal (1) when Close drops below the Lower Band,
    and a Sell signal (-1) when Close rises above the Upper Band.
    """

    def __init__(self, window: int = 20, num_std: float = 2.0):
        self.window = window
        self.num_std = num_std

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        df = data.copy()

        # Compute Bollinger Bands automatically if not already present
        rolling_mean = df['Close'].rolling(window=self.window).mean()
        rolling_std = df['Close'].rolling(window=self.window).std()

        upper_band = rolling_mean + (rolling_std * self.num_std)
        lower_band = rolling_mean - (rolling_std * self.num_std)

        signals = np.where(
            df['Close'] < lower_band, 1,
            np.where(df['Close'] > upper_band, -1, 0)
        )

        return pd.Series(signals, index=df.index, dtype=int)