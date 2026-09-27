# src/strategies/base.py
from abc import ABC, abstractmethod
import pandas as pd

class TradingStrategy(ABC):
    """
    Abstract base class for all trading strategies.
    Every new strategy must inherit from this class and implement the generate_signals method.
    """
    
    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Analyzes market data and generates trading signals.
        
        Args:
            data (pd.DataFrame): Historical market data (with technical indicators).
            
        Returns:
            pd.Series: A series of signals (1 = Buy, -1 = Sell, 0 = Hold).
        """
        pass