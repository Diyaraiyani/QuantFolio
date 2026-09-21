# tests/test_features.py
import pandas as pd
import numpy as np
import pytest
import sys
import os

# Point Python to our src folder so it can find features.py
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from features import add_moving_averages, add_rsi, add_bollinger_bands

@pytest.fixture
def mock_market_data():
    """Generates 100 days of fake price data for testing."""
    dates = pd.date_range(start="2023-01-01", periods=100)
    # Simulate a steady price increase from $100 to $200
    prices = np.linspace(100, 200, 100) 
    return pd.DataFrame({'Close': prices}, index=dates)

def test_moving_averages(mock_market_data):
    """Tests if SMAs and EMAs are correctly added to the DataFrame."""
    df = add_moving_averages(mock_market_data, short_window=20, long_window=50)
    
    assert 'SMA_20' in df.columns, "SMA_20 column is missing"
    assert 'SMA_50' in df.columns, "SMA_50 column is missing"
    assert 'EMA_20' in df.columns, "EMA_20 column is missing"
    
    # The 20-day SMA should have real values by the 20th day (index 19)
    assert not pd.isna(df['SMA_20'].iloc[19]), "SMA calculation failed to populate"

def test_rsi_calculation(mock_market_data):
    """Tests if RSI is generated successfully."""
    df = add_rsi(mock_market_data, window=14)
    assert 'RSI' in df.columns, "RSI column is missing"

def test_bollinger_bands(mock_market_data):
    """Tests if Bollinger Bands upper, lower, and middle lines generate."""
    df = add_bollinger_bands(mock_market_data, window=20)
    
    required_cols = ['BB_Upper', 'BB_Middle', 'BB_Lower']
    for col in required_cols:
        assert col in df.columns, f"{col} column is missing"