# src/features.py
# src/features.py
import pandas as pd

def add_moving_averages(df: pd.DataFrame, short_window=20, long_window=50) -> pd.DataFrame:
    """Calculates Simple and Exponential Moving Averages."""
    df[f'SMA_{short_window}'] = df['Close'].rolling(window=short_window).mean()
    df[f'SMA_{long_window}'] = df['Close'].rolling(window=long_window).mean()
    
    df[f'EMA_{short_window}'] = df['Close'].ewm(span=short_window, adjust=False).mean()
    return df

def add_macd(df: pd.DataFrame, fast=12, slow=26, signal=9) -> pd.DataFrame:
    """Calculates the Moving Average Convergence Divergence."""
    ema_fast = df['Close'].ewm(span=fast, adjust=False).mean()
    ema_slow = df['Close'].ewm(span=slow, adjust=False).mean()
    
    df['MACD'] = ema_fast - ema_slow
    df['MACD_Signal'] = df['MACD'].ewm(span=signal, adjust=False).mean()
    df['MACD_Histogram'] = df['MACD'] - df['MACD_Signal']
    return df

def add_rsi(df: pd.DataFrame, window=14) -> pd.DataFrame:
    """Calculates the Relative Strength Index (RSI)."""
    delta = df['Close'].diff()
    
    # Separate the positive and negative price changes
    gain = delta.where(delta > 0, 0).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    
    # Calculate the Relative Strength (RS)
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    return df

def add_bollinger_bands(df: pd.DataFrame, window=20, num_std_dev=2) -> pd.DataFrame:
    """Calculates upper, middle, and lower Bollinger Bands."""
    sma = df['Close'].rolling(window=window).mean()
    std_dev = df['Close'].rolling(window=window).std()
    
    df['BB_Middle'] = sma
    df['BB_Upper'] = sma + (std_dev * num_std_dev)
    df['BB_Lower'] = sma - (std_dev * num_std_dev)
    return df

if __name__ == "__main__":
    from data_fetcher import fetch_data
    
    print("Downloading market data...")
    raw_data = fetch_data(["AAPL"], "2023-01-01", "2024-01-01")
    
    print("Applying technical indicators...")
    df = add_moving_averages(raw_data)
    df = add_macd(df)
    df = add_rsi(df)
    df = add_bollinger_bands(df)
    
    print("\nSuccess! Here is a look at your RSI and Bollinger Bands:")
    print(df[['Close', 'RSI', 'BB_Upper', 'BB_Lower']].tail())