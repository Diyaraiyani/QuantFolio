# src/dashboard.py
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_backtest(results: pd.DataFrame, ticker: str = "AAPL", strategy_name: str = "Strategy"):
    """
    Generates a 3-panel interactive Plotly dashboard:
    1. Price chart with Buy/Sell signal markers
    2. Strategy Equity Curve vs. Buy & Hold Benchmark
    3. Strategy Drawdown (%) over time
    """
    df = results.copy()

    # Calculate rolling drawdown series for the underwater chart
    rolling_max = df['Portfolio_Value'].cummax()
    df['Drawdown'] = ((df['Portfolio_Value'] - rolling_max) / rolling_max) * 100

    # Identify exact Buy and Sell execution days
    buys = df[df['Signal'] == 1]
    sells = df[df['Signal'] == -1]

    # Create 3 vertically stacked subplots sharing the same date axis
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.45, 0.35, 0.20],
        subplot_titles=(
            f"{ticker} Price & {strategy_name} Signals",
            "Portfolio Equity Curve vs. Buy & Hold ($)",
            "Strategy Drawdown (%)",
        ),
    )

    # --- Panel 1: Price + Buy/Sell Markers ---
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df['Close'],
            mode='lines',
            name='Close Price',
            line=dict(color='#636EFA', width=1.5),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=buys.index,
            y=buys['Close'],
            mode='markers',
            name='Buy Signal',
            marker=dict(symbol='triangle-up', size=11, color='#00CC96'),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=sells.index,
            y=sells['Close'],
            mode='markers',
            name='Sell Signal',
            marker=dict(symbol='triangle-down', size=11, color='#EF553B'),
        ),
        row=1,
        col=1,
    )

    # --- Panel 2: Equity Curve vs. Benchmark ---
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df['Portfolio_Value'],
            mode='lines',
            name=f'{strategy_name} Equity',
            line=dict(color='#00CC96', width=2),
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df['Benchmark_Value'],
            mode='lines',
            name='Buy & Hold Benchmark',
            line=dict(color='#AB63FA', width=1.5, dash='dot'),
        ),
        row=2,
        col=1,
    )

    # --- Panel 3: Underwater / Drawdown Chart ---
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df['Drawdown'],
            mode='lines',
            name='Drawdown (%)',
            fill='tozeroy',
            line=dict(color='#EF553B', width=1.2),
            fillcolor='rgba(239, 85, 59, 0.25)',
        ),
        row=3,
        col=1,
    )

    # Polish layout
    fig.update_layout(
        title=f"QuantFolio Backtest Report — {ticker} ({strategy_name})",
        template="plotly_dark",
        height=850,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Value ($)", row=2, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=3, col=1)

    fig.show()


if __name__ == "__main__":
    from data_fetcher import fetch_data
    from features import add_moving_averages
    from strategies.sma_crossover import SMACrossoverStrategy
    from backtester import Backtester

    print("Generating interactive backtest dashboard for AAPL (2023)...")
    df = fetch_data(["AAPL"], "2023-01-01", "2024-01-01")
    df = add_moving_averages(df, short_window=20, long_window=50)

    strategy = SMACrossoverStrategy(short_window=20, long_window=50)
    engine = Backtester(initial_capital=10000.0, commission=0.001)
    results = engine.run(df, strategy)

    plot_backtest(results, ticker="AAPL", strategy_name="SMA Crossover (20/50)")