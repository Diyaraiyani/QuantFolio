# src/compare.py
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from backtester import Backtester
from metrics import (
    calculate_annualized_return,
    calculate_max_drawdown,
    calculate_sharpe_ratio,
)
from strategies.base import TradingStrategy
from strategies.bollinger_bands import BollingerBandsStrategy
from strategies.rsi_mean_reversion import RSIMeanReversionStrategy
from strategies.sma_crossover import SMACrossoverStrategy


def _compute_row(
    name: str,
    equity: pd.Series,
    returns: pd.Series,
    initial_capital: float,
    active_mask: pd.Series | None = None,
    trades: int | None = None,
) -> dict:
    total_ret = (equity.iloc[-1] / initial_capital - 1) * 100
    cagr = calculate_annualized_return(returns) * 100
    ann_vol = float(returns.std() * np.sqrt(252) * 100)
    sharpe = calculate_sharpe_ratio(returns)
    max_dd = calculate_max_drawdown(equity) * 100

    if active_mask is not None:
        active_rets = returns[active_mask]
    else:
        active_rets = returns.iloc[1:]

    win_rate = float((active_rets > 0).mean() * 100) if len(active_rets) > 0 else 0.0

    return {
        "Strategy": name,
        "Final ($)": round(float(equity.iloc[-1]), 2),
        "Return (%)": round(float(total_ret), 2),
        "CAGR (%)": round(float(cagr), 2),
        "Vol (%)": round(ann_vol, 2),
        "Sharpe": round(float(sharpe), 2),
        "Max DD (%)": round(float(max_dd), 2),
        "Win (%)": round(win_rate, 2),
        "Trades": trades if trades is not None else 1,
    }


def compare_strategies(
    data: pd.DataFrame,
    strategies: dict[str, TradingStrategy] | None = None,
    initial_capital: float = 10000.0,
    commission: float = 0.001,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """
    Runs multiple TradingStrategy instances on the same dataset and returns:
      - leaderboard: DataFrame of performance/risk metrics ranked by Sharpe Ratio
      - results_map: Dict mapping strategy name -> full backtest results DataFrame
    """
    if data.empty:
        raise ValueError("Input DataFrame is empty. Check your internet/DNS or cached CSV.")

    if strategies is None:
        strategies = {
            "SMA Crossover (20/50)": SMACrossoverStrategy(short_window=20, long_window=50),
            "RSI Mean Reversion (14)": RSIMeanReversionStrategy(window=14, oversold=30, overbought=70),
            "Bollinger Bands (20, 2σ)": BollingerBandsStrategy(window=20, num_std=2.0),
        }

    engine = Backtester(initial_capital=initial_capital, commission=commission)
    rows = []
    results_map: dict[str, pd.DataFrame] = {}

    for name, strategy in strategies.items():
        res = engine.run(data, strategy)
        results_map[name] = res

        trades = int(res["Position"].diff().abs().fillna(0).sum())
        active_mask = res["Position"] != 0
        rows.append(
            _compute_row(
                name=name,
                equity=res["Portfolio_Value"],
                returns=res["Strategy_Return"],
                initial_capital=initial_capital,
                active_mask=active_mask,
                trades=trades,
            )
        )

    # Append Buy & Hold benchmark using the first strategy's aligned result
    sample_res = next(iter(results_map.values()))
    rows.append(
        _compute_row(
            name="Buy & Hold Benchmark",
            equity=sample_res["Benchmark_Value"],
            returns=sample_res["Market_Return"],
            initial_capital=initial_capital,
            active_mask=None,
            trades=1,
        )
    )

    leaderboard = (
        pd.DataFrame(rows)
        .sort_values(by="Sharpe", ascending=False)
        .reset_index(drop=True)
    )
    return leaderboard, results_map


def plot_strategy_comparison(
    results_map: dict[str, pd.DataFrame],
    ticker: str = "AAPL",
):
    """
    Plots a 2-panel interactive Plotly dashboard comparing equity curves
    and drawdowns across all strategies plus the Buy & Hold benchmark.
    """
    palette = ["#00CC96", "#636EFA", "#FFA15A", "#19D3F3", "#FF6692"]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.62, 0.38],
        subplot_titles=(
            f"{ticker} Equity Curves vs. Buy & Hold ($)",
            "Underwater / Drawdown Comparison (%)",
        ),
    )

    for idx, (name, res) in enumerate(results_map.items()):
        color = palette[idx % len(palette)]
        eq = res["Portfolio_Value"]
        dd = ((eq - eq.cummax()) / eq.cummax()) * 100

        fig.add_trace(
            go.Scatter(
                x=res.index,
                y=eq,
                mode="lines",
                name=name,
                legendgroup=name,
                line=dict(color=color, width=2),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=res.index,
                y=dd,
                mode="lines",
                name=name,
                legendgroup=name,
                showlegend=False,
                line=dict(color=color, width=1.4),
            ),
            row=2,
            col=1,
        )

    # Buy & Hold benchmark trace
    sample_res = next(iter(results_map.values()))
    bench_eq = sample_res["Benchmark_Value"]
    bench_dd = ((bench_eq - bench_eq.cummax()) / bench_eq.cummax()) * 100

    fig.add_trace(
        go.Scatter(
            x=sample_res.index,
            y=bench_eq,
            mode="lines",
            name="Buy & Hold Benchmark",
            legendgroup="benchmark",
            line=dict(color="#AB63FA", width=1.8, dash="dot"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sample_res.index,
            y=bench_dd,
            mode="lines",
            name="Buy & Hold Benchmark",
            legendgroup="benchmark",
            showlegend=False,
            line=dict(color="#AB63FA", width=1.3, dash="dot"),
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        title=f"QuantFolio Strategy Comparison — {ticker}",
        template="plotly_dark",
        height=760,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="Portfolio Value ($)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)

    fig.show()


if __name__ == "__main__":
    from data_fetcher import fetch_data

    ticker = "AAPL"
    start, end = "2022-01-01", "2024-01-01"
    os.makedirs("data_cache", exist_ok=True)
    cache_path = f"data_cache/{ticker}_{start}_{end}.csv"

    if os.path.exists(cache_path):
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
    else:
        print(f"Fetching {ticker} ({start} to {end})...")
        df = fetch_data([ticker], start, end)
        if not df.empty:
            df.to_csv(cache_path)

    leaderboard, results_map = compare_strategies(df)
    print(f"\n--- Strategy Comparison Matrix: {ticker} ({start} to {end}) ---")
    print(leaderboard.to_string(index=False))

    plot_strategy_comparison(results_map, ticker=ticker)