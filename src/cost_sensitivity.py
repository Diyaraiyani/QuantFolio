# src/cost_sensitivity.py
import os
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

DEFAULT_FEE_BPS = [0, 2, 5, 10, 15, 20, 30, 40, 50]


def _estimate_breakeven_bps(sub_df: pd.DataFrame) -> str:
    """Linearly interpolates the one-way friction (bps) where net return crosses 0%."""
    ordered = sub_df.sort_values("Fee (bps)").reset_index(drop=True)
    returns = ordered["Return (%)"].values
    fees = ordered["Fee (bps)"].values

    if ordered["Turnover"].iloc[0] == 0:
        return "N/A (no trades)"
    if returns[0] <= 0:
        return "< 0 bps"

    for i in range(len(returns) - 1):
        r0, r1 = returns[i], returns[i + 1]
        if r0 > 0 and r1 <= 0:
            b0, b1 = fees[i], fees[i + 1]
            breakeven = b0 + (r0 / (r0 - r1)) * (b1 - b0)
            return f"{breakeven:.1f} bps"

    return f"> {fees[-1]:.0f} bps"


def run_cost_sensitivity(
    data: pd.DataFrame,
    strategies: dict[str, TradingStrategy] | None = None,
    fee_bps_list: list[float] | None = None,
    initial_capital: float = 10000.0,
) -> tuple[pd.DataFrame, pd.DataFrame, list[float]]:
    """
    Sweeps proportional one-way execution costs (commission + slippage in bps)
    across each strategy and returns:
      - results_df: Long-form metrics for every (strategy, fee_bps) combination
      - summary_df: Per-strategy turnover, decay, and estimated breakeven fee
      - bench_returns: Buy & Hold net returns across fee_bps_list (1x entry fee)
    """
    if data.empty:
        raise ValueError("Input DataFrame is empty. Check your internet/DNS or cached CSV.")

    if strategies is None:
        strategies = {
            "SMA Crossover (20/50)": SMACrossoverStrategy(short_window=20, long_window=50),
            "RSI Mean Reversion (14)": RSIMeanReversionStrategy(window=14, oversold=30, overbought=70),
            "Bollinger Bands (20, 2σ)": BollingerBandsStrategy(window=20, num_std=2.0),
        }

    fee_grid = sorted(fee_bps_list) if fee_bps_list is not None else DEFAULT_FEE_BPS
    rows = []
    bench_mult = None

    for name, strategy in strategies.items():
        for bps in fee_grid:
            fee_rate = bps / 10_000.0
            engine = Backtester(initial_capital=initial_capital, commission=fee_rate)
            res = engine.run(data, strategy)

            if bench_mult is None:
                bench_mult = float(res["Benchmark_Value"].iloc[-1] / initial_capital)

            total_ret = (res["Portfolio_Value"].iloc[-1] / initial_capital - 1) * 100
            cagr = calculate_annualized_return(res["Strategy_Return"]) * 100
            sharpe = calculate_sharpe_ratio(res["Strategy_Return"])
            max_dd = calculate_max_drawdown(res["Portfolio_Value"]) * 100
            turnover = float(res["Position"].diff().abs().fillna(0).sum())

            rows.append({
                "Strategy": name,
                "Fee (bps)": float(bps),
                "Turnover": round(turnover, 1),
                "Return (%)": round(float(total_ret), 2),
                "CAGR (%)": round(float(cagr), 2),
                "Sharpe": round(float(sharpe), 2),
                "Max DD (%)": round(float(max_dd), 2),
            })

    results_df = pd.DataFrame(rows)
    bench_returns = [round((bench_mult * (1.0 - bps / 10_000.0) - 1.0) * 100, 2) for bps in fee_grid]

    # Build concise per-strategy decay summary
    min_bps, max_bps = fee_grid[0], fee_grid[-1]
    summary_rows = []
    for name in strategies.keys():
        sub = results_df[results_df["Strategy"] == name].sort_values("Fee (bps)")
        first, last = sub.iloc[0], sub.iloc[-1]
        summary_rows.append({
            "Strategy": name,
            "Turnover": int(first["Turnover"]),
            f"Ret @ {min_bps}bps (%)": first["Return (%)"],
            f"Ret @ {max_bps}bps (%)": last["Return (%)"],
            f"Sharpe @ {min_bps}bps": first["Sharpe"],
            f"Sharpe @ {max_bps}bps": last["Sharpe"],
            "Sharpe Decay": round(float(last["Sharpe"] - first["Sharpe"]), 2),
            "Est. Breakeven": _estimate_breakeven_bps(sub),
        })

    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values(by=f"Sharpe @ {max_bps}bps", ascending=False)
        .reset_index(drop=True)
    )
    return results_df, summary_df, bench_returns


def plot_cost_sensitivity(
    results_df: pd.DataFrame,
    bench_returns: list[float],
    ticker: str = "AAPL",
):
    """
    Plots Net Return (%) and Sharpe Ratio decay across one-way transaction costs (bps).
    """
    palette = ["#00CC96", "#636EFA", "#FFA15A", "#19D3F3", "#FF6692"]
    fee_grid = sorted(results_df["Fee (bps)"].unique())

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.52, 0.48],
        subplot_titles=(
            f"{ticker} Net Total Return (%) vs. One-Way Friction",
            "Sharpe Ratio Decay vs. One-Way Friction",
        ),
    )

    for idx, name in enumerate(results_df["Strategy"].unique()):
        color = palette[idx % len(palette)]
        sub = results_df[results_df["Strategy"] == name].sort_values("Fee (bps)")

        fig.add_trace(
            go.Scatter(
                x=sub["Fee (bps)"],
                y=sub["Return (%)"],
                mode="lines+markers",
                name=name,
                legendgroup=name,
                line=dict(color=color, width=2.2),
                marker=dict(size=6),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=sub["Fee (bps)"],
                y=sub["Sharpe"],
                mode="lines+markers",
                name=name,
                legendgroup=name,
                showlegend=False,
                line=dict(color=color, width=2.2),
                marker=dict(size=6),
            ),
            row=2,
            col=1,
        )

    # Buy & Hold reference curve (1x entry friction only)
    fig.add_trace(
        go.Scatter(
            x=fee_grid,
            y=bench_returns,
            mode="lines",
            name="Buy & Hold (1x entry)",
            line=dict(color="#AB63FA", width=1.8, dash="dot"),
        ),
        row=1,
        col=1,
    )

    # Zero reference lines
    fig.add_hline(y=0, line_dash="dash", line_color="rgba(255,255,255,0.35)", row=1, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color="rgba(255,255,255,0.35)", row=2, col=1)

    fig.update_layout(
        title=f"QuantFolio Transaction Cost & Slippage Sensitivity — {ticker}",
        template="plotly_dark",
        height=760,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(title_text="One-Way Execution Cost: Commission + Slippage (bps)", row=2, col=1)
    fig.update_yaxes(title_text="Net Return (%)", row=1, col=1)
    fig.update_yaxes(title_text="Sharpe Ratio", row=2, col=1)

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

    results_df, summary_df, bench_returns = run_cost_sensitivity(df)
    print(f"\n--- Cost Sensitivity Summary: {ticker} ({start} to {end}) ---")
    print(summary_df.to_string(index=False))

    plot_cost_sensitivity(results_df, bench_returns, ticker=ticker)