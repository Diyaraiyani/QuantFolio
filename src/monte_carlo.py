# src/monte_carlo.py
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from backtester import Backtester
from metrics import calculate_max_drawdown
from strategies.sma_crossover import SMACrossoverStrategy


def run_monte_carlo_stress_test(
    results: pd.DataFrame,
    num_simulations: int = 1000,
    initial_capital: float = 10000.0,
    block_size: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """
    Bootstraps daily strategy returns into `num_simulations` synthetic equity paths
    using circular block bootstrapping (set block_size=1 for standard i.i.d. bootstrap).

    Returns:
        equity_paths: 2D NumPy array of shape (num_simulations, num_days)
        summary: Dict of distributional risk and tail-outcome metrics
    """
    if results.empty or "Strategy_Return" not in results.columns:
        raise ValueError("Backtest results DataFrame must contain non-empty 'Strategy_Return'.")

    returns = results["Strategy_Return"].fillna(0.0).to_numpy(dtype=float)
    n_days = len(returns)
    if n_days < 2:
        raise ValueError("Need at least 2 daily return observations for Monte Carlo simulation.")

    rng = np.random.default_rng(seed)
    effective_block = max(1, min(block_size, n_days))

    # 1. Vectorized Circular Block Bootstrap
    if effective_block == 1:
        sim_returns = rng.choice(returns, size=(num_simulations, n_days), replace=True)
    else:
        n_blocks = int(np.ceil(n_days / effective_block))
        start_indices = rng.integers(0, n_days, size=(num_simulations, n_blocks))
        offsets = np.arange(effective_block)
        indices = (start_indices[:, :, None] + offsets[None, None, :]) % n_days
        indices = indices.reshape(num_simulations, -1)[:, :n_days]
        sim_returns = returns[indices]

    # 2. Compound simulated daily returns into equity curves
    growth_factors = np.maximum(1.0 + sim_returns, 0.0)
    equity_paths = initial_capital * np.cumprod(growth_factors, axis=1)

    # 3. Vectorized Terminal Equity & Max Drawdown distributions
    final_values = equity_paths[:, -1]
    final_returns_pct = (final_values / initial_capital - 1.0) * 100.0

    running_peaks = np.maximum.accumulate(equity_paths, axis=1)
    safe_peaks = np.where(running_peaks == 0, 1.0, running_peaks)
    drawdowns = (equity_paths - running_peaks) / safe_peaks
    max_drawdowns_pct = drawdowns.min(axis=1) * 100.0  # negative percentages

    # Actual historical baseline
    actual_final = float(results["Portfolio_Value"].iloc[-1])
    actual_return_pct = (actual_final / initial_capital - 1.0) * 100.0
    actual_max_dd_pct = calculate_max_drawdown(results["Portfolio_Value"]) * 100.0

    summary = {
        "Simulations": num_simulations,
        "Block Size (Days)": effective_block,
        "Actual Final Value ($)": round(actual_final, 2),
        "Actual Return (%)": round(actual_return_pct, 2),
        "Median Final Value ($)": round(float(np.median(final_values)), 2),
        "Median Return (%)": round(float(np.median(final_returns_pct)), 2),
        "5th Pct Worst Equity ($)": round(float(np.percentile(final_values, 5)), 2),
        "95th Pct Best Equity ($)": round(float(np.percentile(final_values, 95)), 2),
        "Prob. of Loss (%)": round(float(np.mean(final_values < initial_capital) * 100.0), 2),
        "Actual Max DD (%)": round(actual_max_dd_pct, 2),
        "Median Max DD (%)": round(float(np.median(max_drawdowns_pct)), 2),
        "95% Worst-Case DD (%)": round(float(np.percentile(max_drawdowns_pct, 5)), 2),
        "Prob. of >20% DD (%)": round(float(np.mean(max_drawdowns_pct <= -20.0) * 100.0), 2),
    }

    return equity_paths, summary


def print_monte_carlo_report(summary: dict, ticker: str, strategy_name: str):
    """Prints a formatted stress-test summary table to the terminal."""
    print(f"\n--- Monte Carlo Stress Test: {ticker} | {strategy_name} ---")
    for key, value in summary.items():
        if "($)" in key:
            print(f"{key:<28}: ${value:,.2f}")
        elif "(%)" in key:
            print(f"{key:<28}: {value:.2f}%")
        else:
            print(f"{key:<28}: {value}")


def plot_monte_carlo(
    results: pd.DataFrame,
    equity_paths: np.ndarray,
    initial_capital: float = 10000.0,
    ticker: str = "AAPL",
    strategy_name: str = "Strategy",
    sample_paths: int = 80,
):
    """
    Plots an interactive 3-panel Monte Carlo stress-test dashboard:
      - Top (full width): Simulated equity fan chart with 5th/50th/95th percentiles vs. Actual
      - Bottom-left: Terminal portfolio value histogram
      - Bottom-right: Simulated maximum drawdown histogram
    """
    dates = results.index
    p5 = np.percentile(equity_paths, 5, axis=0)
    p50 = np.percentile(equity_paths, 50, axis=0)
    p95 = np.percentile(equity_paths, 95, axis=0)

    final_values = equity_paths[:, -1]
    running_peaks = np.maximum.accumulate(equity_paths, axis=1)
    safe_peaks = np.where(running_peaks == 0, 1.0, running_peaks)
    max_dds_pct = ((equity_paths - running_peaks) / safe_peaks).min(axis=1) * 100.0

    fig = make_subplots(
        rows=2,
        cols=2,
        specs=[[{"colspan": 2}, None], [{}, {}]],
        vertical_spacing=0.14,
        horizontal_spacing=0.10,
        row_heights=[0.58, 0.42],
        subplot_titles=(
            f"Simulated Equity Paths ({len(equity_paths):,} Runs) vs. Historical Backtest",
            "Terminal Portfolio Value Distribution ($)",
            "Maximum Drawdown Distribution (%)",
        ),
    )

    # Translucent subset of individual Monte Carlo paths
    step = max(1, len(equity_paths) // sample_paths)
    for path in equity_paths[::step][:sample_paths]:
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=path,
                mode="lines",
                line=dict(color="rgba(99, 110, 250, 0.12)", width=1),
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1,
            col=1,
        )

    # 5th–95th percentile confidence band
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=p95,
            mode="lines",
            name="95th Percentile",
            line=dict(color="#19D3F3", width=1.5, dash="dash"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=p5,
            mode="lines",
            name="5th Percentile",
            fill="tonexty",
            fillcolor="rgba(25, 211, 243, 0.10)",
            line=dict(color="#EF553B", width=1.5, dash="dash"),
        ),
        row=1,
        col=1,
    )

    # Median simulated path
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=p50,
            mode="lines",
            name="Median Simulated Path",
            line=dict(color="#FFA15A", width=2.2),
        ),
        row=1,
        col=1,
    )

    # Actual historical backtest equity curve
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=results["Portfolio_Value"],
            mode="lines",
            name="Actual Backtest",
            line=dict(color="#00CC96", width=2.6),
        ),
        row=1,
        col=1,
    )

    # Bottom-left: Terminal Value histogram
    fig.add_trace(
        go.Histogram(
            x=final_values,
            nbinsx=40,
            name="Terminal Equity",
            marker_color="#636EFA",
            opacity=0.82,
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig.add_vline(
        x=initial_capital,
        line_dash="dot",
        line_color="white",
        annotation_text="Start",
        row=2,
        col=1,
    )
    fig.add_vline(
        x=float(np.percentile(final_values, 5)),
        line_dash="dash",
        line_color="#EF553B",
        annotation_text="5th Pct",
        row=2,
        col=1,
    )

    # Bottom-right: Max Drawdown histogram
    fig.add_trace(
        go.Histogram(
            x=max_dds_pct,
            nbinsx=40,
            name="Max Drawdown",
            marker_color="#EF553B",
            opacity=0.82,
            showlegend=False,
        ),
        row=2,
        col=2,
    )
    fig.add_vline(
        x=float(np.percentile(max_dds_pct, 5)),
        line_dash="dash",
        line_color="#FFA15A",
        annotation_text="95% Worst DD",
        row=2,
        col=2,
    )

    fig.update_layout(
        title=f"QuantFolio Monte Carlo Stress Test — {ticker} ({strategy_name})",
        template="plotly_dark",
        height=820,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="Portfolio Value ($)", row=1, col=1)
    fig.update_xaxes(title_text="Final Value ($)", row=2, col=1)
    fig.update_yaxes(title_text="Frequency", row=2, col=1)
    fig.update_xaxes(title_text="Max Drawdown (%)", row=2, col=2)
    fig.update_yaxes(title_text="Frequency", row=2, col=2)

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

    strategy = SMACrossoverStrategy(short_window=20, long_window=50)
    engine = Backtester(initial_capital=10000.0, commission=0.001)
    res = engine.run(df, strategy)

    paths, summary = run_monte_carlo_stress_test(res, num_simulations=1000, block_size=5)
    print_monte_carlo_report(summary, ticker=ticker, strategy_name="SMA Crossover (20/50)")
    plot_monte_carlo(res, paths, ticker=ticker, strategy_name="SMA Crossover (20/50)")