# src/efficient_frontier.py
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from portfolio_optimizer import optimize_portfolio_weights


def simulate_efficient_frontier(
    data_dict: dict[str, pd.DataFrame],
    num_portfolios: int = 5000,
    risk_free_rate: float = 0.02,
    trading_days: int = 252,
    seed: int = 42,
):
    """
    Runs a Monte Carlo simulation of random long-only portfolios and plots
    the Efficient Frontier in Plotly, highlighting Max-Sharpe and Min-Volatility portfolios.
    """
    np.random.seed(seed)
    tickers = list(data_dict.keys())
    num_assets = len(tickers)

    # Align closing prices and compute annualized return & covariance
    prices = pd.DataFrame({t: df['Close'] for t, df in data_dict.items()}).dropna()
    daily_returns = prices.pct_change().dropna()
    mean_returns = daily_returns.mean() * trading_days
    cov_matrix = daily_returns.cov() * trading_days

    # 1. Generate random portfolio weights that sum to 1.0
    weights_matrix = np.random.random((num_portfolios, num_assets))
    weights_matrix /= weights_matrix.sum(axis=1, keepdims=True)

    # 2. Vectorized calculation of Return, Volatility, and Sharpe Ratio
    port_returns = weights_matrix @ mean_returns.values
    port_vols = np.sqrt(np.einsum('ij,jk,ik->i', weights_matrix, cov_matrix.values, weights_matrix))
    port_sharpes = (port_returns - risk_free_rate) / port_vols

    # Build hover text showing exact weight allocation for each simulated dot
    hover_texts = [
        "<br>".join(f"{t}: {w * 100:.1f}%" for t, w in zip(tickers, weights))
        for weights in weights_matrix
    ]

    # 3. Identify the Minimum-Volatility portfolio from the simulation
    min_vol_idx = np.argmin(port_vols)
    min_vol_ret = port_returns[min_vol_idx]
    min_vol_std = port_vols[min_vol_idx]

    # 4. Compute exact Max-Sharpe portfolio using Day 18's SLSQP optimizer
    opt_weights_dict = optimize_portfolio_weights(
        data_dict, risk_free_rate=risk_free_rate, trading_days=trading_days
    )
    opt_w = np.array([opt_weights_dict[t] for t in tickers])
    opt_ret = float(np.dot(opt_w, mean_returns.values))
    opt_vol = float(np.sqrt(np.dot(opt_w.T, np.dot(cov_matrix.values, opt_w))))
    opt_sharpe = (opt_ret - risk_free_rate) / opt_vol
    opt_hover = "<br>".join(f"{t}: {w * 100:.1f}%" for t, w in opt_weights_dict.items())

    # 5. Build interactive Plotly figure
    fig = go.Figure()

    # Simulated portfolios cloud
    fig.add_trace(
        go.Scatter(
            x=port_vols * 100,
            y=port_returns * 100,
            mode='markers',
            name='Simulated Portfolios',
            text=hover_texts,
            hovertemplate=(
                "Volatility: %{x:.2f}%<br>"
                "Return: %{y:.2f}%<br>"
                "Sharpe: %{marker.color:.2f}<br><br>"
                "%{text}<extra></extra>"
            ),
            marker=dict(
                size=5,
                color=port_sharpes,
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Sharpe Ratio"),
                opacity=0.75,
            ),
        )
    )

    # Max-Sharpe star marker
    fig.add_trace(
        go.Scatter(
            x=[opt_vol * 100],
            y=[opt_ret * 100],
            mode='markers',
            name=f'Max Sharpe ({opt_sharpe:.2f})',
            text=[opt_hover],
            hovertemplate=(
                "<b>MAX SHARPE PORTFOLIO</b><br>"
                "Volatility: %{x:.2f}%<br>"
                "Return: %{y:.2f}%<br><br>"
                "%{text}<extra></extra>"
            ),
            marker=dict(symbol='star', size=18, color='#00CC96', line=dict(color='white', width=1.5)),
        )
    )

    # Min-Volatility diamond marker
    fig.add_trace(
        go.Scatter(
            x=[min_vol_std * 100],
            y=[min_vol_ret * 100],
            mode='markers',
            name='Min Volatility',
            text=[hover_texts[min_vol_idx]],
            hovertemplate=(
                "<b>MIN VOLATILITY PORTFOLIO</b><br>"
                "Volatility: %{x:.2f}%<br>"
                "Return: %{y:.2f}%<br><br>"
                "%{text}<extra></extra>"
            ),
            marker=dict(symbol='diamond', size=14, color='#EF553B', line=dict(color='white', width=1.5)),
        )
    )

    fig.update_layout(
        title=f"QuantFolio Efficient Frontier ({num_portfolios:,} Simulated Portfolios)",
        xaxis_title="Annualized Volatility / Risk (%)",
        yaxis_title="Annualized Expected Return (%)",
        template="plotly_dark",
        height=700,
        legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.02),
    )

    fig.show()


if __name__ == "__main__":
    from data_fetcher import fetch_data

    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN"]
    data_dict = {}
    os.makedirs("data_cache", exist_ok=True)

    for ticker in tickers:
        cache_path = f"data_cache/{ticker}_2022_2024.csv"
        if os.path.exists(cache_path):
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        else:
            print(f"Fetching {ticker} (2022–2024)...")
            df = fetch_data([ticker], "2022-01-01", "2024-01-01")
            if not df.empty:
                df.to_csv(cache_path)

        if not df.empty:
            data_dict[ticker] = df

    print("Running Monte Carlo simulation for Efficient Frontier...")
    simulate_efficient_frontier(data_dict, num_portfolios=5000)