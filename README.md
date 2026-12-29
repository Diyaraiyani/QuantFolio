# QuantFolio 📈

QuantFolio is a quantitative financial analytics engine and portfolio optimization dashboard built in Python. 

## Features

- **Data Pipeline & Caching:** Historical OHLCV ingestion via `yfinance` with local CSV caching for offline reproducibility.
- **Technical Indicators:** Vectorized SMA, EMA, MACD, RSI, and Bollinger Bands (`src/features.py`).
- **Extensible Strategy Architecture:** Abstract base class (`TradingStrategy`) enforcing a consistent signal interface across momentum (`SMACrossoverStrategy`) and mean-reversion (`RSIMeanReversionStrategy`) algorithms.
- **Vectorized Backtesting Engine:** Simulates equity curves against a Buy & Hold benchmark with 1-day signal shifting (look-ahead bias protection) and configurable transaction costs.
- **Risk & Performance Tearsheet:** Computes CAGR, Annualized Volatility, Sharpe Ratio, Maximum Drawdown, and Active-Day Win Rate.
- **Optimization & Validation:** Grid search parameter optimization, chronological Train/Test splitting, and rolling Walk-Forward Validation.
- **Multi-Asset Portfolio & MPT:** Multi-ticker capital allocation, Modern Portfolio Theory (SLSQP) Max-Sharpe weight optimization, and Monte Carlo Efficient Frontier simulation.
- **Interactive Visualization:** 3-panel Plotly backtest dashboards (Price/Signals, Equity Curve, Drawdown) and interactive Efficient Frontier plots.
- **Automated Testing:** Unit test suite built with `pytest` using deterministic mock data to verify indicator math, look-ahead protection, commissions, and optimizer constraints.

## Project Structure

```text
QuantFolio/
├── main.py                       # Unified CLI entry point
├── requirements.txt              # Project dependencies
├── src/
│   ├── data_fetcher.py           # Market data ingestion
│   ├── features.py               # Technical indicators (SMA, EMA, MACD, RSI, BB)
│   ├── backtester.py             # Vectorized single-asset backtesting engine
│   ├── metrics.py                # Risk & performance tearsheet calculations
│   ├── dashboard.py              # 3-panel interactive Plotly backtest report
│   ├── optimizer.py              # Grid search parameter optimizer
│   ├── validator.py              # Chronological Train/Test validation
│   ├── walk_forward.py           # Rolling Walk-Forward Validation engine
│   ├── portfolio.py              # Multi-asset portfolio backtester
│   ├── portfolio_optimizer.py    # MPT Max-Sharpe weight optimizer (SciPy SLSQP)
│   ├── efficient_frontier.py     # Monte Carlo Efficient Frontier visualizer
│   └── strategies/
│       ├── base.py               # TradingStrategy Abstract Base Class
│       ├── sma_crossover.py      # Golden Cross / Death Cross strategy
│       └── rsi_mean_reversion.py # RSI Oversold / Overbought strategy
└── tests/
    ├── test_features.py          # Technical indicator unit tests
    ├── test_backtester.py        # Look-ahead bias, commission, and metric tests
    └── test_portfolio.py         # Multi-asset and MPT constraint tests
    ![QuantFolio CI](https://github.com/Diyaraiyani/QuantFolio/actions/workflows/ci.yml/badge.svg)
