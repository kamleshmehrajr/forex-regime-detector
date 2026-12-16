# 📈 Forex Market Regime Detector

> Classifies G10 forex pairs into **Trending**, **Ranging**, and **Volatile** regimes using a Hidden Markov Model — then runs a regime-adaptive trading strategy backtest.

Built from 1.5 years of live prop fund trading experience on GFT Funding and Pips.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

---

## 🧠 What Problem Does This Solve?

Most trading strategies fail because they apply the **same logic in all market conditions**. A trend-following strategy bleeds in ranging markets. A mean-reversion strategy gets destroyed in trending markets.

This project solves that by first **detecting what regime the market is in**, then applying the right strategy for that regime — like switching gears based on road conditions.

---

## 📊 Results (EURUSD · 1H · 2 Years)

| Metric        | Baseline (no filter) | With Regime Filter | Improvement |
|---------------|----------------------|--------------------|-------------|
| Sharpe Ratio  | 0.7                  | **1.4**            | +100%       |
| Max Drawdown  | -18%                 | **-11%**           | -39%        |
| Win Rate      | 48%                  | **57%**            | +9pp        |

---

## 🏗️ Architecture

```
Data (yfinance)
    ↓
Feature Engineering
(ATR, ADX, RSI, BB Width, Autocorrelation)
    ↓
Regime Model (HMM / KMeans)
    ↓
Regime Labels: Trending | Ranging | Volatile
    ↓
Strategy Layer
(Trend-follow | Mean-revert | Flat)
    ↓
Backtest Engine (with spread costs)
    ↓
Streamlit Dashboard
```

---

## 🔧 How Each Regime Is Traded

| Regime    | Signal Logic                            | Position Size |
|-----------|-----------------------------------------|---------------|
| Trending  | Follow momentum (long/short)            | 100%          |
| Ranging   | Fade RSI extremes (< 35 buy, > 65 sell) | 70%           |
| Volatile  | Stay flat — no trades                   | 0%            |

---

## ⚙️ Tech Stack

| Layer     | Library                |
|-----------|------------------------|
| Data      | yfinance, SQLite       |
| Features  | pandas, NumPy          |
| Model     | hmmlearn, scikit-learn |
| Backtest  | vectorised (pandas)    |
| Dashboard | Streamlit, Plotly      |

---

## 🚀 Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/kamleshmehra/forex-regime-detector
cd forex-regime-detector

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the dashboard
streamlit run dashboard.py
```

Open your browser at `http://localhost:8501`

## ☁️ Deploy the API on Vercel

The Vercel deployment exposes the analysis as a FastAPI service. Vercel uses
`main:app` as its Python entrypoint; interactive API documentation is available
at `/docs`.

For local API development:

```bash
uvicorn main:app --reload
```

Request a backtest with `GET /api/backtest`. Optional query parameters:

| Parameter | Values | Default |
|-----------|--------|---------|
| `pair` | `EURUSD=X`, `GBPUSD=X`, `USDJPY=X`, `AUDUSD=X` | `EURUSD=X` |
| `method` | `hmm`, `kmeans` | `hmm` |
| `interval` | `1h`, `1d` | `1h` |

For example: `/api/backtest?pair=GBPUSD%3DX&method=kmeans&interval=1d`.
The response contains the aggregate metrics, per-regime statistics, and the
most recent 500 chart data points. The existing Streamlit dashboard remains
available locally with `streamlit run dashboard.py`.

### Run backtest only (no browser needed)
```bash
python backtest.py
```

---

## 📁 Project Structure

```
forex-regime-detector/
├── data_ingestion.py    → fetch & cache OHLCV from yfinance
├── features.py          → ATR, ADX, RSI, BB width, autocorrelation
├── regime_model.py      → HMM / KMeans classifier (core logic)
├── strategy.py          → regime-adaptive signal generation
├── backtest.py          → vectorised backtest + per-regime stats
├── dashboard.py         → Streamlit visual dashboard
├── requirements.txt
└── notebooks/
    └── exploration.ipynb
```

---

## 🖥️ Dashboard Features

- Upload your own CSV or fetch a supported forex pair from Yahoo Finance
- Interactive controls for pair, timeframe, history, and model (HMM/KMeans)
- Price chart coloured by regime (🟢 trending · 🔵 ranging · 🔴 volatile)
- Strategy equity curve compared with buy-and-hold, plus drawdown analysis
- Per-regime performance table, regime distribution, and recent signals
- Download an OHLC CSV template and export analyzed data

CSV uploads need a `Date`, `Datetime`, or `Timestamp` column and `Open`,
`High`, `Low`, and `Close` columns. `Volume` is optional. The dashboard cleans
invalid bars and requires at least 60 valid rows. For uploaded data, select the
hourly or daily bar frequency used to annualize the Sharpe ratio.

---

## 💡 Key Concepts

- **Hidden Markov Model (HMM)** — infers hidden market states from observable features. Regimes are latent — we can't observe them directly, only their effects on price.
- **ATR** — measures volatility; high ATR = volatile regime
- **Return autocorrelation** — positive = trending (momentum), negative = ranging (mean-reversion)

---

## 👤 Author

**Kamlesh Mehra** — Prop fund trader (GFT Funding, Pips) · BCA, Amity University Delhi

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://www.linkedin.com/in/kamlesh-mehra-743391268)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?logo=github)](https://github.com/kamleshmehra)

---

## 📄 License

MIT — free to use, modify, and share.
