"""
dashboard.py
Streamlit dashboard — regime-coloured price chart + backtest stats.
Run: streamlit run dashboard.py
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

from data_ingestion import get_data
from features import compute_features
from regime_model import RegimeDetector
from strategy import generate_signals
from backtest import run_backtest

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="Forex Regime Detector", layout="wide", page_icon="📈")

st.title("📈 Forex Market Regime Detector")
st.caption("Classifies forex regimes using Hidden Markov Models · Built by Kamlesh Mehra")

# ── Sidebar controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    pair   = st.selectbox("Currency pair", ["EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X"])
    method = st.radio("Model", ["hmm", "kmeans"], format_func=str.upper)
    interval = st.selectbox("Timeframe", ["1h", "1d"], index=0)
    st.markdown("---")
    st.markdown("**Regime logic**")
    st.markdown("🟢 **Trending** → trend-follow")
    st.markdown("🔵 **Ranging** → mean-revert")
    st.markdown("🔴 **Volatile** → flat")

# ── Load & process ────────────────────────────────────────────────────────────
with st.spinner("Fetching data and running model..."):
    df = get_data(pair, interval=interval)
    df = compute_features(df)

    detector = RegimeDetector(method=method)
    detector.fit(df)
    df = detector.label_regimes(df)
    df = generate_signals(df)
    results = run_backtest(df)

# ── Metrics row ───────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.metric("Sharpe Ratio",   results["sharpe"],
          delta=f"{results['sharpe'] - 0.7:+.1f} vs baseline")
c2.metric("Total Return",   f"{results['total_return']:.2%}")
c3.metric("Max Drawdown",   f"{results['max_drawdown']:.2%}")
c4.metric("Win Rate",       f"{results['win_rate']:.2%}")

st.markdown("---")

# ── Regime price chart ────────────────────────────────────────────────────────
st.subheader("Price coloured by regime")

COLORS = {"trending": "#2ecc71", "ranging": "#3498db", "volatile": "#e74c3c"}

fig = go.Figure()
for label, color in COLORS.items():
    mask = df["regime_label"] == label
    fig.add_trace(go.Scatter(
        x=df[mask].index,
        y=df[mask]["Close"],
        mode="markers",
        marker=dict(color=color, size=2.5, opacity=0.8),
        name=label.capitalize()
    ))

fig.update_layout(
    height=400,
    xaxis_title="Date",
    yaxis_title="Price",
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
    margin=dict(l=0, r=0, t=30, b=0),
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)"
)
st.plotly_chart(fig, use_container_width=True)

# ── Equity curve ──────────────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.subheader("Equity curve")
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=results["equity_curve"].index,
        y=results["equity_curve"].values,
        fill="tozeroy", line=dict(color="#2ecc71", width=1.5),
        name="Strategy"
    ))
    fig2.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0),
                       plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig2, use_container_width=True)

with col2:
    st.subheader("Per-regime performance")
    st.dataframe(
        results["regime_stats"].style
            .format({"total_return": "{:.2%}", "win_rate": "{:.2%}", "sharpe": "{:.2f}"})
            .background_gradient(subset=["sharpe"], cmap="RdYlGn"),
        use_container_width=True
    )

# ── Regime distribution ───────────────────────────────────────────────────────
st.subheader("Regime distribution")
counts = df["regime_label"].value_counts()
fig3 = px.pie(values=counts.values, names=counts.index,
              color=counts.index,
              color_discrete_map=COLORS,
              hole=0.4)
fig3.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0))
st.plotly_chart(fig3, use_container_width=True)
