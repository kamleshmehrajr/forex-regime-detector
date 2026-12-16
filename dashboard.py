"""Interactive Streamlit UI for forex regime analysis and backtesting."""

import io

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from backtest import run_backtest
from data_ingestion import PAIRS, fetch_ohlcv, normalize_ohlc_data
from features import compute_features
from regime_model import RegimeDetector
from strategy import generate_signals

COLORS = {
    "trending": "#48d597",
    "ranging": "#66a9ff",
    "volatile": "#ff7185",
}

st.set_page_config(
    page_title="Market Regime Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #0b1017; }
    [data-testid="stSidebar"] { background: #101823; }
    [data-testid="stMetric"] {
        background: #121c28;
        border: 1px solid #253344;
        padding: 18px 20px;
        border-radius: 12px;
    }
    [data-testid="stMetricLabel"] p { color: #a9b7c8; }
    h1, h2, h3 { letter-spacing: -0.02em; }
    .intro { color: #a9b7c8; font-size: 1.05rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=900, show_spinner=False)
def load_market_data(pair: str, interval: str, period: str) -> pd.DataFrame:
    return fetch_ohlcv(pair, interval=interval, period=period)


def analyze(
    raw_data: pd.DataFrame, method: str, annualization: int
) -> tuple[pd.DataFrame, dict]:
    data = normalize_ohlc_data(raw_data)
    if len(data) < 60:
        raise ValueError(
            f"Only {len(data)} valid bars were found. Upload at least 60 rows "
            "so the indicators and regime model have enough history."
        )

    featured = compute_features(data)
    if featured.empty:
        raise ValueError(
            "No usable rows remain after calculating indicators. Check for "
            "constant prices or missing OHLC values."
        )

    detector = RegimeDetector(method=method)
    detector.fit(featured)
    labeled = detector.label_regimes(featured)
    signaled = generate_signals(labeled)
    return signaled, run_backtest(signaled, annualization=annualization)


def chart_layout(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=16, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#c5d0dc"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="#243140", zeroline=False)
    return fig


st.title("Market Regime Studio")
st.markdown(
    '<p class="intro">Explore market conditions, classify regimes, and '
    "evaluate the strategy against your own OHLC data.</p>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## Analysis setup")
    source = st.radio(
        "Market data source",
        ("Upload CSV", "Yahoo Finance"),
        help="Upload your own OHLC data or fetch a supported forex pair.",
    )

    uploaded_file = None
    pair = None
    interval = None
    period = None
    if source == "Upload CSV":
        uploaded_file = st.file_uploader(
            "Choose an OHLC CSV",
            type=["csv"],
            help="Required columns: timestamp/date, Open, High, Low, and Close. Volume is optional.",
        )
        st.download_button(
            "Download CSV template",
            data="Date,Open,High,Low,Close,Volume\n",
            file_name="ohlc-template.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.caption("Date, Datetime, and Timestamp are accepted for the time column.")
        annualization_label = st.selectbox(
            "Bars per year for Sharpe ratio",
            ("Hourly FX · 6,048", "Daily · 252"),
            help="Used to annualize the Sharpe ratio for your uploaded bar interval.",
        )
        annualization = 6048 if annualization_label.startswith("Hourly") else 252
    else:
        pair = st.selectbox("Currency pair", PAIRS)
        interval = st.selectbox("Bar interval", ("1h", "1d"))
        annualization = 6048 if interval == "1h" else 252
        periods = ("3mo", "6mo", "1y", "2y") if interval == "1h" else (
            "1y",
            "2y",
            "5y",
            "10y",
        )
        period = st.selectbox("History", periods, index=min(2, len(periods) - 1))

    model_label = st.selectbox("Regime model", ("HMM", "K-means"))
    method = "hmm" if model_label == "HMM" else "kmeans"
    st.markdown("---")
    st.markdown("**Strategy by regime**")
    st.markdown(
        f"<span style='color:{COLORS['trending']}'>●</span> Trending · "
        "follow momentum",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<span style='color:{COLORS['ranging']}'>●</span> Ranging · "
        "fade RSI extremes",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<span style='color:{COLORS['volatile']}'>●</span> Volatile · "
        "stay flat",
        unsafe_allow_html=True,
    )
    st.caption("Model states are ordered by average ATR: low to high.")
    analyze_clicked = st.button(
        "Analyze market",
        type="primary",
        use_container_width=True,
    )

if analyze_clicked:
    st.session_state.pop("analysis_run", None)
    settings = {
        "source": source,
        "uploaded_file": (
            (uploaded_file.name, uploaded_file.size)
            if source == "Upload CSV" and uploaded_file is not None
            else None
        ),
        "pair": pair,
        "interval": interval,
        "period": period,
        "model": model_label,
        "annualization": annualization,
    }
    try:
        if source == "Upload CSV":
            if uploaded_file is None:
                raise ValueError("Choose a CSV file before starting the analysis.")
            try:
                raw_data = pd.read_csv(io.BytesIO(uploaded_file.getvalue()))
            except (
                pd.errors.EmptyDataError,
                pd.errors.ParserError,
                UnicodeDecodeError,
            ) as error:
                raise ValueError(f"Could not read the uploaded CSV: {error}") from error
            source_label = uploaded_file.name
        else:
            raw_data = load_market_data(pair, interval, period)
            source_label = f"{pair} · {interval} · {period}"

        original_rows = len(raw_data)
        with st.spinner("Calculating indicators, regimes, and backtest..."):
            market_data, results = analyze(raw_data, method, annualization)

        st.session_state["analysis_run"] = {
            "data": market_data,
            "results": results,
            "source": source_label,
            "model": model_label,
            "original_rows": original_rows,
            "annualization": annualization,
            "settings": settings,
        }
    except ValueError as error:
        st.error(str(error))
    else:
        st.success(f"Analysis complete · {source_label}")

analysis_run = st.session_state.get("analysis_run")
if analysis_run is None:
    st.info(
        "Select a data source, choose a model, and click **Analyze market** "
        "to see the results."
    )
    st.stop()

current_settings = {
    "source": source,
    "uploaded_file": (
        (uploaded_file.name, uploaded_file.size)
        if source == "Upload CSV" and uploaded_file is not None
        else None
    ),
    "pair": pair,
    "interval": interval,
    "period": period,
    "model": model_label,
    "annualization": annualization,
}
if analysis_run.get("settings") != current_settings:
    st.info("Settings changed. Click **Analyze market** to refresh these results.")

df = analysis_run["data"]
results = analysis_run["results"]
latest_regime = df["regime_label"].iloc[-1]
excluded_rows = analysis_run["original_rows"] - len(df)
excluded_note = (
    f" · {excluded_rows:,} rows excluded during validation or indicator warm-up"
    if excluded_rows > 0
    else ""
)
st.caption(
    f"Showing {len(df):,} analyzed bars from **{analysis_run['source']}** "
    f"using **{analysis_run['model']}** · "
    f"{df.index.min():%Y-%m-%d} to {df.index.max():%Y-%m-%d} · "
    f"Current regime: **{latest_regime.capitalize()}** · "
    f"Sharpe annualized to {analysis_run['annualization']:,} bars/year"
    f"{excluded_note}"
)

metric_columns = st.columns(4)
metric_columns[0].metric("Sharpe ratio", f"{results['sharpe']:.2f}")
metric_columns[1].metric("Total return", f"{results['total_return']:.2%}")
metric_columns[2].metric("Max drawdown", f"{results['max_drawdown']:.2%}")
metric_columns[3].metric("Win rate", f"{results['win_rate']:.1%}")

overview, diagnostics = st.tabs(("Market overview", "Diagnostics"))

with overview:
    st.subheader("Price action by regime")
    price_chart = go.Figure()
    for label, color in COLORS.items():
        regime_data = df.loc[df["regime_label"] == label]
        if not regime_data.empty:
            price_chart.add_trace(
                go.Scattergl(
                    x=regime_data.index,
                    y=regime_data["Close"],
                    mode="markers",
                    name=label.capitalize(),
                    marker=dict(color=color, size=4, opacity=0.8),
                    hovertemplate="%{x}<br>Close: %{y:.5f}<extra>%{fullData.name}</extra>",
                )
            )
    price_chart.update_layout(
        yaxis_title="Price",
        xaxis_title="Date",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    st.plotly_chart(
        chart_layout(price_chart, 420),
        use_container_width=True,
        config={"displaylogo": False},
    )

    st.subheader("Strategy vs. buy and hold")
    benchmark = (1 + df["ret"]).cumprod()
    equity_chart = go.Figure()
    equity_chart.add_trace(
        go.Scatter(
            x=results["equity_curve"].index,
            y=results["equity_curve"].values,
            name="Strategy",
            line=dict(color=COLORS["trending"], width=2),
            fill="tozeroy",
            fillcolor="rgba(72, 213, 151, 0.08)",
        )
    )
    equity_chart.add_trace(
        go.Scatter(
            x=benchmark.index,
            y=benchmark.values,
            name="Buy and hold",
            line=dict(color="#a9b7c8", width=1.5, dash="dot"),
        )
    )
    equity_chart.update_yaxes(title_text="Growth of $1")
    st.plotly_chart(
        chart_layout(equity_chart, 330),
        use_container_width=True,
        config={"displaylogo": False},
    )

    st.subheader("Performance by regime")
    regime_stats = results["regime_stats"].rename_axis("Regime").reset_index()
    regime_stats["Regime"] = regime_stats["Regime"].str.capitalize()
    st.dataframe(
        regime_stats.style.format(
            {
                "total_return": "{:.2%}",
                "win_rate": "{:.1%}",
                "sharpe": "{:.2f}",
                "n_bars": "{:,.0f}",
            }
        ),
        hide_index=True,
        use_container_width=True,
    )

with diagnostics:
    st.subheader("Drawdown")
    drawdown_chart = go.Figure()
    drawdown_chart.add_trace(
        go.Scatter(
            x=results["drawdown_curve"].index,
            y=results["drawdown_curve"].values,
            name="Drawdown",
            line=dict(color=COLORS["volatile"], width=1.5),
            fill="tozeroy",
            fillcolor="rgba(255, 113, 133, 0.12)",
        )
    )
    drawdown_chart.update_yaxes(title_text="Drawdown", tickformat=".0%")
    st.plotly_chart(
        chart_layout(drawdown_chart, 300),
        use_container_width=True,
        config={"displaylogo": False},
    )

    distribution_column, signals_column = st.columns((1, 1.5))
    with distribution_column:
        st.subheader("Regime distribution")
        distribution = df["regime_label"].value_counts().rename_axis("Regime")
        pie_chart = px.pie(
            values=distribution.values,
            names=distribution.index.str.capitalize(),
            color=distribution.index.str.lower(),
            color_discrete_map=COLORS,
            hole=0.62,
        )
        pie_chart.update_layout(
            height=300,
            margin=dict(l=0, r=0, t=12, b=8),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c5d0dc"),
            showlegend=True,
        )
        st.plotly_chart(
            pie_chart,
            use_container_width=True,
            config={"displaylogo": False},
        )

    with signals_column:
        st.subheader("Recent market signals")
        recent = df[["Close", "regime_label", "signal", "position_size", "ret"]].tail(20)
        recent = recent.sort_index(ascending=False).rename(
            columns={
                "Close": "Close",
                "regime_label": "Regime",
                "signal": "Signal",
                "position_size": "Position size",
                "ret": "Bar return",
            }
        )
        recent["Regime"] = recent["Regime"].str.capitalize()
        st.dataframe(
            recent.style.format(
                {
                    "Close": "{:.5f}",
                    "Position size": "{:.1%}",
                    "Bar return": "{:.2%}",
                }
            ),
            use_container_width=True,
        )

st.download_button(
    "Download analyzed data",
    data=results["df"].to_csv(index=True).encode("utf-8"),
    file_name="market-regime-analysis.csv",
    mime="text/csv",
)
