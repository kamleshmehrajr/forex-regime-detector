"""Vercel-compatible API for forex regime analysis and backtesting."""

from typing import Literal

from fastapi import FastAPI, HTTPException, Query

from backtest import run_backtest
from data_ingestion import PAIRS, fetch_ohlcv, normalize_ohlc_data
from features import compute_features
from regime_model import RegimeDetector
from strategy import generate_signals

app = FastAPI(
    title="Forex Regime Detector API",
    description="Classify forex market regimes and backtest the adaptive strategy.",
)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "Forex Regime Detector API",
        "docs": "/docs",
        "backtest": "/api/backtest",
    }


@app.get("/api/backtest")
def backtest(
    pair: str = Query(
        default=PAIRS[0],
        description=f"Supported pairs: {', '.join(PAIRS)}",
    ),
    method: Literal["hmm", "kmeans"] = "hmm",
    interval: Literal["1h", "1d"] = "1h",
) -> dict:
    if pair not in PAIRS:
        raise HTTPException(status_code=422, detail="Unsupported currency pair.")

    df = fetch_ohlcv(pair, interval=interval, period="2y")
    if df.empty:
        raise HTTPException(
            status_code=502,
            detail=f"No market data was returned for {pair}.",
        )
    try:
        df = normalize_ohlc_data(df)
    except ValueError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error

    df = compute_features(df)
    if df.empty:
        raise HTTPException(
            status_code=502,
            detail="Not enough market data to compute the required features.",
        )

    detector = RegimeDetector(method=method)
    detector.fit(df)
    df = detector.label_regimes(df)
    df = generate_signals(df)
    annualization = 252 * 24 if interval == "1h" else 252
    results = run_backtest(df, annualization=annualization)

    series = df.join(results["equity_curve"].rename("equity")).tail(500)

    return {
        "pair": pair,
        "method": method,
        "interval": interval,
        "metrics": {
            "sharpe": results["sharpe"],
            "total_return": results["total_return"],
            "max_drawdown": results["max_drawdown"],
            "win_rate": results["win_rate"],
        },
        "regime_stats": results["regime_stats"].reset_index().to_dict(
            orient="records"
        ),
        "series": [
            {
                "timestamp": timestamp.isoformat(),
                "close": float(row["Close"]),
                "regime": row["regime_label"],
                "equity": float(row["equity"]),
            }
            for timestamp, row in series.iterrows()
        ],
    }
