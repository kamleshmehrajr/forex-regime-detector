"""
strategy.py
Regime-adaptive signal generation.
  - Trending  → trend-following (momentum)
  - Ranging   → mean-reversion (RSI fade)
  - Volatile  → flat (no position)
"""

import pandas as pd


def generate_signals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["signal"]        = 0   # 0=flat, 1=long, -1=short
    df["position_size"] = 0.0

    trending = df["regime_label"] == "trending"
    ranging  = df["regime_label"] == "ranging"
    volatile = df["regime_label"] == "volatile"

    # --- Trend-following: go with recent momentum ---
    df.loc[trending & (df["ret"] > 0), "signal"] =  1
    df.loc[trending & (df["ret"] < 0), "signal"] = -1

    # --- Mean-reversion: fade RSI extremes ---
    df.loc[ranging & (df["rsi"] < 35), "signal"] =  1   # oversold → buy
    df.loc[ranging & (df["rsi"] > 65), "signal"] = -1   # overbought → sell

    # --- Volatile: stay flat ---
    df.loc[volatile, "signal"] = 0

    # --- Position sizing by regime ---
    df.loc[trending,  "position_size"] = 1.0
    df.loc[ranging,   "position_size"] = 0.7
    df.loc[volatile,  "position_size"] = 0.0

    return df


if __name__ == "__main__":
    from data_ingestion import get_data
    from features import compute_features
    from regime_model import RegimeDetector

    df = get_data("EURUSD=X")
    df = compute_features(df)
    detector = RegimeDetector()
    detector.fit(df)
    df = detector.label_regimes(df)
    df = generate_signals(df)

    print(df[["regime_label", "signal", "position_size"]].tail(10))
    print("\nSignal distribution:")
    print(df["signal"].value_counts())
