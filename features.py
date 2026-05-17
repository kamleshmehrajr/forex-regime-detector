"""
features.py
Computes technical indicator features for regime classification.
"""

import pandas as pd
import numpy as np


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df["Close"]
    high  = df["High"]
    low   = df["Low"]

    # --- ATR (14) ---
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs()
    ], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()

    # --- ADX components ---
    up   = (high - high.shift()).clip(lower=0)
    down = (low.shift() - low).clip(lower=0)
    df["adx_up"]   = up.rolling(14).mean()
    df["adx_down"] = down.rolling(14).mean()

    # --- Bollinger Band width ---
    ma = close.rolling(20).mean()
    std = close.rolling(20).std()
    df["bb_width"] = (2 * std) / ma

    # --- RSI (14) ---
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi"] = 100 - (100 / (1 + gain / loss))

    # --- Return autocorrelation (lag-1, window 20) ---
    # Positive = trending, negative = mean-reverting
    df["ret"]      = close.pct_change()
    df["autocorr"] = df["ret"].rolling(20).apply(
        lambda x: x.autocorr(lag=1), raw=False
    )

    # --- Volatility ratio (short vs long vol) ---
    df["vol_ratio"] = (
        df["ret"].rolling(5).std() /
        df["ret"].rolling(20).std()
    )

    return df.dropna()


FEATURE_COLS = ["atr", "adx_up", "adx_down", "bb_width", "rsi", "autocorr", "vol_ratio"]


if __name__ == "__main__":
    from data_ingestion import get_data
    df = get_data("EURUSD=X")
    df = compute_features(df)
    print(df[FEATURE_COLS].tail())
