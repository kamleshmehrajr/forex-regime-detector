"""
data_ingestion.py
Fetches OHLCV forex data from yfinance and caches to SQLite.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import sqlite3
import os

PAIRS = ["EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X"]
DB_PATH = "forex.db"


def normalize_ohlc_data(df: pd.DataFrame) -> pd.DataFrame:
    """Return clean, time-indexed OHLCV data from an upload or market feed."""
    if df.empty:
        raise ValueError("The data source did not contain any rows.")

    column_names = {
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume",
    }
    matches = {name: [] for name in column_names.values()}
    for column in df.columns:
        parts = column if isinstance(column, tuple) else (column,)
        for part in parts:
            canonical = column_names.get(str(part).strip().casefold())
            if canonical:
                matches[canonical].append(column)
                break

    required = ("Open", "High", "Low", "Close")
    missing = [name for name in required if not matches[name]]
    if missing:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing)
            + ". Provide Open, High, Low, and Close."
        )

    duplicate_columns = [name for name, columns in matches.items() if len(columns) > 1]
    if duplicate_columns:
        raise ValueError(
            "The data must contain one instrument only; duplicate columns found for "
            + ", ".join(duplicate_columns)
            + "."
        )

    index = df.index
    if not isinstance(index, pd.DatetimeIndex):
        date_column = next(
            (
                column
                for column in df.columns
                if str(column).strip().casefold()
                in {"date", "datetime", "timestamp", "time"}
            ),
            None,
        )
        if date_column is None:
            date_column = next(
                (
                    column
                    for column in df.columns
                    if str(column).strip().casefold().startswith("unnamed:")
                    and pd.to_datetime(df[column], errors="coerce").notna().mean()
                    >= 0.8
                ),
                None,
            )
        if date_column is None:
            raise ValueError(
                "A timestamp column is required. Name it Date, Datetime, or Timestamp."
            )
        index = pd.to_datetime(df[date_column], errors="coerce", utc=True)
    else:
        index = pd.to_datetime(index, errors="coerce")

    normalized = pd.DataFrame(index=index)
    for name in required:
        normalized[name] = df[matches[name][0]].to_numpy()
    if matches["Volume"]:
        normalized["Volume"] = df[matches["Volume"][0]].to_numpy()
    else:
        normalized["Volume"] = 0.0

    price_columns = ["Open", "High", "Low", "Close"]
    for column in price_columns + ["Volume"]:
        normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
    normalized["Volume"] = normalized["Volume"].replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0.0)

    prices = normalized[price_columns].to_numpy(dtype=float)
    valid_rows = (
        normalized.index.notna()
        & np.isfinite(prices).all(axis=1)
        & (prices > 0).all(axis=1)
        & (normalized["High"].to_numpy() >= normalized["Low"].to_numpy())
    )
    normalized = normalized.loc[valid_rows].sort_index()
    normalized = normalized.loc[~normalized.index.duplicated(keep="last")]

    if normalized.empty:
        raise ValueError("No valid OHLC rows remain after checking timestamps and prices.")

    normalized.index.name = "Datetime"
    return normalized


def fetch_ohlcv(pair: str, interval: str = "1h", period: str = "2y") -> pd.DataFrame:
    """Download OHLCV data for a forex pair."""
    print(f"Fetching {pair}...")
    df = yf.download(pair, interval=interval, period=period, progress=False)
    df.dropna(inplace=True)
    return df


def save_to_db(df: pd.DataFrame, table: str, db: str = DB_PATH):
    """Cache dataframe to SQLite."""
    conn = sqlite3.connect(db)
    df.to_sql(table, conn, if_exists="replace")
    conn.close()


def load_from_db(table: str, db: str = DB_PATH) -> pd.DataFrame:
    """Load cached data from SQLite."""
    conn = sqlite3.connect(db)
    df = pd.read_sql(f"SELECT * FROM '{table}'", conn, index_col="Datetime", parse_dates=["Datetime"])
    conn.close()
    return df


def get_data(pair: str, interval: str = "1h", period: str = "2y", use_cache: bool = True) -> pd.DataFrame:
    """Main entry point — returns OHLCV dataframe."""
    table = pair.replace("=X", "")
    if use_cache and os.path.exists(DB_PATH):
        try:
            return load_from_db(table)
        except Exception:
            pass
    df = fetch_ohlcv(pair, interval, period)
    save_to_db(df, table)
    return df


if __name__ == "__main__":
    for pair in PAIRS:
        df = get_data(pair, use_cache=False)
        print(f"{pair}: {len(df)} rows | {df.index[0].date()} → {df.index[-1].date()}")
