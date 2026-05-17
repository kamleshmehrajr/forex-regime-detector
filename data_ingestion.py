"""
data_ingestion.py
Fetches OHLCV forex data from yfinance and caches to SQLite.
"""

import yfinance as yf
import pandas as pd
import sqlite3
import os

PAIRS = ["EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X"]
DB_PATH = "forex.db"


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
