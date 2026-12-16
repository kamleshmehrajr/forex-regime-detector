"""
backtest.py
Vectorised backtest with transaction costs and per-regime stats.
"""

import pandas as pd
import numpy as np

SPREAD = 0.0002   # 2 pips (typical EURUSD spread)
ANNUAL = 252 * 24  # hourly bars per year


def run_backtest(df: pd.DataFrame, annualization: int = ANNUAL) -> dict:
    if annualization < 1:
        raise ValueError("annualization must be a positive number of bars per year")

    df = df.copy()

    # Strategy return = lagged signal * position size * price return − spread on entry/exit
    df["ret_strategy"] = (
        df["signal"].shift(1) *
        df["position_size"].shift(1) *
        df["ret"]
    ) - (df["signal"].diff().abs() * SPREAD)

    # Equity curve
    equity = (1 + df["ret_strategy"]).cumprod()

    # Core metrics
    mean_r  = df["ret_strategy"].mean()
    std_r   = df["ret_strategy"].std()
    sharpe  = (mean_r / std_r) * np.sqrt(annualization) if std_r > 0 else 0

    roll_max     = equity.cummax()
    drawdown     = (equity - roll_max) / roll_max
    max_drawdown = drawdown.min()

    win_rate     = (df["ret_strategy"] > 0).mean()
    total_return = equity.iloc[-1] - 1

    # Per-regime breakdown
    regime_stats = (
        df.groupby("regime_label")["ret_strategy"]
        .agg(
            total_return = "sum",
            win_rate     = lambda x: (x > 0).mean(),
            sharpe       = lambda x: (
                x.mean() / x.std() * np.sqrt(annualization) if x.std() > 0 else 0
            ),
            n_bars       = "count"
        )
        .round(4)
    )

    return {
        "sharpe"        : round(sharpe, 3),
        "total_return"  : round(total_return, 4),
        "max_drawdown"  : round(max_drawdown, 4),
        "win_rate"      : round(win_rate, 3),
        "equity_curve"  : equity,
        "drawdown_curve": drawdown,
        "regime_stats"  : regime_stats,
        "df"            : df,
    }


if __name__ == "__main__":
    from data_ingestion import get_data
    from features import compute_features
    from regime_model import RegimeDetector
    from strategy import generate_signals

    df = get_data("EURUSD=X")
    df = compute_features(df)
    detector = RegimeDetector()
    detector.fit(df)
    df = detector.label_regimes(df)
    df = generate_signals(df)
    results = run_backtest(df)

    print(f"\n{'='*40}")
    print(f"  Sharpe Ratio : {results['sharpe']}")
    print(f"  Total Return : {results['total_return']:.2%}")
    print(f"  Max Drawdown : {results['max_drawdown']:.2%}")
    print(f"  Win Rate     : {results['win_rate']:.2%}")
    print(f"{'='*40}")
    print("\nPer-regime stats:")
    print(results["regime_stats"])
