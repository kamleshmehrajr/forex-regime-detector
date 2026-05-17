"""
regime_model.py
Core regime classification using Hidden Markov Model or KMeans.
"""

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from features import FEATURE_COLS

REGIME_NAMES = {0: "ranging", 1: "trending", 2: "volatile"}


class RegimeDetector:
    """
    Detects market regimes using HMM (default) or KMeans.

    Regimes:
        0 = ranging   (low ATR, negative autocorr)
        1 = trending  (medium ATR, positive autocorr)
        2 = volatile  (high ATR, high vol ratio)
    """

    def __init__(self, method: str = "hmm", n_regimes: int = 3):
        assert method in ("hmm", "kmeans"), "method must be 'hmm' or 'kmeans'"
        self.method    = method
        self.n_regimes = n_regimes
        self.scaler    = StandardScaler()
        self.model     = None

    def fit(self, df: pd.DataFrame) -> "RegimeDetector":
        X = self.scaler.fit_transform(df[FEATURE_COLS])
        if self.method == "hmm":
            self.model = GaussianHMM(
                n_components=self.n_regimes,
                covariance_type="full",
                n_iter=200,
                random_state=42
            )
            self.model.fit(X)
        else:
            self.model = KMeans(
                n_clusters=self.n_regimes,
                random_state=42,
                n_init=10
            )
            self.model.fit(X)
        return self

    def predict(self, df: pd.DataFrame) -> pd.Series:
        X = self.scaler.transform(df[FEATURE_COLS])
        labels = self.model.predict(X)
        return pd.Series(labels, index=df.index, name="regime_raw")

    def label_regimes(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Auto-assign regime names by ATR rank:
        lowest ATR → ranging, middle → trending, highest → volatile.
        """
        df = df.copy()
        df["regime_raw"] = self.predict(df)

        mean_atr = df.groupby("regime_raw")["atr"].mean().sort_values()
        rank_map = {
            mean_atr.index[0]: 0,  # lowest ATR  → ranging
            mean_atr.index[1]: 1,  # middle ATR  → trending
            mean_atr.index[2]: 2,  # highest ATR → volatile
        }
        df["regime"]       = df["regime_raw"].map(rank_map)
        df["regime_label"] = df["regime"].map(REGIME_NAMES)
        return df


if __name__ == "__main__":
    from data_ingestion import get_data
    from features import compute_features

    df = get_data("EURUSD=X")
    df = compute_features(df)

    detector = RegimeDetector(method="hmm")
    detector.fit(df)
    df = detector.label_regimes(df)

    print(df["regime_label"].value_counts())
