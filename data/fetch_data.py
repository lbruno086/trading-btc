import numpy as np
import pandas as pd
import yfinance as yf
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DATA_TICKER, DATA_PERIOD, DATA_INTERVAL, TEST_SIZE


def fetch_ohlcv(ticker: str = DATA_TICKER, period: str = DATA_PERIOD) -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval=DATA_INTERVAL, auto_adjust=True, progress=False)
    df.columns = [c.lower() for c in df.columns]
    df.dropna(inplace=True)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["return"] = df["close"].pct_change()

    for lag in [1, 2, 3, 5, 10]:
        df[f"return_lag{lag}"] = df["return"].shift(lag)

    for window in [7, 21]:
        df[f"ma{window}"] = df["close"].rolling(window).mean() / df["close"] - 1
        df[f"vol{window}"] = df["return"].rolling(window).std()

    df["volume_change"] = df["volume"].pct_change()

    # RSI(14)
    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    df["rsi14"] = 100 - 100 / (1 + rs)

    # MACD (12, 26) signal line diff
    ema12 = df["close"].ewm(span=12).mean()
    ema26 = df["close"].ewm(span=26).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9).mean()
    df["macd_diff"] = (macd - signal) / df["close"]

    # Target: next-period return
    df["target"] = df["return"].shift(-1)

    df.dropna(inplace=True)
    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    exclude = {"open", "high", "low", "close", "volume", "target", "return"}
    return [c for c in df.columns if c not in exclude]


def prepare_splits(df: pd.DataFrame) -> tuple:
    features = get_feature_columns(df)
    X = df[features].values
    y = df["target"].values

    split_idx = int(len(X) * (1 - TEST_SIZE))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    return X_train, y_train, X_test, y_test, features


def load_data() -> tuple:
    df_raw = fetch_ohlcv()
    df = add_features(df_raw)
    return prepare_splits(df)
