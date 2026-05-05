import numpy as np

def create_features(df):

    # Lag features
    df["close_lag1"] = df["close"].shift(1)
    df["close_lag2"] = df["close"].shift(2)

    df["return_lag1"] = df["return"].shift(1)
    df["return_lag2"] = df["return"].shift(2)

    # Moving averages
    df["ma_5"] = df["close"].rolling(5).mean()
    df["ma_10"] = df["close"].rolling(10).mean()

    # Volatility
    df["volatility_5"] = df["return"].rolling(5).std()

    # RSI
    delta = df["close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()

    rs = gain / loss
    df["rsi"] = 100 - (100 / (1 + rs))

    # Target (price-based — keep as is for now)
    df["target"] = df["close"].shift(-1)

    df.dropna(inplace=True)

    X = df[[
        "close_lag1",
        "close_lag2",
        "return_lag1",
        "return_lag2",
        "ma_5",
        "ma_10",
        "volatility_5",
        "rsi"
    ]]

    y = df["target"]

    return X, y, df
