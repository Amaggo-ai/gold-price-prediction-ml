import pandas as pd

def load_data(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()

    df.rename(columns={
        "price": "close",
        "chg%": "return"
    }, inplace=True)

    df["return"] = df["return"] / 100

    df["date"] = pd.to_datetime(df["date"])
    df.set_index("date", inplace=True)

    return df
