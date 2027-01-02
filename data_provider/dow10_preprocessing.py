"""Shared adjusted prices and ticker-major log features for the two Dow10 CSV exports."""
import numpy as np
import pandas as pd

TICKERS = ["AAPL", "AMGN", "CRM", "CSCO", "IBM", "INTC", "MSFT", "NKE", "VZ", "WMT"]
FIELDS = ("Close", "High", "Low")
OUTPUT_DIR = "./datasets/prediction/data_finance"


def download_prices(start, end):
    import yfinance as yf

    print(f"開始下載 DOW10 資料 ({start} ~ {end})...")
    print(f"Tickers: {TICKERS}")
    raw = yf.download(TICKERS, start=start, end=end, auto_adjust=True, progress=True)
    print(f"原始資料筆數: {len(raw)}")
    return pd.concat({field: raw[field][TICKERS] for field in FIELDS}, axis=1)


def log_features(prices):
    """Shift over the supplied calendar. Only walk-forward filters incomplete days first."""
    close = prices["Close"]
    features = {
        "rclose": np.log(close / close.shift(1)),
        "rhigh": np.log(prices["High"] / close),
        "rlow": np.log(prices["Low"] / close),
    }
    frame = pd.DataFrame({
        f"{ticker}_{name}": values[ticker]
        for ticker in TICKERS for name, values in features.items()
    }).dropna()
    frame.index.name = "date"
    print(f"清理後筆數（dropna）: {len(frame)}")
    print(f"日期範圍: {frame.index[0].date()} ~ {frame.index[-1].date()}")
    return frame


def aligned_prices(prices, dates):
    """The walk-forward price file shares dates and ticker order with the feature file."""
    frame = pd.DataFrame({
        f"{ticker}_{field}": prices[field][ticker]
        for ticker in TICKERS for field in FIELDS
    })
    return frame.loc[dates].rename_axis("date")
