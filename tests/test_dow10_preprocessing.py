import numpy as np
import pandas as pd
import pytest

from data_provider import diffusion_data_preprocessing_dow10 as original
from data_provider import dow10_preprocessing as dow
from data_provider import preprocess_walkforward_dow10 as walkforward


def prices(n):
    dates = pd.bdate_range("2012-01-02", periods=n, name="Date")
    close = pd.DataFrame(100. + np.arange(n * 10).reshape(n, 10), index=dates,
                         columns=dow.TICKERS[::-1])
    return pd.concat({"Close": close, "High": close + 1, "Low": close - 1}, axis=1)


def test_dow10_missing_quotes_and_output_contracts(tmp_path, monkeypatch):
    raw = prices(1600)
    dates = raw.index
    raw.loc[dates[2], ("Close", "AAPL")] = np.nan
    raw.loc[dates[5], ("High", "VZ")] = np.nan
    calls = []

    def download(tickers, **kwargs):
        assert tickers == dow.TICKERS
        calls.append(kwargs)
        return raw

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("yfinance.download", download)
    original.main()
    walkforward.main()
    assert calls == [
        dict(start="2010-01-01", end="2023-12-31", auto_adjust=True, progress=True),
        dict(start="2012-01-01", end="2025-01-10", auto_adjust=True, progress=True),
    ]

    def read(path):
        return pd.read_csv(path, index_col=0, parse_dates=True)

    legacy, wf = read(original.OUTPUT_CSV), read(walkforward.RETURNS_CSV)
    assert list(legacy) == list(wf) == [
        f"{t}_{f}" for t in dow.TICKERS for f in ("rclose", "rhigh", "rlow")
    ]
    assert legacy.index.name == wf.index.name == "date"
    assert legacy.index.equals(dates.delete([0, 2, 3, 5]))
    assert wf.index.equals(dates.delete([0, 2, 5]))
    close = raw["Close"]["AAPL"]
    assert wf.loc[dates[3], "AAPL_rclose"] == pytest.approx(np.log(close.iloc[3] / close.iloc[1]))
    assert wf.loc[dates[6], "AAPL_rclose"] == pytest.approx(np.log(close.iloc[6] / close.iloc[4]))
    assert legacy.loc[dates[6], "AAPL_rclose"] == pytest.approx(np.log(close.iloc[6] / close.iloc[5]))
    adj, ohlc = read(original.PRICE_CSV), read(walkforward.OHLC_CSV)
    assert adj.index.equals(dates.delete(2))
    assert ohlc.index.equals(wf.index)
    assert list(ohlc) == [f"{t}_{f}" for t in dow.TICKERS for f in ("Close", "High", "Low")]
    np.testing.assert_array_equal(ohlc["AAPL_Close"], close.loc[wf.index])


def test_walkforward_rejects_short_history_before_export(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(dow, "download_prices", lambda start, end: prices(1260))
    with pytest.raises(ValueError, match="歷史天數不足"):
        walkforward.main()
    assert not list(tmp_path.rglob("*.csv"))
