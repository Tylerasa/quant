"""Download daily commodity futures data from Yahoo Finance, with caching."""

from pathlib import Path

import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).parent / "data"


def fetch_yahoo_daily(ticker: str, years: int = 5) -> pd.DataFrame:
    """Return daily OHLCV for a Yahoo ticker (e.g. 'GC=F' for gold futures)."""
    DATA_DIR.mkdir(exist_ok=True)
    cache = DATA_DIR / f"{ticker.replace('=', '_')}_daily.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col="date", parse_dates=True)

    raw = yf.download(ticker, period=f"{years}y", interval="1d",
                      auto_adjust=True, progress=False)
    if raw.empty:
        raise ValueError(f"No data returned for {ticker}")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    df.index.name = "date"
    df = df.dropna(subset=["close"])

    df.to_csv(cache)
    return df


if __name__ == "__main__":
    gold = fetch_yahoo_daily("GC=F")
    print(gold.tail())
    print(f"\n{len(gold)} rows, {gold.index[0].date()} to {gold.index[-1].date()}")
