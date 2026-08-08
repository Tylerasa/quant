"""Download historical daily candles from Bybit's public API.

No API key needed — market data endpoints are public.
"""

import time
from pathlib import Path

import pandas as pd
import requests

BYBIT_URL = "https://api.bybit.com/v5/market/kline"
DATA_DIR = Path(__file__).parent / "data"


def fetch_daily(symbol: str = "BTCUSDT", days: int = 1000) -> pd.DataFrame:
    """Return a DataFrame of daily OHLCV candles, oldest first.

    Bybit returns at most 1000 candles per request, newest first,
    so we page backwards through time until we have enough.
    """
    DATA_DIR.mkdir(exist_ok=True)
    cache = DATA_DIR / f"{symbol}_daily.csv"
    if cache.exists():
        df = pd.read_csv(cache, index_col="date", parse_dates=True)
        if len(df) >= days:
            return df.tail(days)

    rows = []
    end_ms = int(time.time() * 1000)
    while len(rows) < days:
        resp = requests.get(
            BYBIT_URL,
            params={
                "category": "linear",
                "symbol": symbol,
                "interval": "D",
                "end": end_ms,
                "limit": 1000,
            },
            timeout=10,
        )
        resp.raise_for_status()
        batch = resp.json()["result"]["list"]  # newest first
        if not batch:
            break
        rows.extend(batch)
        # next page ends just before the oldest candle we've seen
        end_ms = int(batch[-1][0]) - 1

    df = pd.DataFrame(
        rows, columns=["ts", "open", "high", "low", "close", "volume", "turnover"]
    )
    df["date"] = pd.to_datetime(df["ts"].astype(int), unit="ms")
    df = df.set_index("date").sort_index()
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    df = df[~df.index.duplicated()]

    df.to_csv(cache)
    return df.tail(days)


if __name__ == "__main__":
    data = fetch_daily("BTCUSDT")
    print(data.tail())
    print(f"\n{len(data)} daily candles from {data.index[0].date()} to {data.index[-1].date()}")
