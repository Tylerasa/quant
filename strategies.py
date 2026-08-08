"""Beginner strategies.

Each strategy takes an OHLCV DataFrame and returns a *position* series:
1.0 = fully long, 0.0 = in cash. (No shorting yet — keep it simple.)

Key rule to avoid lookahead bias: a signal computed from today's close
can only be traded tomorrow. The backtester handles that by shifting
positions one day, so here we just describe "what we want to hold today
based on data up to today".
"""

import pandas as pd


def buy_and_hold(df: pd.DataFrame) -> pd.Series:
    """The benchmark: always long."""
    return pd.Series(1.0, index=df.index)


def sma_crossover(df: pd.DataFrame, fast: int = 20, slow: int = 50) -> pd.Series:
    """Trend following: long while the fast SMA is above the slow SMA."""
    fast_ma = df["close"].rolling(fast).mean()
    slow_ma = df["close"].rolling(slow).mean()
    return (fast_ma > slow_ma).astype(float)


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder's smoothing)."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period).mean()
    rs = gain / loss
    return 100 - 100 / (1 + rs)


def rsi_reversion(df: pd.DataFrame, period: int = 14, buy_below: float = 30,
                  exit_above: float = 55) -> pd.Series:
    """Mean reversion: buy when oversold, exit once RSI recovers.

    Uses a simple state machine: enter at RSI < buy_below, hold until
    RSI > exit_above.
    """
    r = rsi(df["close"], period)
    position = pd.Series(0.0, index=df.index)
    holding = False
    for i, value in enumerate(r):
        if not holding and value < buy_below:
            holding = True
        elif holding and value > exit_above:
            holding = False
        position.iloc[i] = 1.0 if holding else 0.0
    return position


def momentum(df: pd.DataFrame, lookback: int = 90) -> pd.Series:
    """Time-series momentum: long when price is above its level `lookback` days ago."""
    return (df["close"] > df["close"].shift(lookback)).astype(float)
