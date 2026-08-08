"""Strategy families from Ernest Chan's "Quantitative Trading".

Three ideas from the book, kept as simple as possible:

1. Mean reversion with half-life (ch. 7): estimate how fast a price
   series pulls back to its mean (the "half-life"), use that as the
   lookback for a z-score, and fade the extremes: buy when stretched
   far below the mean, short when stretched far above.

2. Time-series momentum: the opposite bet — go with the trend.
   Long if price rose over the lookback, short if it fell.

3. Pairs trading (ch. 7, the GLD/GDX example): two related assets
   (e.g. gold and silver) tend to move together. Fit the relationship
   (hedge ratio) on TRAINING data, verify the spread is stationary
   with an ADF test, then trade the spread's z-score on TEST data
   the model has never seen.

All positions are -1 (short), 0 (cash) or +1 (long).
"""

from itertools import combinations

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from backtester import Result


# ---------------------------------------------------------------- half-life

def half_life(close: pd.Series) -> float:
    """Chan's mean-reversion speed estimate.

    Regress today's change on yesterday's level: if the level is high
    and the next change tends to be negative, the series mean-reverts.
    Half-life = days for a deviation from the mean to shrink by half.
    """
    y = np.log(close.dropna())
    dy = y.diff().dropna()
    y_lag = y.shift(1).dropna().loc[dy.index]
    slope = np.polyfit(y_lag - y_lag.mean(), dy, 1)[0]
    if slope >= 0:
        return np.inf  # no mean reversion at all
    return -np.log(2) / slope


# ------------------------------------------------------- single-asset rules

def _zscore_positions(z: pd.Series, entry: float, exit_: float) -> pd.Series:
    """State machine: enter beyond +/-entry, flat once back inside +/-exit_."""
    pos = np.zeros(len(z))
    state = 0
    values = z.to_numpy()
    for i, v in enumerate(values):
        if np.isnan(v):
            state = 0
        elif state == 0:
            if v < -entry:
                state = 1
            elif v > entry:
                state = -1
        elif state == 1 and v >= -exit_:
            state = 0
        elif state == -1 and v <= exit_:
            state = 0
        pos[i] = state
    return pd.Series(pos, index=z.index)


def mean_reversion(df: pd.DataFrame, entry: float = 1.5,
                   exit_: float = 0.25) -> pd.Series:
    """Fade z-score extremes, lookback set by the estimated half-life."""
    close = df["close"]
    hl = half_life(close)
    lookback = int(np.clip(hl, 5, 100)) if np.isfinite(hl) else 50
    logp = np.log(close)
    z = (logp - logp.rolling(lookback).mean()) / logp.rolling(lookback).std()
    return _zscore_positions(z, entry, exit_)


def ts_momentum(df: pd.DataFrame, lookback: int = 90) -> pd.Series:
    """Long if price rose over the lookback, short if it fell."""
    change = df["close"] / df["close"].shift(lookback) - 1
    return pd.Series(np.sign(change).fillna(0), index=df.index)


def buy_and_hold(df: pd.DataFrame) -> pd.Series:
    return pd.Series(1.0, index=df.index)


# ------------------------------------------------------------ pairs trading

def fit_pair(close_a: pd.Series, close_b: pd.Series, train_frac: float = 0.6):
    """Fit hedge ratio on the training window and ADF-test the spread.

    Returns (beta, adf_pvalue, spread). Low p-value (< 0.05) means the
    spread is stationary, i.e. the pair is cointegrated on the training
    data and mean-reverting the spread is justified.
    """
    la, lb = np.log(close_a), np.log(close_b)
    n_train = int(len(la) * train_frac)
    beta = np.polyfit(lb.iloc[:n_train], la.iloc[:n_train], 1)[0]
    spread = la - beta * lb
    pvalue = adfuller(spread.iloc[:n_train].dropna())[1]
    return beta, pvalue, spread


def backtest_pair(name: str, close_a: pd.Series, close_b: pd.Series,
                  beta: float, spread: pd.Series, train_frac: float = 0.6,
                  lookback: int = 30, entry: float = 1.5, exit_: float = 0.25,
                  fee: float = 0.001, ann: int = 252) -> Result:
    """Trade the spread's z-score, scored only on the unseen test window.

    Long spread = long A, short beta units of B. The spread's daily
    change is (approximately) the log return of that two-leg portfolio.
    """
    z = (spread - spread.rolling(lookback).mean()) / spread.rolling(lookback).std()
    pos = _zscore_positions(z, entry, exit_).shift(1).fillna(0)

    trades = pos.diff().abs().fillna(0)
    ret = pos * spread.diff().fillna(0) - trades * fee * (1 + abs(beta))

    n_train = int(len(ret) * train_frac)
    test_ret = ret.iloc[n_train:]
    equity = (1 + test_ret).cumprod()
    n_trades = int(round(trades.iloc[n_train:].sum()))
    return Result(name=name, returns=test_ret, equity=equity,
                  n_trades=n_trades, ann=ann)


def best_pair(closes: dict[str, pd.Series]) -> tuple[str, str, float, float, pd.Series]:
    """Among all pairs in a group, return the most cointegrated one.

    Returns (name_a, name_b, beta, pvalue, spread).
    """
    best = None
    for (na, ca), (nb, cb) in combinations(closes.items(), 2):
        joined = pd.concat([ca, cb], axis=1, join="inner").dropna()
        if len(joined) < 200:
            continue
        beta, pvalue, spread = fit_pair(joined.iloc[:, 0], joined.iloc[:, 1])
        if best is None or pvalue < best[3]:
            best = (na, nb, beta, pvalue, spread)
    return best
