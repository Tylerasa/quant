"""Kelly criterion for position sizing (Chan ch. 6).

Given a strategy's daily returns, how much leverage f maximizes long-run
compound growth?

    f* = m / s^2        (mean daily return / variance of daily returns)

Intuition: growth has two forces. Leverage multiplies your average return
(good, linear in f) but also multiplies volatility, and volatility *drags*
compound growth (bad, quadratic in f):

    g(f) ~= f*m - (f*s)^2 / 2       per day

So growth rises with f, peaks exactly at f* = m/s^2, then falls — and past
2*f* it goes NEGATIVE: a profitable strategy, overbet, loses money.
That asymmetry (underbetting costs a little, overbetting can ruin you) plus
the fact that m and s are only *estimates* is why Chan recommends trading
HALF-Kelly in practice.
"""

import numpy as np
import pandas as pd


def kelly_leverage(returns: pd.Series) -> float:
    """Full-Kelly optimal leverage f* = mean / variance."""
    r = returns.dropna()
    return r.mean() / r.var()


def growth_rate(returns: pd.Series, f: float, ann: int = 252) -> float:
    """Theoretical annualized compound growth at leverage f."""
    r = returns.dropna()
    g_daily = f * r.mean() - (f ** 2) * r.var() / 2
    return g_daily * ann


def apply_leverage(returns: pd.Series, f: float) -> pd.Series:
    """Equity curve of the strategy run at constant leverage f.

    Daily loss is floored at -100%: if a leveraged day wipes the account,
    equity goes to zero and stays there (ruin is absorbing — you cannot
    trade your way back from nothing).
    """
    lev = (f * returns).clip(lower=-1.0)
    return (1 + lev).cumprod()


def leverage_sweep(returns: pd.Series, f_values: np.ndarray,
                   ann: int = 252) -> pd.DataFrame:
    """Realized performance at each leverage level."""
    rows = []
    for f in f_values:
        equity = apply_leverage(returns, f)
        final = equity.iloc[-1]
        years = len(returns) / ann
        cagr = final ** (1 / years) - 1 if final > 0 else -1.0
        peak = equity.cummax()
        max_dd = (equity / peak - 1).min()
        rows.append({"leverage": f, "cagr": cagr, "max_drawdown": max_dd})
    return pd.DataFrame(rows)
