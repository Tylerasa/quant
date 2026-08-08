"""Vectorized backtester.

Takes a position series (0/1 per day) and price data, produces daily
strategy returns and summary metrics.

Two things beginners often get wrong, handled here:
1. Lookahead bias — we shift positions by 1 day: a signal from today's
   close earns tomorrow's return, not today's.
2. Trading costs — every position change pays a fee (default 0.1% per
   side, roughly Bybit taker fee + a little slippage).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

@dataclass
class Result:
    name: str
    returns: pd.Series          # daily strategy returns
    equity: pd.Series           # cumulative growth of $1
    n_trades: int
    ann: int = 365              # trading days per year (365 crypto, 252 commodities)

    @property
    def total_return(self) -> float:
        return self.equity.iloc[-1] - 1

    @property
    def cagr(self) -> float:
        years = len(self.returns) / self.ann
        return self.equity.iloc[-1] ** (1 / years) - 1

    @property
    def sharpe(self) -> float:
        if self.returns.std() == 0:
            return 0.0
        return self.returns.mean() / self.returns.std() * np.sqrt(self.ann)

    @property
    def max_drawdown(self) -> float:
        peak = self.equity.cummax()
        return (self.equity / peak - 1).min()

    @property
    def exposure(self) -> float:
        """Fraction of days with a position on."""
        return (self.returns != 0).mean()

    def summary(self) -> dict:
        return {
            "strategy": self.name,
            "total_return": f"{self.total_return:+.1%}",
            "cagr": f"{self.cagr:+.1%}",
            "sharpe": f"{self.sharpe:.2f}",
            "max_drawdown": f"{self.max_drawdown:.1%}",
            "trades": self.n_trades,
        }


def backtest(name: str, df: pd.DataFrame, position: pd.Series,
             fee: float = 0.001, ann: int = 365) -> Result:
    """Run a backtest: position held each day -> daily returns after fees.

    Positions may be -1 (short), 0 (cash) or +1 (long).
    """
    daily_ret = df["close"].pct_change().fillna(0)

    # trade the day AFTER the signal (no lookahead)
    pos = position.shift(1).fillna(0)

    trades = pos.diff().abs().fillna(0)          # 2.0 when flipping long<->short
    strat_ret = pos * daily_ret - trades * fee
    equity = (1 + strat_ret).cumprod()

    return Result(name=name, returns=strat_ret, equity=equity,
                  n_trades=int(round(trades.sum())), ann=ann)
