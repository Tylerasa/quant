"""Backtest all strategies on BTCUSDT and compare them."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import strategies
from backtester import backtest
from fetch_data import fetch_daily

SYMBOL = "BTCUSDT"


def main():
    df = fetch_daily(SYMBOL, days=1000)
    print(f"{SYMBOL}: {len(df)} daily candles, "
          f"{df.index[0].date()} to {df.index[-1].date()}\n")

    results = [
        backtest("Buy & Hold", df, strategies.buy_and_hold(df)),
        backtest("SMA 20/50 Crossover", df, strategies.sma_crossover(df)),
        backtest("RSI Mean Reversion", df, strategies.rsi_reversion(df)),
        backtest("Momentum 90d", df, strategies.momentum(df)),
    ]

    table = pd.DataFrame([r.summary() for r in results]).set_index("strategy")
    print(table.to_string())

    fig, ax = plt.subplots(figsize=(11, 6))
    for r in results:
        ax.plot(r.equity, label=r.name)
    ax.set_yscale("log")
    ax.set_ylabel("Growth of $1 (log scale)")
    ax.set_title(f"{SYMBOL} — strategy equity curves")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("equity_curves.png", dpi=120)
    print("\nSaved equity_curves.png")


if __name__ == "__main__":
    main()
