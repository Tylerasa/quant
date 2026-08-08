"""Chan-book strategies across 5 asset groups, with per-asset reports.

Output layout:

    results/
      summary.csv               all assets, all strategies
      <Group>/
        summary.csv             this group's table
        <Asset>.png             equity curves of all strategies for that asset
        pair.png                the group's most cointegrated pair trade
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import chan_strategies as cs
from backtester import Result, backtest
from fetch_data import fetch_daily
from fetch_yahoo import fetch_yahoo_daily

RESULTS = Path(__file__).parent / "results"

GROUPS = {
    "Metals": {"Gold": "GC=F", "Silver": "SI=F", "Copper": "HG=F"},
    "Energy": {"WTI Oil": "CL=F", "Nat Gas": "NG=F", "Brent": "BZ=F"},
    "Agriculture": {"Corn": "ZC=F", "Wheat": "ZW=F", "Soybeans": "ZS=F"},
    "Softs": {"Coffee": "KC=F", "Sugar": "SB=F", "Cocoa": "CC=F"},
    "Crypto": {"BTC": "BTCUSDT", "ETH": "ETHUSDT", "SOL": "SOLUSDT"},
}


def load(group: str, ticker: str) -> pd.DataFrame:
    if group == "Crypto":
        return fetch_daily(ticker, days=1250)
    return fetch_yahoo_daily(ticker, years=5)


def plot_asset(folder: Path, asset: str, price: pd.Series,
               results: list[Result]) -> None:
    """One dedicated chart per asset: price on top, strategies below."""
    fig, (ax_price, ax_eq) = plt.subplots(
        2, 1, figsize=(11, 8), sharex=True,
        gridspec_kw={"height_ratios": [1, 2]},
    )
    ax_price.plot(price, color="black", lw=0.8)
    ax_price.set_title(f"{asset} — price")
    ax_price.grid(alpha=0.3)

    for r in results:
        ax_eq.plot(r.equity, label=f"{r.name}  (Sharpe {r.sharpe:.2f}, "
                                   f"maxDD {r.max_drawdown:.0%})")
    ax_eq.set_title(f"{asset} — growth of $1 by strategy")
    ax_eq.legend(fontsize=9)
    ax_eq.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(folder / f"{asset.replace(' ', '_')}.png", dpi=110)
    plt.close(fig)


def plot_pair(folder: Path, name: str, spread: pd.Series, res: Result) -> None:
    fig, (ax_sp, ax_eq) = plt.subplots(2, 1, figsize=(11, 8), sharex=False)
    ax_sp.plot(spread, lw=0.8)
    n_train = int(len(spread) * 0.6)
    ax_sp.axvline(spread.index[n_train], color="red", ls="--", lw=1,
                  label="train | test split")
    ax_sp.set_title(f"{name} — spread (log-price difference)")
    ax_sp.legend(fontsize=9)
    ax_sp.grid(alpha=0.3)

    ax_eq.plot(res.equity, color="tab:green",
               label=f"Sharpe {res.sharpe:.2f}, maxDD {res.max_drawdown:.0%}, "
                     f"{res.n_trades} trades")
    ax_eq.set_title(f"{name} — growth of $1 (test window only)")
    ax_eq.legend(fontsize=9)
    ax_eq.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(folder / "pair.png", dpi=110)
    plt.close(fig)


def run_group(group: str, tickers: dict[str, str]) -> pd.DataFrame:
    ann = 365 if group == "Crypto" else 252
    fee = 0.001 if group == "Crypto" else 0.0005
    folder = RESULTS / group
    folder.mkdir(parents=True, exist_ok=True)

    rows, closes = [], {}
    for asset, ticker in tickers.items():
        df = load(group, ticker)
        closes[asset] = df["close"]
        hl = cs.half_life(df["close"])
        hl_txt = f"{hl:.0f}d" if hl != float("inf") else "none"

        results = [
            backtest("Buy&Hold", df, cs.buy_and_hold(df), fee, ann),
            backtest(f"MeanRev(hl={hl_txt})", df, cs.mean_reversion(df), fee, ann),
            backtest("Momentum90", df, cs.ts_momentum(df), fee, ann),
        ]
        plot_asset(folder, asset, df["close"], results)
        for r in results:
            rows.append({"group": group, "asset": asset, **r.summary()})

    na, nb, beta, pvalue, spread = cs.best_pair(closes)
    pair_name = f"{na}/{nb} spread (ADF p={pvalue:.3f})"
    pair_res = cs.backtest_pair(pair_name, closes[na], closes[nb],
                                beta, spread, fee=fee, ann=ann)
    plot_pair(folder, pair_name, spread, pair_res)
    rows.append({"group": group, "asset": f"{na}/{nb}", **pair_res.summary(),
                 "strategy": "PairsTrade [test only]"})

    table = pd.DataFrame(rows).set_index(["asset", "strategy"])
    table.to_csv(folder / "summary.csv")

    print(f"\n{'=' * 64}\n{group}\n{'=' * 64}")
    print(table.drop(columns="group").to_string())
    return table


def main():
    tables = [run_group(group, tickers) for group, tickers in GROUPS.items()]
    combined = pd.concat(tables)
    combined.to_csv(RESULTS / "summary.csv")

    print(f"\n{'=' * 64}\nWinner per group (by Sharpe)\n{'=' * 64}")
    flat = combined.reset_index()
    for group in GROUPS:
        g = flat[flat["group"] == group]
        w = g.loc[g["sharpe"].astype(float).idxmax()]
        print(f"{group:12s} -> {w['asset']:16s} {w['strategy']:20s} "
              f"sharpe={w['sharpe']}  maxDD={w['max_drawdown']}")
    print(f"\nReports written to {RESULTS}/")


if __name__ == "__main__":
    main()
