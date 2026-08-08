"""Kelly position sizing (Chan ch. 6) applied to our proven strategies.

Discipline, as always: estimate the Kelly leverage f* on the TRAINING
window (first 60%), then judge every leverage level on the unseen TEST
window. This shows both Kelly's power and why estimation error makes
full-Kelly dangerous — Chan's argument for trading half-Kelly.

Output: results/Kelly/<strategy>.png + summary.csv
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import chan_strategies as cs
import kelly
from backtester import backtest
from fetch_data import fetch_daily
from fetch_yahoo import fetch_yahoo_daily

OUT = Path(__file__).parent / "results" / "Kelly"
TRAIN_FRAC = 0.6


def strategy_returns() -> dict[str, tuple[pd.Series, int]]:
    """Daily net returns for the strategies worth sizing. -> {name: (returns, ann)}"""
    gold = fetch_yahoo_daily("GC=F")
    sugar = fetch_yahoo_daily("SB=F")
    btc = fetch_daily("BTCUSDT", days=1250)

    return {
        "Gold_BuyHold": (
            backtest("", gold, cs.buy_and_hold(gold), 0.0005, 252).returns, 252),
        "Sugar_MeanRev": (
            backtest("", sugar, cs.mean_reversion(sugar), 0.0005, 252).returns, 252),
        "BTC_BuyHold": (
            backtest("", btc, cs.buy_and_hold(btc), 0.001, 365).returns, 365),
        "BTC_Momentum90": (
            backtest("", btc, cs.ts_momentum(btc), 0.001, 365).returns, 365),
    }


def analyze(name: str, returns: pd.Series, ann: int) -> dict:
    n_train = int(len(returns) * TRAIN_FRAC)
    train, test = returns.iloc[:n_train], returns.iloc[n_train:]

    f_full = kelly.kelly_leverage(train)
    f_half = f_full / 2

    # realized out-of-sample performance across leverage levels
    f_grid = np.linspace(0.25, max(2.5 * f_full, 4), 40)
    sweep = kelly.leverage_sweep(test, f_grid, ann)

    fig, (ax_g, ax_eq) = plt.subplots(2, 1, figsize=(11, 9))

    ax_g.plot(sweep["leverage"], sweep["cagr"] * 100, label="realized on TEST data")
    theo = [kelly.growth_rate(train, f, ann) * 100 for f in f_grid]
    ax_g.plot(f_grid, theo, ls="--", alpha=0.7,
              label="theoretical (from TRAIN estimates)")
    ax_g.axvline(f_full, color="red", ls=":", label=f"full Kelly f*={f_full:.1f}")
    ax_g.axvline(f_half, color="green", ls=":", label=f"half Kelly {f_half:.1f}")
    ax_g.axhline(0, color="black", lw=0.5)
    ax_g.set_xlabel("leverage f")
    ax_g.set_ylabel("annualized growth %")
    ax_g.set_title(f"{name} — growth vs leverage (Kelly estimated on train, "
                   "scored on test)")
    ax_g.legend(fontsize=9)
    ax_g.grid(alpha=0.3)

    for f, label in [(1.0, "1x (unlevered)"),
                     (f_half, f"half Kelly ({f_half:.1f}x)"),
                     (f_full, f"full Kelly ({f_full:.1f}x)"),
                     (1.5 * f_full, f"1.5x Kelly ({1.5 * f_full:.1f}x) — overbet")]:
        eq = kelly.apply_leverage(test, f)
        ax_eq.plot(eq, label=label)
    ax_eq.set_yscale("log")
    ax_eq.set_ylabel("growth of $1 on test window (log)")
    ax_eq.set_title(f"{name} — the same strategy at different bet sizes")
    ax_eq.legend(fontsize=9)
    ax_eq.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=110)
    plt.close(fig)

    def stats(f):
        eq = kelly.apply_leverage(test, f)
        years = len(test) / ann
        final = eq.iloc[-1]
        cagr = final ** (1 / years) - 1 if final > 0 else -1.0
        dd = (eq / eq.cummax() - 1).min()
        return cagr, dd

    c1, d1 = stats(1.0)
    ch, dh = stats(f_half)
    cf, df_ = stats(f_full)
    return {
        "strategy": name,
        "kelly_f*": round(f_full, 2),
        "half_f": round(f_half, 2),
        "cagr@1x": f"{c1:+.1%}", "maxDD@1x": f"{d1:.0%}",
        "cagr@half": f"{ch:+.1%}", "maxDD@half": f"{dh:.0%}",
        "cagr@full": f"{cf:+.1%}", "maxDD@full": f"{df_:.0%}",
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [analyze(name, ret, ann)
            for name, (ret, ann) in strategy_returns().items()]
    table = pd.DataFrame(rows).set_index("strategy")
    table.to_csv(OUT / "summary.csv")
    print(table.to_string())
    print(f"\nPlots written to {OUT}/")


if __name__ == "__main__":
    main()
