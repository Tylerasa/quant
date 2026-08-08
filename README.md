# Quant Trading — Learning Project

Backtesting simple, classic trading strategies on crypto (Bybit) and commodity
futures (Yahoo Finance), following the ideas in **Ernest P. Chan,
_Quantitative Trading: How to Build Your Own Algorithmic Trading Business_**.

The goal is not to find a magic money-maker. It is to learn, hands-on, the
process Chan teaches: form a simple hypothesis, backtest it *honestly*, judge
it by risk-adjusted numbers, and stay skeptical of good-looking results.

---

## 1. Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

API keys live in `.env` (gitignored — never commit credentials). Historical
data is public, so no key is needed for any backtest.

## 2. Usage

```bash
python run.py         # first project: 4 beginner strategies on BTC only
python run_chan.py    # Chan-book strategies across 5 asset groups
```

`run_chan.py` writes one folder per group under `results/`:

```
results/
├── summary.csv            all assets & strategies in one table
├── Metals/                Gold, Silver, Copper
├── Energy/                WTI Oil, Nat Gas, Brent
├── Agriculture/           Corn, Wheat, Soybeans
├── Softs/                 Coffee, Sugar, Cocoa
└── Crypto/                BTC, ETH, SOL
    ├── BTC.png            price + all strategies for that asset
    ├── ...
    ├── pair.png           the group's pairs trade (train/test split shown)
    └── summary.csv        metrics table for the group
```

### Why these particular assets and groups

The universe wasn't random — each choice serves a learning purpose:

1. **Groups are built around shared economic drivers.** Pairs trading only
   makes sense between assets tied by real supply/demand links: WTI and
   Brent are nearly the same barrel of oil; corn and soybeans compete for
   the same farmland; gold and silver respond to the same monetary demand;
   coffee, sugar and cocoa are all weather-driven tropical crops. Grouping
   this way gives cointegration a *reason* to exist — Chan's warning is to
   never pair assets just because their charts look similar.

2. **The groups deliberately span different market personalities.** Metals
   (macro/monetary, trending), energy (geopolitics, violent swings),
   agriculture (harvest cycles → mean reversion), softs (weather shocks),
   crypto (sentiment-driven, extreme trends). With opposite personalities in
   the sample, the "no strategy is best everywhere" lesson has to reveal
   itself — a universe of only trending assets would have crowned momentum
   and taught the wrong lesson.

3. **Each ticker is its market's liquid benchmark** (GC, CL, ZC, KC futures;
   BTC/ETH/SOL in crypto). Liquid markets have tight spreads, so our simple
   fee model is realistic, and free daily data (Yahoo Finance, Bybit) is
   long and clean.

4. **Three assets per group** is the minimum that lets us both compare
   strategies *within* a group and search 3 candidate pairs for
   cointegration, while keeping every result table small enough to read.

## 3. What a backtest is

Replay history day by day and ask: *if I had followed this rule, what would
have happened?* Every strategy here boils down to one daily decision per
asset: **+1** (own it / long), **0** (cash), or **-1** (bet against it /
short). The backtester (`backtester.py`) turns those decisions into daily
profit/loss and computes:

| Metric | Meaning | Rule of thumb |
|---|---|---|
| Total return / CAGR | How much $1 grew (CAGR = per year) | Higher is better, but never alone |
| **Sharpe ratio** | Return per unit of volatility — the "smoothness" of the ride | < 0.5 weak, ~1 decent, 2+ excellent |
| **Max drawdown** | Worst peak-to-valley loss you'd have lived through | The "can I emotionally survive this?" number |
| Trades | How often it buys/sells | More trades = more fees eating returns |

Chan (ch. 3) hammers that Sharpe and drawdown matter more than raw return:
a strategy you abandon in a panic during a 60% drawdown earns you nothing.

### The two honesty rules (Chan, ch. 3 — backtesting biases)

1. **No lookahead bias.** A signal computed from today's closing price cannot
   be traded at today's close — you'd be using information from the future.
   Every position here is shifted one day: today's decision earns *tomorrow's*
   return (`backtester.py`).
2. **Pay transaction costs.** Every entry/exit is charged a fee
   (0.1% crypto, 0.05% futures). High-turnover strategies must overcome
   this drag — many "profitable" backtests die the moment fees are added.

A third bias to keep in mind when reading results: **data-snooping bias**
(Chan ch. 3): if you test enough rules on the same history, one will look
great by pure luck. Antidotes: keep rules simple, test out-of-sample,
distrust anything that only works with one magic parameter.

## 4. The strategy families, and *why* these ones

Chan's core insight (ch. 7) is that almost every simple strategy is a bet on
one of two opposite market behaviors:

- **Momentum / trend-following** — "what went up keeps going up."
  Works when crowds pile into moves gradually (news diffuses slowly,
  FOMO builds). Fails in sideways markets: you buy every fake breakout,
  sell every fake breakdown, and bleed fees ("whipsaw").
- **Mean reversion** — "what stretched too far snaps back."
  Works in range-bound markets with a stable anchor (supply/demand
  equilibrium for a commodity). Fails catastrophically in strong trends —
  you keep buying a falling knife or shorting a rocket.

No strategy is "the best" — each is right for a market *personality*
(regime). So the sensible procedure, and what `run_chan.py` does, is to run
**both families plus a benchmark on every asset** and let the data reveal
each market's personality. The implementations (`chan_strategies.py`):

### 4.1 Buy & Hold — the benchmark
Always long. Not really a strategy; it's the bar to clear. If your clever
rule returns less *and* draws down more than doing nothing, delete it.

### 4.2 Mean reversion with half-life (Chan ch. 7)
How do we pick the lookback window instead of guessing a magic number?
Chan's **half-life** technique: regress today's price change on yesterday's
price level. If high prices predict negative changes, the series
mean-reverts, and the math gives the number of days a deviation takes to
shrink by half. We use that half-life as the z-score lookback:

- z-score = how many standard deviations price is from its recent average
- enter long when z < -1.5 (stretched cheap), short when z > +1.5
  (stretched rich), exit near z = 0 (back to normal)

The half-life is also a **diagnostic**: wheat's ~123 days says "genuinely
mean-reverting — tradeable"; BTC's ~212 days says "reverts so slowly it's
effectively a trending asset — don't fade it." The results confirmed both.

### 4.3 Time-series momentum
Is the price higher than 90 days ago? Long if yes, short if no. Deliberately
dumb — the point of this project is comparing *families*, not tuning
parameters (that way lies data-snooping).

### 4.4 Pairs trading (Chan ch. 7 — his famous GLD/GDX example)
Two related assets (oil & gas, corn & soybeans) share supply/demand drivers,
so their *ratio* is more stable than either price. Trade the **spread**:
when it stretches, bet on it snapping back — long the cheap one, short the
expensive one. This is **market-neutral**: it can profit whether the sector
rises or falls, because you're betting only on the *relationship*.

Chan's discipline, followed here (`chan_strategies.py`):

1. **Fit on training data only** — hedge ratio (how many units of B per
   unit of A) is estimated on the first 60% of history.
2. **Verify cointegration** — an ADF test checks the spread is truly
   stationary (mean-reverting). p < 0.05 = the pair is genuinely linked.
   No cointegration → no trade. (ETH/SOL failed with p=0.29; trading it
   anyway lost 60% — the test earns its keep.)
3. **Score on the unseen 40%** — out-of-sample results are the only ones
   that count. In-sample results are just curve-fitting until proven
   otherwise.

## 5. What the results showed (2021–2026, per group)

| Group | Historical winner | Sharpe | Why it makes sense |
|---|---|---|---|
| Metals | Gold buy & hold | 1.08 | Gold trended up all period; monetary demand |
| Energy | WTI/NatGas pairs | 0.61 | Linked by energy demand (p=0.011), spread mean-reverted out-of-sample |
| Agriculture | Wheat mean reversion | 0.42 | Harvest cycles anchor prices → range-bound |
| Softs | Sugar mean reversion | 0.62 | Same story: supply/demand equilibrium |
| Crypto | BTC buy & hold | 0.92 | Strong multi-year trend; fading it was ruinous |

Patterns worth internalizing:

- **Trending assets punished mean reversion brutally** (BTC MeanRev -51%,
  Cocoa MeanRev -82%). Fading a trend is stepping in front of a train.
- **Choppy assets punished momentum** (wheat momentum: -61% across 151
  trades — death by whipsaw and fees).
- **A passed statistical test is evidence, not a guarantee**: Coffee/Sugar
  was cointegrated in training (p=0.006) yet lost out-of-sample.
  Relationships drift. This is why live strategies are monitored, not
  set-and-forgotten.
- **"Winner" means winner *over this particular history*.** A different
  5-year window can crown a different strategy. Robustness across periods,
  assets, and parameters — not one shiny backtest — is what earns real money.

## 6. Files

| File | Role |
|---|---|
| `fetch_data.py` | Bybit daily candles (crypto), cached in `data/` |
| `fetch_yahoo.py` | Yahoo Finance daily data (commodity futures), cached |
| `strategies.py` | First-project long-only strategies (BTC intro) |
| `chan_strategies.py` | Half-life estimator, z-score mean reversion, momentum, pairs trading + ADF |
| `backtester.py` | Positions → returns after fees; Sharpe/CAGR/drawdown |
| `run.py` | Intro backtest: 4 strategies on BTC |
| `run_chan.py` | The 5-group tournament; writes `results/` |
| `kelly.py` | Kelly criterion: optimal leverage f* = mean/variance |
| `run_kelly.py` | Sizes our proven strategies; writes `results/Kelly/` |

### Position sizing — the Kelly criterion (Chan ch. 6)

Once you trust a strategy, how much do you bet? Kelly's answer: leverage
f* = m/s² maximizes long-run compound growth. Key properties, all visible
in `results/Kelly/`:

- Growth vs leverage is a hill: it *peaks* at f* and turns **negative**
  past ~2·f* — a winning strategy, overbet, loses money.
- The penalty is asymmetric: betting half of optimal costs a little growth;
  betting double of optimal can mean ruin.
- f* is computed from *estimates* of m and s that drift out-of-sample
  (see BTC: train said f*=3.3, then the test window fell). Estimation
  error + asymmetry = Chan's advice: **trade half-Kelly at most**.

## 7. Where to go next (mapped to the book)

- **Position sizing — Kelly criterion (Chan ch. 6):** how much capital to
  put on each trade. The next big lever after strategy choice.
- **Parameter sensitivity:** vary the momentum lookback (30/60/90/180) and
  mean-reversion thresholds; a robust strategy degrades gracefully,
  an overfit one collapses.
- **More regimes:** rerun on 2017–2021 data and watch the winners change.
- **Paper trading (Chan ch. 5 — execution):** wire the best-understood
  strategy to the Bybit demo account and discover how live fills differ
  from backtest assumptions.
