# Playbook: do my trading setups hold up on BTC and ETH?

These are setups I know from trading: ranges, sweeps, PO3, breakouts, trendline breaks and liquidation zones. A chart can
make any of them look convincing, so I wrote each one as an exact rule and compared it with random entries that use the
same direction, stop and targets.

I started with thirteen variants and a pass mark set in advance. This study is separate from the first one and does not
touch its ledger. R is the amount risked down to the initial stop.

| Mean R per trade | 2021-2024 (design) | 2017-2020 (exam 1) | 2025-2026 (exam 2) |
|---|---|---|---|
| Quick sweep back to mid-range, 4h (not a faithful PO3) | +0.28 | -0.76 | not opened |
| Golden pocket pullback | -0.08 | -0.11 | not opened |
| 20-day breakout, long only, trailing stop | +0.62 | +1.32 | -0.03 |
| **20-day breakout, long and short, trailing stop** | **+0.31** | **+1.01** | **+0.30** |

**The setup that passed.** On a 4h close beyond the 20-day high (or low), enter at the next open. Initial stop at the
middle of the 20-day range, then trail it at the 10-day low (or high). No profit target. BTC and ETH only.

Caveats: the exam 2 confidence interval is -0.23 to +0.93 R and includes zero. Two trades still open on 30 November 2026
supply 6.6 of its 15.4 R. The 2017-2020 data is spot, without funding.

## PO3

My first version was only a quick sweep back to mid-range, which is not PO3. `po3.py` codes the full model: range,
manipulation clearly outside it, reclaim, retest of the edge, targets at the opposite edge and one range height beyond.
It finds the ARBUSDT example of 10 February 2025 that I used as a model.
Mean R after costs, half off at the first target:

| Entry | 2021-2024 | 2017-2020 | Trades |
|---|---|---|---|
| 5m retest | -0.13 | +0.05 | 7,789 |
| 15m retest | -0.02 | +0.05 | 2,478 |
| 1h retest | -0.03 | +0.14 | 547 |
| 4h retest | +0.17 | +0.25 | 122 |
| 4h reclaim close | +0.25 | +0.30 | 143 |

On 5m and 15m it beats random entries in both periods, but fees take the gain. On 4h it is positive in both, without
clearly beating random entries in 2017-2020 (p = 0.15). No variant passed both periods, so 2025-2026 stays closed for it.

## Trendline breaks and a long/short bias

`context.py`, mean R after costs:

| Setup | 2021-2024 | 2017-2020 | 2025-2026 | Verdict |
|---|---|---|---|---|
| Trendline break, 2R target | -0.05 | +0.11 | not opened | rejected |
| Trendline break near the range edge | -0.11 | -0.12 | not opened | rejected |
| Trendline break with the 33-day trend, trailing stop | +0.45 | +1.16 | +0.46 | p = 0.14 in 2025-2026, narrowly fails |
| 20-day breakout with the 200-day trend | +0.31 | +1.14 | +0.64 | passes, but its 2025-2026 result was not a clean test |
| PO3 4h with the 33-day trend | -0.05 | +0.30 | not opened | the filter removes the good trades |

The trendline result rests on a few large winners: without the best three trades, 2021-2024 averages -0.06 R.

```bash
python playbook/fetch_early.py
python playbook/study.py design early
python playbook/study.py final break20_trail,break20_long_trail   # already opened once
python playbook/portfolio.py
python playbook/fetch_5m.py early5 spot 2017-08 2020-12 BTCUSDT ETHUSDT
python playbook/fetch_5m.py design5 um 2021-01 2024-12 BTCUSDT ETHUSDT
python playbook/po3.py design,early
python playbook/context.py design,early
python playbook/fetch_5m.py final5 um 2024-04 2026-11 BTCUSDT ETHUSDT
python playbook/watch.py --loop
```

## Volatility and the paper-trading watcher

`volatility.py` ranks 30-day volatility within the past year. In the top third, breakouts and trendline breaks averaged
-0.20 R over 121 trades, against +0.87 R otherwise, with the same sign in all three periods. It gave no stable hint about
the side, and no pattern for PO3. This rule was found on the same data it is measured on.

`watch.py` runs the three setups on live public prices with fictitious money: double-click `vigilante.command`. It places
no orders. Signals seen more than an hour late are kept out of the fictitious account. `panel.html` shows prices, levels,
trades and the account. `hotspots.py` records real liquidation levels every hour: Hyperliquid positions of about 400 large
or active accounts, stored as totals per price, and OKX liquidations. No signal uses them. Everything recorded stays in
`playbook/live/`, which git ignores. The watcher needs the data files below on its first run, and macOS for notifications.

## Liquidation hot spots

`liquidations.py` estimates them from Binance open interest and an assumed leverage split, 2021-2024. The heavier side was
touched first 55.1% of the time, against 54.3% expected from distance alone. Fading a large cleared cluster, one position
at a time, made nothing before costs over 4 or 24 hours (-0.5 and -2.7 bps) and +7 bps over 72 hours, below the 12 bps of
cost. PO3 trades did no better when the manipulation cleared more of them. This rejects the estimate, not real liquidation
levels, which have no free history that I could find.
