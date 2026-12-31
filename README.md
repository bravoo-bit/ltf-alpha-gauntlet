# LTF Alpha Gauntlet

I trade, and I know how easily a good-looking backtest can fool me. I built this project to find out which of my ideas
hold up once costs, luck and unseen data are taken into account.

It has two parts. In the first, I let a language model propose intraday signals and designed the process to reject any
that could be explained by chance. In the second, I put the setups from my own trading experience through the same
discipline, and I now follow the survivors live with fictitious money.

I developed it with the help of AI (Claude Code). The questions, the trading setups and the direction of the research are
mine.

## What I found

| Study | Ideas tested | Result |
|---|---|---|
| Signals proposed by AI | 24 | None accepted. The best fell from a Sharpe of 1.75 to 0.37 on unseen data |
| Setups from my trading experience | Ranges, PO3, breakouts, trendlines, liquidation zones | One passed every exam, and is now being tested live |

## Study 1: can an AI find an intraday edge?

A language model can suggest plausible trading ideas faster than anyone can check them. I therefore put the effort into
the checking. The model can be as creative as it likes, but it cannot see the future, hide its failures or grade its own
work.

1. **The idea.** The model submits a signal and the reason it should work, written in a
   [small expression language](gauntlet/dsl.py). Every operator only looks backwards, so look-ahead bias cannot be
   written down.
2. **The backtest** trades at the next bar's open and charges 6 bps on every unit of turnover, plus actual funding.
3. **The ledger** records every trial, good or bad, in a [hash-chained log](results/ledger.jsonl). Removing a failed
   trial breaks the chain.
4. **The gates.** A signal must pass all four:
   - a [deflated Sharpe ratio](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551) of at least 0.95, which
     accounts for the number of trials
   - a profit in 3 of 4 years
   - a profit in 4 of 5 coins
   - a profit at twice the assumed cost
5. **The holdout** opens once. After that, the ledger accepts no more trials.

The data is 15-minute bars for BTC, ETH, SOL, BNB and XRP perpetual futures from Binance's public archive, January 2021
to November 2026: about one million bars, each file verified against its published checksum.

![Net Sharpe ratio in development and on the holdout](results/decay.png)

<sub>* The gradient boosting model needs a year of history first, so its development period is 2022–2024.</sub>

What I take from it:

- **Costs decide everything at this horizon.** Fading 15-minute moves loses money before costs and has a net Sharpe of
  −35 after them. Reversal after volume spikes does earn something before costs (0.65), but only 1.4 bps per unit
  traded, against 6 bps of cost.
- **Only slow signals got close.** Everything with a net Sharpe above 0.7 looks back a week or more. That is ordinary
  trend following and relative strength, not an intraday edge.
- **Luck goes a long way.** Out of 500 random formulas, the best reached 1.35 in development, and 10 would pass a 95%
  significance test that ignores the number of attempts. The ten best averaged 1.03, then −0.30 on the holdout.
- **Buying and holding was hard to beat.** An equal-weighted basket had a Sharpe of 1.38 in development, more than most
  of the signals, and −0.24 on the holdout.
- **Machine learning did not rescue it.** A walk-forward gradient boosting model had a Sharpe of 0.96 before costs on
  the holdout and 0.08 after them.

![Development Sharpe of 500 random formulas](results/null.png)

All 24 trials, with their rationale, are in [results/RESULTS.md](results/RESULTS.md).

## Study 2: setups from my own trading

I trade ranges, breakouts and liquidity moves, always with a defined stop. In the [playbook](playbook/README.md) I turned
those setups into exact rules for BTC and ETH and asked whether they beat random entries with the same stop and targets.
I kept 2017–2020 and 2025–2026 apart as separate exams.

- **The 20-day breakout passed every exam.** Long and short, with a trailing stop, it made +0.31, +1.01 and +0.30 R per
  trade after costs in the three periods. The 2025–2026 interval, −0.23 to +0.93, still includes zero, so I do not
  consider it proven.
- **PO3 (range, manipulation, distribution) is promising on 4-hour charts.** It made money in both periods tested, but
  not clearly more than chance. On 5 and 15 minutes the pattern exists and fees consume it.
- **Volatility says when, not which way.** Breakouts and trendline breaks paid when volatility was normal or low, and
  lost when it was already high.
- **Estimated liquidation zones predicted nothing.** I now record real ones every hour, to test them properly later.

![Paper-trading panel](docs/panel.png)

The live test runs these rules on public prices with a fictitious account. It started on 30 December 2026, so there is no
track record yet. To have something to compare it with, I simulated the ten months before:

![Simulated history, March to December 2026](docs/history.png)

**This is a simulation, not a track record.** The rules made +19.3% with a worst fall of 5.5%, while BTC lost 27.1%. I had
already seen part of those months when I chose the rules, so I expect less from the live test. A
[bot](playbook/README.md#bot-on-hyperliquids-test-network) can also send the signals to Hyperliquid's test network, with
fictitious money.

## Run it

```bash
pip install -e ".[agent,dev]"
python -m gauntlet data          # about 80 MB, one minute
python -m gauntlet standings     # recompute the first study
pytest
```

The published ledger is closed. To start your own study, move `results/ledger.jsonl` away, then:

```bash
python -m gauntlet eval "tanh(zscore(funding, 672))" --rebalance 32 --why "your reason, before you see the score"

ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python -m gauntlet agent --trials 20

python -m gauntlet open-holdout  # once
```

The agent uses Claude Opus 5.6 through the Messages API, with one tool: `evaluate_signal`. It has no way to reach the
holdout. The commands for the second study are in the [playbook](playbook/README.md).

## Limitations

- **The model may remember the holdout.** Claude's training data covers part of 2025–2026, so the holdout is unseen by
  the process but not strictly by the model. Only live testing would settle that.
- **The published session ran inside Claude Code**, with Claude Opus 5.6 calling the `eval` command. The standalone
  `agent` command is tested against a local fake of the API, not yet in a full live session.
- **One rule changed during the first study.** After trial 8, the deflated Sharpe ratio was switched to measure the spread
  between trials before costs, because one cost-ruined signal had made the hurdle unreachable. The thresholds did not
  change, and the amendment is in the ledger.
- **The random control was rebuilt once.** Its first version contained formulas that were always long, so it was
  measuring buy-and-hold instead of luck. It plays no part in accepting or rejecting signals.
- **The coins were chosen with hindsight.** They are large today, which flatters trend signals in 2021.
- **I tested many variants of my setups**, so some of the good results may be luck. That is why the live test matters.
- **Execution is simple:** a flat cost per trade, with no order book, market impact or latency.

This is research, not investment advice.
