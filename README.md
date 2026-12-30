# LTF Alpha Gauntlet

An LLM proposes intraday trading signals. An independent harness tries to kill them.

Language models can generate plausible trading ideas faster than anyone can check them, which makes it easier than
ever to find a backtest that looks great by luck. This project puts the effort on the other side: a research process
in which the model can be as creative as it likes, but cannot see the future, hide its failures or grade its own work.

**Result of the first study: 24 ideas tested, none accepted.** The best one had a Sharpe ratio of 1.75 after costs over
2021–2024. The harness rejected it as too likely to be luck. On data nobody had looked at (2025–2026) it made 0.37.

![Net Sharpe ratio in development and on the holdout](results/decay.png)

<sub>* The gradient boosting model needs a year of history first, so its development period is 2022–2024.</sub>

## How it works

1. **The researcher** (Claude, or you) submits a signal and the reason it should work. The signal is written in a
   [small expression language](gauntlet/dsl.py), not Python. Every operator only looks backwards, so look-ahead bias
   cannot be written down.
2. **The backtest** trades at the next bar's open and charges 6 bps on every unit of turnover, plus actual funding.
3. **The ledger** records every trial, good or bad, in a [hash-chained log](results/ledger.jsonl). Removing a failed
   trial breaks the chain.
4. **The gates** decide. A signal must pass all four:
   - a [deflated Sharpe ratio](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551) of at least 0.95, which
     accounts for the number of trials
   - a profit in 3 of 4 years
   - a profit in 4 of 5 coins
   - a profit at twice the assumed cost
5. **The holdout** opens once. After that, the ledger accepts no more trials.

The data is 15-minute bars for BTC, ETH, SOL, BNB and XRP perpetual futures from Binance's public archive, January 2021
to November 2026: about one million bars, each file verified against its published checksum.

## What the study found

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

## Second study: chart setups, and a live paper test

The [playbook](playbook/README.md) puts popular discretionary setups through the same discipline on BTC and ETH: ranges,
liquidity sweeps (PO3), golden pocket, breakouts, trendline breaks and liquidation hot spots. Rules and pass marks were
fixed before each run, results are compared with random entries that share the same stop and targets, and 2017–2020 and
2025–2026 serve as separate exams.

- **One setup passed every exam:** a 20-day breakout, long and short, with a trailing stop (+0.31, +1.01 and +0.30 R per
  trade after costs). Its 2025–2026 interval, −0.23 to +0.93, still includes zero.
- **PO3 is positive on 4-hour charts but unproven.** On 5 and 15 minutes fees consume the pattern.
- **Breakouts and trendline breaks paid when volatility was normal or low**, and lost when it was already high.
- **Estimated liquidation hot spots predicted nothing.** Real ones are now being recorded to test later.

![Paper-trading panel](docs/panel.png)

A watcher runs the surviving rules on live public prices with fictitious money. It places no orders. It started on
30 December 2026, so there is no track record yet.

## Run it

```bash
pip install -e ".[agent,dev]"
python -m gauntlet data          # about 80 MB, one minute
python -m gauntlet standings     # recompute the published study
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
holdout.

## Limitations

- **The model may remember the holdout.** Claude's training data covers part of 2025–2026, so the holdout is unseen by
  the process but not strictly by the model. Only live paper trading from today would settle that.
- **The published session ran inside Claude Code**, with Claude Opus 5.6 calling the `eval` command. The standalone
  `agent` command is tested against a local fake of the API, not yet in a full live session.
- **One rule changed during the study.** After trial 8, the deflated Sharpe ratio was switched to measure the spread
  between trials before costs, because one cost-ruined signal had made the hurdle unreachable. The thresholds did not
  change, and the amendment is in the ledger.
- **The random control was rebuilt once.** Its first version contained formulas that were always long, so it was
  measuring buy-and-hold instead of luck. It plays no part in accepting or rejecting signals.
- **The coins were chosen with hindsight.** They are large today, which flatters trend signals in 2021.
- **Execution is simple:** a flat cost per trade, with no order book, market impact or latency.

This is research code, not investment advice.

Built with Claude Code, which wrote much of the code under the author's direction.
