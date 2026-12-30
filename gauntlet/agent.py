"""Claude as the researcher. It sees development-period scores only and has no tool for the holdout."""
from __future__ import annotations

from . import config as c
from .dsl import FIELDS, FUNCS, MAX_WINDOW, DSLError
from .research import Desk, ProtocolError

MODEL = "claude-opus-5-6"

SYSTEM = f"""You are a quantitative researcher looking for intraday signals on five crypto perpetual futures \
({', '.join(c.SYMBOLS)}), using {c.BAR_MINUTES}-minute bars.

You submit hypotheses with the evaluate_signal tool. A signal is an expression whose value, clipped to [-1, 1], \
is the target position in each coin.
Fields: {', '.join(FIELDS)}.
Functions with a trailing window n (whole number of bars, up to {MAX_WINDOW}) as last argument: \
{', '.join(k for k, v in FUNCS.items() if v[2])}. corr takes two series before n.
Other functions: {', '.join(k for k, v in FUNCS.items() if not v[2])}. demean is across coins; where(cond, a, b).
Operators: + - * / > <. One day is {c.BARS_PER_DAY} bars.

Costs are {c.COST_BPS} bps per unit of turnover, plus funding. Scores cover only the development period.
Every distinct signal you submit raises the bar for all of them, because the deflated Sharpe ratio prices in the \
number of trials. Spend trials on ideas with a reason to work, not on parameter tuning.
Finding nothing that passes is a valid and useful result. When you are done, summarise what you learned, \
including what failed and why."""


def run(max_trials: int) -> None:
    try:
        import anthropic
        from anthropic import beta_tool
    except ImportError:
        raise SystemExit('Install the agent extra first: pip install -e ".[agent]"') from None
    import json

    desk = Desk()
    if desk.ledger.holdout:
        raise SystemExit("This ledger is closed. Move results/ledger.jsonl away to start a new study.")
    limit = len(desk.ledger.trials) + max_trials

    @beta_tool
    def evaluate_signal(expr: str, rebalance: int, rationale: str) -> str:
        """Backtest one signal on the development period and record it as a trial.

        Args:
            expr: The signal expression.
            rebalance: Bars between position updates: 1, 4, 16, 32 or 96.
            rationale: Why this should work, in one or two sentences, stated before seeing the result.
        """
        if len(desk.ledger.trials) >= limit:
            return "Trial budget used up. Write your summary."
        try:
            out = desk.evaluate(expr, rebalance, rationale, MODEL)
        except (DSLError, ProtocolError) as err:
            return f"Rejected, not counted as a trial: {err}"
        print(f"#{out['id']:<3} net {out['sharpe_net']:>6.2f}  DSR {out['deflated_sharpe']:.2f}  {expr}")
        return json.dumps(out)

    runner = anthropic.Anthropic().beta.messages.tool_runner(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM,
        tools=[evaluate_signal],
        output_config={"effort": "high"},
        cache_control={"type": "ephemeral"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        max_iterations=max_trials * 2 + 5,
        messages=[{"role": "user", "content": f"You have {max_trials} trials. Trials already in the ledger: "
                   + json.dumps([{k: t[k] for k in ("id", "expr", "rebalance", "metrics")}
                                 for t in desk.ledger.trials])}],
    )
    final = runner.until_done()
    if final.stop_reason != "end_turn":
        print(f"Session ended early: {final.stop_reason}")
    print("\n".join(b.text for b in final.content if b.type == "text"))
