"""The research desk: scores trials, records every one of them, applies the gates, opens the holdout once."""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from . import backtest, data, dsl, stats
from . import config as c


class ProtocolError(RuntimeError):
    """The request would break the research protocol."""


def _hash(record: dict) -> str:
    body = {k: v for k, v in record.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]


class Ledger:
    """Append-only log. Each line carries the hash of the previous one, so quietly dropping a
    failed trial breaks the chain. It deters self-deception; it is not a security feature."""

    def __init__(self, path: Path = c.LEDGER):
        self.path = Path(path)
        lines = self.path.read_text().splitlines() if self.path.exists() else []
        self.records = [json.loads(x) for x in lines if x]
        prev = "genesis"
        for r in self.records:
            if r["prev"] != prev or r["hash"] != _hash(r):
                raise ProtocolError(f"ledger was edited at record {r.get('id', r['type'])}")
            prev = r["hash"]

    def append(self, record: dict) -> dict:
        record = {**record, "prev": self.records[-1]["hash"] if self.records else "genesis"}
        record = json.loads(json.dumps(record))
        record["hash"] = _hash(record)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        self.records.append(record)
        return record

    @property
    def trials(self) -> list[dict]:
        return [r for r in self.records if r["type"] == "trial"]

    @property
    def holdout(self) -> dict | None:
        return next((r for r in self.records if r["type"] == "holdout"), None)


def summarize(res: backtest.Result) -> dict:
    daily, net = res.daily(), res.net()
    traded = float(res.turnover.mean(axis=1).sum())
    before_cost = float((res.gross + res.funding).mean(axis=1).sum())
    return {
        "sharpe_net": round(stats.sharpe(daily), 3),
        "sharpe_before_costs": round(stats.sharpe(res.daily(0.0)), 3),
        "sharpe_stressed_costs": round(stats.sharpe(res.daily(c.COST_BPS * c.STRESS_COST_MULT)), 3),
        "annual_return_net": round(float(daily.mean() * stats.DAYS), 4),
        "annual_vol": round(float(daily.std() * stats.DAYS**0.5), 4),
        "max_drawdown": round(stats.max_drawdown(daily), 4),
        "turnover_per_day": round(traded / max(len(daily), 1), 3),
        "breakeven_cost_bps": round(before_cost / traded * 1e4, 2) if traded else 0.0,
        "sharpe_by_year": {str(y): round(stats.sharpe(d), 2) for y, d in daily.groupby(daily.index.year)},
        "sharpe_by_symbol": {s: round(stats.sharpe(net[s].resample("1D").sum()), 2) for s in net},
    }


def gates(metrics: dict, dsr: float) -> dict[str, bool]:
    return {
        "deflated_sharpe": dsr >= c.MIN_DSR,
        "stable_across_years": sum(v > 0 for v in metrics["sharpe_by_year"].values()) >= c.MIN_POSITIVE_YEARS,
        "stable_across_symbols": sum(v > 0 for v in metrics["sharpe_by_symbol"].values()) >= c.MIN_POSITIVE_SYMBOLS,
        "survives_double_costs": metrics["sharpe_stressed_costs"] > 0,
    }


class Desk:
    def __init__(self, ledger: Ledger | None = None, panel: dict | None = None):
        self.ledger = ledger or Ledger()
        self.panel = panel if panel is not None else data.load()

    def _backtest(self, expr: str, rebalance: int, panel: dict) -> backtest.Result:
        return backtest.run(dsl.evaluate(expr, panel), panel, rebalance)

    def _dsr(self, daily: pd.Series) -> float:
        # Dispersion is measured before costs: costs shift a signal's Sharpe (to -35 for a fast one),
        # they say nothing about how far luck alone can spread the results.
        sharpes = [t["metrics"]["sharpe_before_costs"] for t in self.ledger.trials]
        return round(stats.deflated_sharpe(daily, len(sharpes), sharpes), 4)

    def evaluate(self, expr: str, rebalance: int, rationale: str, author: str) -> dict:
        """Score one hypothesis on the development period. Every new one counts as a trial."""
        if self.ledger.holdout:
            raise ProtocolError("the holdout has been opened; this ledger is closed to new trials")
        if rebalance not in c.REBALANCE_CHOICES:
            raise dsl.DSLError(f"rebalance must be one of {c.REBALANCE_CHOICES}")
        dsl.parse(expr)
        same = [t for t in self.ledger.trials if (t["expr"], t["rebalance"]) == (expr, rebalance)]
        res = self._backtest(expr, rebalance, self.panel)
        trial = same[0] if same else self.ledger.append({
            "type": "trial", "id": len(self.ledger.trials) + 1,
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "author": author, "expr": expr, "rebalance": rebalance, "rationale": rationale,
            "metrics": summarize(res),
        })
        dsr = self._dsr(res.daily())
        return {"id": trial["id"], "trials_so_far": len(self.ledger.trials), **trial["metrics"],
                "deflated_sharpe": dsr, "gates": gates(trial["metrics"], dsr)}

    def standings(self) -> list[dict]:
        """All trials re-judged against the final trial count, best first."""
        rows = []
        for t in self.ledger.trials:
            dsr = self._dsr(self._backtest(t["expr"], t["rebalance"], self.panel).daily())
            g = gates(t["metrics"], dsr)
            rows.append({**t, "dsr": dsr, "gates": g, "passed": all(g.values())})
        return sorted(rows, key=lambda r: r["metrics"]["sharpe_net"], reverse=True)

    def open_holdout(self) -> dict:
        """One shot. The finalists are the best development trials, whether or not they passed."""
        if self.ledger.holdout:
            raise ProtocolError("the holdout was already opened")
        finalists = self.standings()[:c.MAX_FINALISTS]
        full, out = data.load(include_holdout=True), []
        for f in finalists:
            res = self._backtest(f["expr"], f["rebalance"], full).since(c.HOLDOUT_START)
            lo, hi = stats.bootstrap_ci(res.daily())
            out.append({"id": f["id"], "dsr": f["dsr"], "gates": f["gates"], "metrics": summarize(res),
                        "sharpe_ci95": [round(lo, 2), round(hi, 2)], "survives": f["passed"] and lo > 0})
        return self.ledger.append({"type": "holdout", "at": datetime.now(UTC).isoformat(timespec="seconds"),
                                   "finalists": out})
