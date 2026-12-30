"""Command line: python -m gauntlet <command>"""
from __future__ import annotations

import argparse
import json


def main() -> None:
    p = argparse.ArgumentParser(prog="gauntlet")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data", help="download and verify market data")
    e = sub.add_parser("eval", help="score one signal on the development period (counts as a trial)")
    e.add_argument("expr")
    e.add_argument("--rebalance", type=int, default=16)
    e.add_argument("--why", required=True, help="the economic rationale, written before seeing the result")
    e.add_argument("--author", default="human")
    a = sub.add_parser("agent", help="let Claude run a research session")
    a.add_argument("--trials", type=int, default=20)
    sub.add_parser("standings", help="all trials, re-judged against the final trial count")
    sub.add_parser("open-holdout", help="one shot: score the finalists on unseen data and close the ledger")
    sub.add_parser("null", help="what does the best of many random formulas look like?")
    sub.add_parser("ml", help="walk-forward gradient boosting baseline")
    sub.add_parser("report", help="write charts and results/RESULTS.md")
    args = p.parse_args()

    if args.cmd == "data":
        from .data import build
        build()
    elif args.cmd == "agent":
        from .agent import run
        run(args.trials)
    elif args.cmd in ("null", "ml"):
        from . import baselines
        getattr(baselines, "random_null" if args.cmd == "null" else "ml_baseline")()
    elif args.cmd == "report":
        from .report import build as report
        report()
    else:
        from .dsl import DSLError
        from .research import Desk, ProtocolError
        try:
            desk = Desk()
            if args.cmd == "eval":
                print(json.dumps(desk.evaluate(args.expr, args.rebalance, args.why, args.author), indent=1))
            elif args.cmd == "open-holdout":
                print(json.dumps(desk.open_holdout(), indent=1))
            else:
                for r in desk.standings():
                    m = r["metrics"]
                    print(f"#{r['id']:<3} net {m['sharpe_net']:>6.2f}  before costs {m['sharpe_before_costs']:>6.2f}  "
                          f"DSR {r['dsr']:.2f}  {'PASS' if r['passed'] else 'fail'}  {r['expr']}")
        except (DSLError, ProtocolError) as err:
            raise SystemExit(f"error: {err}") from None


if __name__ == "__main__":
    main()
