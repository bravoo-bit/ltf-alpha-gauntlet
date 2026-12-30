import numpy as np

from gauntlet import backtest, dsl
from gauntlet.baselines import random_expr


def test_random_formulas_are_valid_and_not_buy_and_hold_in_disguise(panel):
    rng = np.random.default_rng(0)
    short = {"384": "48", "672": "64", "1344": "96", "2880": "128"}  # the test panel is short
    for _ in range(40):
        expr = random_expr(rng)
        dsl.parse(expr)
        for a, b in short.items():
            expr = expr.replace(f" {a})", f" {b})")
        pos = backtest.positions(dsl.evaluate(expr, panel), 32)
        assert abs(pos.to_numpy().mean()) < 0.5, expr
