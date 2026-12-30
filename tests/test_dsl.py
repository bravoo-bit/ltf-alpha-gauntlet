import pandas as pd
import pytest

from gauntlet import backtest, dsl

SERIES = "zscore(ret * volume, 20)"
CALLS = {n: f"{n}({', '.join([SERIES] * s + ['7'] * w)})" for n, (_, s, w) in dsl.FUNCS.items()}


@pytest.mark.parametrize("name", CALLS)
def test_no_operator_can_see_the_future(name, panel):
    """Deleting everything after bar t must not change the signal at or before bar t."""
    cut = 4000
    full = dsl.evaluate(CALLS[name], panel)
    truncated = dsl.evaluate(CALLS[name], {k: v.iloc[:cut] for k, v in panel.items()})
    pd.testing.assert_frame_equal(full.iloc[:cut], truncated, check_freq=False)
    assert truncated.notna().any().any()


@pytest.mark.parametrize("field", dsl.FIELDS)
def test_no_field_can_see_the_future(field, panel):
    full = dsl.evaluate(field, panel)
    truncated = dsl.evaluate(field, {k: v.iloc[:4000] for k, v in panel.items()})
    pd.testing.assert_frame_equal(full.iloc[:4000], truncated, check_freq=False)


@pytest.mark.parametrize("rebalance", [1, 4, 16, 32, 96])
def test_positions_do_not_depend_on_later_bars(rebalance, panel):
    sig = dsl.evaluate(SERIES, panel)
    a = backtest.positions(sig, rebalance).iloc[:3333]
    pd.testing.assert_frame_equal(a, backtest.positions(sig.iloc[:3333], rebalance), check_freq=False)


@pytest.mark.parametrize("bad", [
    "delay(close, -1)", "delay(close, 0)", "mean(close, 2.5)", "mean(close, 99999)", "mean(close, True)",
    "__import__('os')", "close.values", "open('x')", "eval(close)", "funding_event", "close[0]",
    "lambda: 1", "mean(close)", "close if ret else open", "close ** 9999", "'a'", "", "+".join(["ret"] * 500),
])
def test_rejects_anything_outside_the_language(bad):
    with pytest.raises(dsl.DSLError):
        dsl.parse(bad)
