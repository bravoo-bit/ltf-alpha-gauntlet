import numpy as np
import pandas as pd
import pytest

from gauntlet import backtest
from gauntlet import config as c


def flat(panel, value=0.0):
    return pd.DataFrame(value, panel["close"].index, panel["close"].columns)


def test_trades_at_next_open_and_earns_open_to_open(panel):
    sig = flat(panel)
    sig.iloc[100] = 1.0
    r = backtest.run(sig, panel, 1)
    o = panel["open"]
    np.testing.assert_allclose(r.gross.iloc[100], o.iloc[102] / o.iloc[101] - 1)
    assert r.gross.drop(r.gross.index[100]).abs().to_numpy().sum() == 0
    assert (r.turnover.iloc[[100, 101]] == 1).all().all()  # in and out


def test_costs_scale_with_turnover(panel):
    sig = flat(panel)
    sig.iloc[100:200] = -0.5
    r = backtest.run(sig, panel, 1)
    paid = (r.net(0) - r.net(10)).sum()
    np.testing.assert_allclose(paid, 1.0 * 10 / 1e4)


def test_funding_hits_the_position_held_into_the_settlement(panel):
    k = 320  # a settlement bar: whoever was in the market during bar k-1 pays
    assert (panel["funding_event"].iloc[k] != 0).all()
    sig = flat(panel)
    sig.iloc[k - 2] = 1.0  # decided at close of k-2, held from open of k-1 to open of k
    r = backtest.run(sig, panel, 1)
    np.testing.assert_allclose(r.funding.sum(), -panel["funding_event"].iloc[k])
    sig = flat(panel)
    sig.iloc[k - 1] = 1.0  # enters at the settlement itself: does not pay
    assert backtest.run(sig, panel, 1).funding.abs().to_numpy().sum() == 0


def test_position_is_capped_and_held_between_rebalances(panel):
    sig = flat(panel, 5.0)
    assert backtest.positions(sig, 1).to_numpy().max() == 1.0
    rng = np.random.default_rng(0)
    pos = backtest.positions(sig * 0 + rng.normal(size=sig.shape), 16)
    changed = pos.diff().abs().sum(axis=1).iloc[1:] > 0
    assert changed.sum() <= len(pos) // 16 + 1


def test_holdout_slice_keeps_only_later_rows(panel):
    r = backtest.run(flat(panel, 1.0), panel, 1).since("2024-02-01")
    assert r.net().index[0] == pd.Timestamp("2024-02-01")


def test_random_signal_loses_roughly_its_costs(panel):
    rng = np.random.default_rng(3)
    r = backtest.run(flat(panel) + rng.choice([-1.0, 1.0], panel["close"].shape), panel, 1)
    cost = float(r.turnover.mean(axis=1).sum()) * c.COST_BPS / 1e4
    assert r.daily().sum() == pytest.approx(-cost, rel=0.2)
