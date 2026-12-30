import numpy as np
import pandas as pd
import pytest

from gauntlet import dsl, research, stats


@pytest.fixture
def desk(tmp_path, panel):
    return research.Desk(research.Ledger(tmp_path / "ledger.jsonl"), panel)


def test_every_new_trial_counts_and_repeats_do_not(desk):
    desk.evaluate("ret", 16, "a", "t")
    desk.evaluate("-ret", 16, "b", "t")
    assert desk.evaluate("ret", 16, "a", "t")["id"] == 1
    assert len(desk.ledger.trials) == 2


def test_invalid_expressions_are_not_recorded(desk):
    with pytest.raises(dsl.DSLError):
        desk.evaluate("delay(close, -1)", 16, "peek", "t")
    assert desk.ledger.trials == []


def test_dropping_or_editing_a_trial_is_detected(desk):
    for e in ("ret", "-ret", "sign(ret)"):
        desk.evaluate(e, 16, "x", "t")
    path, lines = desk.ledger.path, desk.ledger.path.read_text().splitlines()
    path.write_text("\n".join([lines[0], lines[2]]) + "\n")
    with pytest.raises(research.ProtocolError):
        research.Ledger(path)
    path.write_text("\n".join([lines[0].replace('"x"', '"y"'), *lines[1:]]) + "\n")
    with pytest.raises(research.ProtocolError):
        research.Ledger(path)


def test_holdout_opens_once_and_closes_the_ledger(desk, monkeypatch):
    monkeypatch.setattr(research.data, "load", lambda include_holdout=False: desk.panel)
    monkeypatch.setattr(research.c, "HOLDOUT_START", "2024-02-01")
    desk.evaluate("ret", 16, "x", "t")
    desk.open_holdout()
    with pytest.raises(research.ProtocolError):
        desk.open_holdout()
    with pytest.raises(research.ProtocolError):
        desk.evaluate("-ret", 16, "x", "t")


def test_a_signal_ruined_by_costs_does_not_raise_the_hurdle_for_others(desk):
    desk.evaluate("sign(ret)", 96, "slow", "t")
    desk.evaluate("-sign(ret)", 96, "slow", "t")
    before = desk.standings()[0]["dsr"]
    fast = desk.evaluate("sign(delta(ret, 1))", 1, "fast", "t")
    assert fast["sharpe_net"] < -10
    after = next(r for r in desk.standings() if r["rebalance"] == 96)["dsr"]
    assert after > before / 4


def test_deflation_gets_harder_with_more_trials():
    rng = np.random.default_rng(0)
    daily = pd.Series(rng.normal(0.001, 0.01, 1000))
    scores = [stats.deflated_sharpe(daily, n, [0.0, 0.5]) for n in (1, 10, 1000)]
    assert scores[0] > scores[1] > scores[2]


def test_deflated_sharpe_is_calibrated_on_pure_noise():
    """Best of 20 skill-less strategies should rarely clear 0.95; the naive test clears it often."""
    rng, deflated, naive = np.random.default_rng(0), 0, 0
    for _ in range(300):
        x = rng.normal(0, 0.01, (750, 20))
        srs = [stats.sharpe(pd.Series(x[:, i])) for i in range(20)]
        best = pd.Series(x[:, int(np.argmax(srs))])
        deflated += stats.deflated_sharpe(best, 20, srs) > 0.95
        naive += stats.deflated_sharpe(best, 1, []) > 0.95
    assert deflated / 300 < 0.05 < 0.4 < naive / 300


def test_bootstrap_interval_contains_the_point_estimate():
    daily = pd.Series(np.random.default_rng(0).normal(0.0005, 0.01, 700))
    lo, hi = stats.bootstrap_ci(daily)
    assert lo < stats.sharpe(daily) < hi
