"""The simulated months must stay apart from the live record and add up."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "playbook"))
import history  # noqa: E402
import watch  # noqa: E402

DAILY = pd.read_csv(ROOT / "playbook/results/history_daily.csv", index_col="day", parse_dates=True)
TRADES = pd.read_csv(ROOT / "playbook/results/history_trades.csv", parse_dates=["entry_time", "exit_time"])


def test_published_curve_is_the_sum_of_its_trades():
    made = (TRADES.R * TRADES.risk_pct / 100 * watch.ACCOUNT).sum()
    assert DAILY.rules.iloc[-1] == pytest.approx(watch.ACCOUNT + made, abs=2)
    assert TRADES.entry_time.max() < history.LIVE_FROM and DAILY.index[-1] == history.LIVE_FROM.floor("D")


def test_open_trades_are_marked_to_market():
    days = pd.date_range("2026-01-01", periods=4)
    x = dict(coin="A", D=-1, entry=100.0, stop0=110.0, risk=1.0, R=1.5, t=days[1], exit=days[3])
    got = history.daily([x], {"A": pd.Series([100.0, 95, 105, 80], days)}, days)
    assert got.tolist() == [10_000, 10_050, 9_950, 10_150]


def test_any_start_begins_at_the_same_account():
    d = history.since(DAILY, history.SHOWN)
    before = DAILY[DAILY.index < history.SHOWN].iloc[-1]
    assert d.btc.iloc[-1] / watch.ACCOUNT == pytest.approx(DAILY.btc.iloc[-1] / before.btc)
    assert d.rules.iloc[-1] - watch.ACCOUNT == pytest.approx(DAILY.rules.iloc[-1] - before.rules)
