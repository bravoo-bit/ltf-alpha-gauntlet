"""The paper-trading watcher must never rewrite history: what it said at one moment has to hold later."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "playbook"))
import watch  # noqa: E402


def walk(days=420, seed=3):
    rng = np.random.default_rng(seed)
    n = days * 288
    c = 100 * np.exp(np.cumsum(rng.normal(0, .0016, n)))
    o = np.r_[100, c[:-1]]
    w = np.abs(rng.normal(0, .0008, (2, n)))
    return pd.DataFrame({"o": o, "h": np.maximum(o, c) * (1 + w[0]), "l": np.minimum(o, c) * (1 - w[1]), "c": c,
                         "v": 1.0, "f": 0.0}, index=pd.date_range("2025-01-01", periods=n, freq="5min"))


def test_past_signals_never_change():
    d = walk()
    full = {x["id"]: x for x in watch.scan("BTCUSDT", d)[0]}
    assert {x["setup"] for x in full.values()} == set(watch.NAMES)
    for cut in (90_001, 101_777, 115_203):
        part = watch.scan("BTCUSDT", d.iloc[:cut])[0]
        edge = d.index[cut - 3]
        assert {x["id"] for x in part} >= {k for k, x in full.items() if x["t"] < edge}
        for x in part:
            y = full[x["id"]]
            assert (x["entry"], x["stop0"], x["tps"], x["risk"]) == (y["entry"], y["stop0"], y["tps"], y["risk"])
            if x["exit"] is not None:
                assert (x["exit"], x["R"]) == (y["exit"], y["R"])


def test_journal_records_each_event_once(tmp_path, monkeypatch):
    d, sent = walk(), []
    monkeypatch.setattr(watch, "LIVE", tmp_path)
    monkeypatch.setattr(watch, "COINS", ("BTCUSDT",))
    monkeypatch.setattr(watch, "dvol", lambda *a: pd.Series([50.0]))
    monkeypatch.setattr(watch, "notify", lambda *a: sent.append(a))
    monkeypatch.setattr(watch, "update", lambda coin, now: d)
    monkeypatch.setattr(watch.hotspots, "liquidations", lambda *a: None)
    monkeypatch.setattr(watch.hotspots, "levels", lambda *a: {})
    (tmp_path / "state.json").write_text('{"start": "2025-10-01 00:00", "seen": {}, "closed": []}')
    _, _, first = watch.check()
    _, _, second = watch.check()
    assert first and not second
    assert len(sent) == len(first) == len((tmp_path / "diario.csv").read_text().splitlines()) - 1
    data = json.loads((tmp_path / "data.js").read_text().removeprefix("window.DATA=").rstrip(";"))
    assert data["equity"][0][1] == watch.ACCOUNT and data["coins"][0]["coin"] == "BTC"


def test_account_counts_only_trades_that_could_be_taken():
    x = dict(paper=True, risk=.5, late=False, R=2.0)
    trades = [x, {**x, "late": True}, {**x, "risk": 0.0}, {**x, "paper": False}]
    assert watch.equity(trades) == watch.ACCOUNT + 100


def test_hot_spots_are_grouped_by_side_and_level():
    got = watch.hotspots.group([(1, 500, 90.1), (2, 300, 89.9), (-1, 200, 110), (1, 900, 40), (1, 50, 0)], 100)
    assert got == {("long", 90.0): 800, ("short", 110.0): 200}
