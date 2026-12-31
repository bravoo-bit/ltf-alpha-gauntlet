"""The bot against a small fake exchange: never a position without a stop, nor one it does not know."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "playbook"))
import bot as B  # noqa: E402

NOW = pd.Timestamp("2027-01-10 12:10")


class Fake:
    """Nets positions per coin and fires stops, as Hyperliquid does."""

    def __init__(self):
        self.px, self.cash, self.n = {"BTC": 50_000.0, "ETH": 2_000.0}, 10_000.0, 0
        self.pos, self.book, self.done = {}, {}, {}
        self.refuse_stop = self.lose_reply = False

    lot = staticmethod(lambda coin, size: int(size * 1e4 + 1e-6) / 1e4)
    price = staticmethod(lambda coin, px: round(px, 1))

    def trade(self, coin, q, px):
        self.cash -= q * px
        self.pos[coin] = round(self.pos.get(coin, 0) + q, 6)

    def equity(self):
        return self.cash + sum(q * self.px[c] for c, q in self.pos.items())

    def positions(self):
        return {c: q for c, q in self.pos.items() if q}

    def mid(self, coin):
        return self.px[coin]

    def orders(self):
        return {k: v[0] for k, v in self.book.items()}

    def filled(self, oid):
        return self.done.get(oid, (0.0, 0.0))

    def market(self, coin, buy, size, reduce=False):
        self.trade(coin, size if buy else -size, self.px[coin])
        if self.lose_reply:
            raise ConnectionError("no reply")
        return size, self.px[coin]

    def stop(self, coin, buy, size, px):
        if self.refuse_stop:
            raise B.Rejected("no margin")
        self.n += 1
        self.book[self.n] = (coin, size if buy else -size, px)
        return self.n

    def cancel(self, coin, oid):
        self.book.pop(oid, None)

    def move(self, coin, px, report=True):
        self.px[coin] = px
        for oid, (c, q, at) in list(self.book.items()):
            if c == coin and (px >= at if q > 0 else px <= at):
                del self.book[oid]
                self.trade(c, q, at)
                if report:
                    self.done[oid] = (abs(q), at)


def signal(setup="break20", coin="BTCUSDT", D=1, stop=48_000.0, tps=(), **k):
    x = dict(id=f"{setup}|{coin}|{D}", setup=setup, coin=coin, t=NOW - pd.Timedelta("10min"), D=D, entry=50_000.0,
             stop0=stop, stop=stop, tps=list(tps), exit=None, half=False, risk=1.0, paper=True, late=False)
    return {**x, **k}


@pytest.fixture
def kit(tmp_path):
    ex, said = Fake(), []
    return ex, B.Bot(ex, tmp_path, lambda *a: said.append(a), lambda coin: ex.px[coin], wait=0), said


def protected(ex, bot):
    """Every open leg has one resting stop of its own size, and nothing else rests."""
    legs = bot.open()
    assert len(ex.book) == len(legs)
    for x in legs:
        assert ex.book[x["oid"]] == (x["coin"], -x["D"] * x["size"], x["stop"])
    for c in B.COINS:
        assert ex.pos.get(c, 0) == pytest.approx(sum(x["D"] * x["size"] for x in legs if x["coin"] == c))


def test_risks_the_planned_share_and_enters_once(kit):
    ex, bot, _ = kit
    for _ in range(3):
        bot.step([signal()], NOW)
        protected(ex, bot)
    assert ex.pos["BTC"] == .05                         # 1% of 10,000 over a 2,000 stop
    ex.move("BTC", 48_000)
    assert ex.equity() == pytest.approx(9_900)
    bot.step([signal()], NOW)
    assert not bot.open() and not ex.positions() and not ex.book


@pytest.mark.parametrize("k", [dict(late=True), dict(paper=False), dict(risk=0.0), dict(exit=NOW), dict(half=True),
                               dict(t=NOW - pd.Timedelta("2h")), dict(stop=49_500.0, stop0=48_000.0), dict(risk=.001)])
def test_leaves_signals_it_should_not_take(kit, k):
    ex, bot, _ = kit
    bot.step([signal(**k)], NOW)
    assert not ex.positions() and not ex.book


def test_stop_follows_the_price_and_never_steps_back(kit):
    ex, bot, _ = kit
    for stop, want in ((48_000, 48_000), (49_000, 49_000), (48_500, 49_000)):
        bot.step([signal(stop=float(stop), stop0=48_000.0)], NOW)
        protected(ex, bot)
        assert bot.open()[0]["stop"] == want


def test_half_then_breakeven_then_exit(kit):
    ex, bot, _ = kit
    x = signal("po3", tps=(52_000.0, 54_000.0), risk=.5)
    bot.step([x], NOW)
    ex.move("BTC", 52_100)
    bot.step([{**x, "half": True, "stop": 50_000.0}], NOW)
    protected(ex, bot)
    assert bot.open()[0]["size"] == bot.open()[0]["first"] / 2 and bot.open()[0]["stop"] == 50_000
    bot.step([{**x, "half": True, "exit": NOW}], NOW)
    assert not ex.positions() and not ex.book


@pytest.mark.parametrize("report", [True, False])
def test_opposite_legs_share_one_position(kit, report):
    ex, bot, _ = kit
    a, b = signal(), signal("line_trail", D=-1, stop=51_000.0, risk=.25)
    bot.step([a, b], NOW)
    protected(ex, bot)
    ex.move("BTC", 51_200, report)                      # the short's stop fires, the long stays
    bot.step([a, b], NOW)
    protected(ex, bot)
    assert [x["D"] for x in bot.open()] == [1]


def test_no_stop_no_position(kit):
    ex, bot, said = kit
    ex.refuse_stop = True
    bot.step([signal()], NOW)
    assert not ex.positions() and any("stop rechazado" in a for a, _ in said)


def test_a_lost_reply_ends_flat_and_stopped(kit):
    ex, bot, _ = kit
    ex.lose_reply = True
    with pytest.raises(ConnectionError):
        bot.step([signal()], NOW)
    assert ex.positions()                               # bought, and the bot never heard
    ex.lose_reply = False
    bot.step([signal()], NOW)
    assert not ex.positions() and not ex.book and bot.halt.exists()
    bot.step([signal("po3", tps=(52_000.0, 54_000.0))], NOW)
    assert not ex.positions()                           # stays out until a person says so


def test_daily_loss_closes_everything(kit):
    ex, bot, _ = kit
    bot.step([signal()], NOW)
    ex.cash -= 450
    bot.step([signal()], NOW)
    assert not ex.positions() and not ex.book and "4%" in bot.halt.read_text()


def test_stray_orders_are_cancelled(kit):
    ex, bot, _ = kit
    ex.stop("ETH", True, 1, 2_500)
    bot.step([], NOW)
    assert not ex.book


def test_only_the_test_network():
    source = Path(B.__file__).read_text()
    assert B.URL == "https://api.hyperliquid-testnet.xyz"
    assert "MAINNET" not in source and "api.hyperliquid.xyz" not in source


def test_state_survives_a_restart(kit, tmp_path):
    ex, bot, _ = kit
    bot.step([signal()], NOW)
    again = B.Bot(ex, tmp_path, lambda *a: None, lambda coin: ex.px[coin], wait=0)
    again.step([signal(stop=49_000.0, stop0=48_000.0)], NOW)
    protected(ex, again)
    assert json.loads((tmp_path / "bot_state.json").read_text())["equity"] == ex.equity()
