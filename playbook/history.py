"""What the watcher's rules would have done before it went live, day by day, next to holding BTC or ETH.

It is a simulation and always labelled as one: the rules were chosen on 30 December 2026, with part of this period
already seen. It stops the minute the live test starts, so the two records never mix. Same account as the watcher:
10,000 fictitious dollars, a fixed risk per trade, nothing reinvested, fees and funding included.

python playbook/history.py          write playbook/results/history_*.csv and docs/history.png
"""
import numpy as np
import pandas as pd
import watch
from study import COINS, ROOT

LIVE_FROM = pd.Timestamp("2026-12-30 11:20")   # first check of the watcher
FIRST = pd.Timestamp("2025-01-01")
SHOWN = pd.Timestamp("2026-03-01")             # the ten months on the chart; the files hold everything since FIRST
OUT = ROOT / "playbook/results"


def bars(coin):
    """The watcher's own bars, preceded by 2024 so that the yearly volatility rank exists from the first day."""
    old = pd.read_parquet(ROOT / "data/final5.parquet")
    old = old[(old.s == coin) & (old.index < FIRST)].drop(columns="s").assign(f=0.0)
    return pd.concat([old, pd.read_parquet(watch.LIVE / f"{coin}.parquet")[FIRST:]])[:LIVE_FROM - pd.Timedelta("5min")]


def daily(trades, closes, days):
    """Account value at the end of each day, with open trades marked to market."""
    pnl = pd.Series(0.0, index=days)
    for x in trades:
        dollars = watch.ACCOUNT * x["risk"] / 100
        last = (x["exit"] or days[-1]).floor("D")
        moved = closes[x["coin"]][x["t"].floor("D"):last] - x["entry"]
        path = x["D"] * moved / abs(x["entry"] - x["stop0"]) * dollars
        path.iloc[-1] = x["R"] * dollars       # settle at the simulated net result
        pnl += path.reindex(days).ffill().fillna(0)
    return watch.ACCOUNT + pnl


def monthly(d):
    """Dollars made each month on 10,000, for the rules and for holding each coin."""
    m = d.resample("ME").last()
    return m.sub(m.shift(1).fillna(watch.ACCOUNT)).round(0).astype(int)


def since(d, start):
    """Restart every column at 10,000 on a given day."""
    before = d[d.index < start].iloc[-1] if (d.index < start).any() else pd.Series(watch.ACCOUNT, d.columns)
    x = d[start:]
    hold = ["btc", "eth"]
    return pd.concat([(x.rules - before.rules + watch.ACCOUNT).to_frame("rules"),
                      x[hold] / before[hold] * watch.ACCOUNT], axis=1)


def summary(d):
    v = pd.concat([pd.Series({c: float(watch.ACCOUNT) for c in d}).to_frame().T, d], ignore_index=True)
    return pd.DataFrame({"result %": 100 * (v.iloc[-1] / watch.ACCOUNT - 1),
                         "worst fall %": 100 * (v / v.cummax() - 1).min()}).round(1)


def interval(trades):
    """95% range of the total if the same trades came in another draw. It ignores that the rules were picked."""
    p = np.array([x["R"] * x["risk"] for x in trades])
    b = p[np.random.default_rng(0).integers(0, len(p), (10_000, len(p)))].sum(1)
    return np.quantile(b, [.025, .975]).round(1)


def build():
    trades, closes = [], {}
    for coin in COINS:
        d = bars(coin)
        closes[coin] = d.c.resample("1D").last()
        trades += [x for x in watch.scan(coin, d)[0] if x["t"] >= FIRST and x["risk"]]
    days = pd.date_range(FIRST, LIVE_FROM.floor("D"))
    out = pd.DataFrame({"rules": daily(trades, closes, days)})
    for name, coin in (("btc", "BTCUSDT"), ("eth", "ETHUSDT")):
        c = closes[coin]
        out[name] = (c / c[:FIRST - pd.Timedelta("1D")].iloc[-1] * watch.ACCOUNT)[days]
    return sorted(trades, key=lambda x: x["t"]), out


def draw(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = since(d, SHOWN)
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 6.6), height_ratios=[2.2, 1], constrained_layout=True)
    for c, name, color, w in (("eth", "Holding ETH", "#9a9a9a", 1.4), ("btc", "Holding BTC", "#f47230", 1.6),
                              ("rules", "The rules (simulated)", "#257de0", 2.4)):
        a.plot(x.index, x[c], color=color, lw=w)
        a.annotate(f"{name}\n{x[c].iloc[-1] / watch.ACCOUNT - 1:+.0%}", (x.index[-1], x[c].iloc[-1]), xytext=(8, 0),
                   textcoords="offset points", va="center", fontsize=9)
    a.axhline(watch.ACCOUNT, color="#cccccc", lw=1, zorder=0)
    a.set_title("SIMULATION, 1 March to 30 December 2026: 10,000 fictitious dollars", loc="left", fontsize=11)
    a.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    m = monthly(d)[SHOWN:]
    at = np.arange(len(m))
    b.bar(at - .2, m.rules / 100, .38, color="#257de0", label="The rules (simulated)")
    b.bar(at + .2, (x.btc.resample("ME").last().pct_change().fillna(x.btc.resample("ME").last().iloc[0]
                                                                  / watch.ACCOUNT - 1) * 100), .38, color="#f47230",
          label="BTC")
    b.axhline(0, color="#888888", lw=.8)
    b.set_xticks(at, [f"{t:%b}" for t in m.index])
    b.set_title("Month by month, %", loc="left", fontsize=10)
    b.legend(frameon=False, fontsize=8, ncols=2)
    for z in (a, b):
        z.spines[["top", "right"]].set_visible(False)
    a.set_xlim(x.index[0], x.index[-1] + pd.Timedelta("48D"))
    a.set_xticks(m.index.to_period("M").start_time, [f"{t:%b}" for t in m.index])
    fig.savefig(ROOT / "docs/history.png", dpi=150)


if __name__ == "__main__":
    trades, d = build()
    d.round(2).to_csv(OUT / "history_daily.csv", index_label="day")
    pd.DataFrame([{"entry_time": x["t"], "exit_time": x["exit"], "coin": x["coin"][:3], "setup": x["setup"],
                   "side": "long" if x["D"] > 0 else "short", "entry": round(x["entry"], 2),
                   "stop": round(x["stop0"], 2), "risk_pct": x["risk"], "R": round(x["R"], 3)}
                  for x in trades]).to_csv(OUT / "history_trades.csv", index=False)
    draw(d)
    for start in (SHOWN, FIRST):
        t = [x for x in trades if x["t"] >= start]
        print(f"\nsince {start:%Y-%m-%d}: {len(t)} trades, {np.mean([x['R'] > 0 for x in t]):.0%} winners, "
              f"95% range of the total {interval(t)}\n{summary(since(d, start)).to_string()}")
        for s in watch.NAMES:
            r = np.array([[x["R"], x["R"] * x["risk"]] for x in t if x["setup"] == s])
            print(f"  {s:11} {len(r):3} trades {r[:, 0].mean():+.2f} R  {r[:, 1].sum():+.1f} %")
    print(monthly(d)[SHOWN:].rules.to_string())
