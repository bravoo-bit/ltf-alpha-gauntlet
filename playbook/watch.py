"""Paper-trading watcher for BTC and ETH: same signal code as the study, public market data, no account, no orders
unless --bot is given, and then only on Hyperliquid's test network (bot.py).

python playbook/watch.py          one check
python playbook/watch.py --loop   check every 5 minutes, with macOS notifications; opens playbook/panel.html
python playbook/watch.py --loop --bot
"""
# ruff: noqa: E501
import csv
import fcntl
import json
import subprocess
import sys
import time
import urllib.request

import hotspots
import numpy as np
import pandas as pd
from context import bias, entries, lines
from po3 import setups
from study import COINS, ROOT, Market
from volatility import dvol, realised

LIVE = ROOT / "playbook/live"
API = "https://fapi.binance.com/fapi/v1"
ACCOUNT = 10_000                   # fictitious dollars
WILD = 2 / 3                       # volatility rank above which trend setups are skipped
LATE = pd.Timedelta("60min")       # a signal seen later than this was not tradable
HISTORY = pd.Timestamp("2025-01-01")
NAMES = {"break20": "Ruptura de 20 días", "po3": "PO3 en 4 h", "line_trail": "Rotura de directriz"}


def api(path):
    for attempt in range(3):
        try:
            return json.load(urllib.request.urlopen(f"{API}/{path}", timeout=20))
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2)


def ms(t):
    return int(t.timestamp() * 1000)


def update(coin, now):
    """Closed 5-minute bars and funding since HISTORY, cached on disk."""
    f = LIVE / f"{coin}.parquet"
    if f.exists():
        d = pd.read_parquet(f)
    else:
        x = pd.read_parquet(ROOT / "data/final5.parquet")
        d = x[(x.s == coin) & (x.index >= HISTORY)].drop(columns="s").assign(f=0.0)
        t = HISTORY
        while True:
            r = api(f"fundingRate?symbol={coin}&startTime={ms(t)}&limit=1000")
            for q in r:
                k = pd.Timestamp(q["fundingTime"], unit="ms").floor("5min")
                if k in d.index:
                    d.loc[k, "f"] = float(q["fundingRate"])
            if len(r) < 1000:
                break
            t = pd.Timestamp(r[-1]["fundingTime"] + 1, unit="ms")
    first = d.index[-1] + pd.Timedelta("5min")
    t, new = first, []
    while t + pd.Timedelta("5min") <= now:
        r = api(f"klines?symbol={coin}&interval=5m&startTime={ms(t)}&limit=1500")
        r = [q for q in r if q[0] + 300_000 <= ms(now)]
        if not r:
            break
        new += [[pd.Timestamp(q[0], unit="ms"), *map(float, q[1:6])] for q in r]
        t = new[-1][0] + pd.Timedelta("5min")
    if new:
        n = pd.DataFrame(new, columns=["t", *"ohlcv"]).set_index("t").assign(f=0.0)
        d = pd.concat([d, n])
        d = d[~d.index.duplicated()].asfreq("5min")
        d["c"] = d.c.ffill()
        for k in "ohl":
            d[k] = d[k].fillna(d.c)
        d = d.fillna({"v": 0.0, "f": 0.0})
    # funding is published after the bar closes, so the last two days are always refreshed
    since = min(first, now - pd.Timedelta("2D"))
    for q in api(f"fundingRate?symbol={coin}&startTime={ms(since)}&limit=1000"):
        k = pd.Timestamp(q["fundingTime"], unit="ms").floor("5min")
        if k in d.index:
            d.loc[k, "f"] = float(q["fundingRate"])
    d.index.name = None
    d.to_parquet(f)
    return d


def risk_pct(setup, D, slow, vol):
    """Share of the account at risk, in %. Zero means: signal recorded, not traded."""
    if setup == "po3":
        return .5
    if vol > WILD:
        return 0.0
    if setup == "line_trail":
        return .25
    return 1.0 if slow == D else .5


def scan(coin, d):
    """Every trade the three setups take on this history, with its current state."""
    m, n = Market(d), len(d) - 1
    slow, fast = bias(m, "slow"), bias(m, "fast")
    rv, rank = realised(d.c)
    vol = rank.shift(1).reindex(d.index).ffill().to_numpy()
    out = []
    for setup in NAMES:
        free = 0
        for i, D, st, tps, kw in entries(m, d, setup):
            if i < free or (setup == "line_trail" and fast[i] != D):
                continue
            r = m.trade(i, D, st, tps, **kw)
            if r is None:
                continue
            free, e = r[0] + 1, m.O[i]
            is_open = r[0] == n and i + kw["tmax"] > n
            stop, half = st, False
            if kw.get("trail"):
                t = m.trail[D][i:n + 1]
                stop = np.nanmax([st, np.nanmax(t)]) if D > 0 else np.nanmin([st, np.nanmin(t)])
            elif len(tps) == 2:
                z = slice(i, r[0])
                half = bool((m.H[z] >= tps[0]).any() if D > 0 else (m.L[z] <= tps[0]).any())
                stop = e if half else st
            v = vol[i] if vol[i] == vol[i] else .5
            out.append(dict(id=f"{setup}|{coin}|{d.index[i]:%Y-%m-%d %H:%M}", setup=setup, coin=coin, t=d.index[i], D=D,
                            entry=e, stop0=st, tps=list(tps), exit=None if is_open else d.index[r[0]], R=float(r[1]),
                            stop=float(stop), half=half, risk=risk_pct(setup, D, slow[i], v), vol=float(v)))
    live, phase = {}, {}
    for _ in lines(m.b, live):
        pass
    whole = d.iloc[:len(d) // 48 * 48]
    for _ in setups(whole, 48, phase):
        pass
    b = m.b.iloc[:-1] if len(d) % 48 else m.b
    ema, sma = m.b.c.ewm(span=200, min_periods=200).mean(), m.b.c.rolling(1200).mean()
    tail = m.b.iloc[-540:]
    daily = rank.resample("1D").last().iloc[-365:]
    info = dict(coin=coin[:3], price=float(d.c.iloc[-1]), at=ms(d.index[-1] + pd.Timedelta("5min")),
                change=float(d.c.iloc[-1] / d.c.iloc[-289] - 1), funding=float(d.f[d.f != 0].iloc[-1]) if (d.f != 0).any() else 0.0,
                hi=float(b.h.iloc[-120:].max()), lo=float(b.l.iloc[-120:].min()), slow=int(slow[-1]), fast=int(fast[-1]),
                rank=float(rank.iloc[-1]), rv=float(rv.iloc[-1]), po3=phase, line=live.get(int(fast[-1])),
                candles=[[ms(t), *map(float, r)] for t, r in zip(tail.index, tail[list("ohlc")].to_numpy(), strict=True)],
                sma=[clean(v) for v in sma.iloc[-540:]], ema=[clean(v) for v in ema.iloc[-540:]],
                vol=[[ms(t), clean(v, 3)] for t, v in daily.items()])
    return out, info


def clean(v, n=2):
    return None if v != v else round(float(v), n)


def num(x):
    s = f"{x:,.0f}" if abs(x) >= 100 else f"{x:,.2f}"
    return s.translate(str.maketrans(",.", ".,"))


def plan(x):
    size = ACCOUNT * x["risk"] / 100 / (abs(x["entry"] - x["stop0"]) / x["entry"])
    exits = "TP " + " y ".join(num(t) for t in x["tps"]) if x["tps"] else "stop dinámico"
    return (f"Entrada {num(x['entry'])} · Stop {num(x['stop0'])} · {exits} · "
            + (f"Riesgo {num(ACCOUNT * x['risk'] / 100)} $ (posición {num(size)} $)" if x["risk"] else
               "NO OPERAR: volatilidad alta"))


def notify(title, text):
    script = "on run a\ndisplay notification (item 2 of a) with title (item 1 of a) sound name \"Glass\"\nend run"
    subprocess.run(["osascript", "-e", script, title, text], check=False, capture_output=True, timeout=15)


def save(path, state):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1, default=float))
    tmp.replace(path)


def check(quiet=False, bot=None):
    LIVE.mkdir(exist_ok=True)
    now = pd.Timestamp.now("UTC").tz_localize(None)
    f = LIVE / "state.json"
    state = json.loads(f.read_text()) if f.exists() else {"start": f"{now:%Y-%m-%d %H:%M}", "seen": {}, "closed": []}
    start = pd.Timestamp(state["start"])
    trades, infos, log = [], [], []
    for coin in COINS:
        t, info = scan(coin, update(coin, now))
        try:
            info["dvol"] = float(dvol(coin[:3], f"{now - pd.Timedelta('5D'):%Y-%m-%d}").iloc[-1])
        except Exception:  # context only: never stops the signals
            info["dvol"] = None
        trades += t
        infos.append(info)
    for x in trades:
        x["paper"] = x["t"] >= start
        if not x["paper"]:
            continue
        side = "LONG" if x["D"] > 0 else "SHORT"
        title = f"{x['coin'][:3]} {side} · {NAMES[x['setup']]}"
        if x["id"] not in state["seen"]:
            state["seen"][x["id"]] = f"{now:%Y-%m-%d %H:%M}"
            late = now - x["t"] > LATE
            log.append([f"{now:%Y-%m-%d %H:%M}", "tarde" if late else "entrada", x["id"], x["D"], x["entry"], x["stop0"],
                        *(x["tps"] + ["", ""])[:2], x["risk"], ""])
            if not quiet:
                notify(("(tarde) " if late else "") + title, plan(x))
        if x["exit"] is not None and x["id"] not in state["closed"]:
            state["closed"].append(x["id"])
            log.append([f"{now:%Y-%m-%d %H:%M}", "salida", x["id"], x["D"], x["entry"], x["stop0"], "", "", x["risk"],
                        round(x["R"], 3)])
            if not quiet:
                notify(f"Cerrada: {title}", f"Resultado {x['R']:+.2f}R".replace(".", ","))
        x["late"] = pd.Timestamp(state["seen"][x["id"]]) - x["t"] > LATE
    j = LIVE / "diario.csv"
    new = not j.exists()
    with j.open("a", newline="") as h:
        w = csv.writer(h)
        if new:
            w.writerow("visto_utc evento id direccion entrada stop tp1 tp2 riesgo_pct resultado_R".split())
        w.writerows(log)
    eq = LIVE / "cuenta.csv"
    if not eq.exists():
        eq.write_text(f"t,value\n{state['start']},{ACCOUNT}\n")
    if state.get("hour") != f"{now:%Y-%m-%d %H}" or log:
        with eq.open("a") as h:
            h.write(f"{now:%Y-%m-%d %H:%M},{equity(trades):.2f}\n")
    save(f, state)
    publish(trades, infos, state, now)
    if bot:
        try:
            bot.step(trades, now)
        except Exception as err:                      # its stops rest on the exchange, so the next check can wait
            print("bot:", repr(err), flush=True)
            if not quiet:
                notify("Bot: la revisión ha fallado", f"Lo reintenta en 5 minutos. {err!r}"[:200])
    try:                                              # slow and optional, so it goes after the signals are out
        hotspots.liquidations(LIVE, state.setdefault("okx", {}))
        if state.get("hour") != f"{now:%Y-%m-%d %H}":
            state["hot"] = hotspots.levels(LIVE, {a["coin"]: a["price"] for a in infos}, now)
    except Exception as err:
        print("puntos calientes no disponibles:", repr(err), flush=True)
    state["hour"] = f"{now:%Y-%m-%d %H}"
    save(f, state)
    publish(trades, infos, state, now)
    return trades, infos, log


def equity(trades):
    """Fictitious account: only signals seen in time and with risk assigned."""
    took = [x for x in trades if x["paper"] and x["risk"] and not x["late"]]
    dollars = [x["R"] * x["risk"] / 100 * ACCOUNT for x in took]
    return ACCOUNT + sum(dollars)


def history():
    """The simulated months before the live test, frozen in the repository by history.py."""
    d = pd.read_csv(ROOT / "playbook/results/history_daily.csv", parse_dates=["day"])
    t = pd.read_csv(ROOT / "playbook/results/history_trades.csv", parse_dates=["entry_time"])
    return dict(days=[[ms(a), *r] for a, r in zip(d.day, d[["rules", "btc", "eth"]].to_numpy().tolist(), strict=True)],
                trades=[[ms(a), *r] for a, r in zip(t.entry_time, t[["R", "setup", "risk_pct"]].to_numpy().tolist(),
                                                    strict=True)])


def testnet():
    f = LIVE / "bot_state.json"
    if not f.exists():
        return None
    s, halt = json.loads(f.read_text()), LIVE / "STOP"
    return dict(base=s["base"], equity=s.get("equity"), at=s.get("at"), halt=halt.read_text() if halt.exists() else None,
                legs=list(s["legs"].values())[-15:][::-1])


def publish(trades, infos, state, now):
    """Everything playbook/panel.html needs, as a script so that it opens without a server."""
    keep = [x for x in trades if x["paper"] or x["exit"] is None]
    rows = [{**{k: x[k] for k in ("setup", "D", "entry", "stop0", "stop", "tps", "half", "risk", "R", "paper")},
             "coin": x["coin"][:3], "t": ms(x["t"]), "exit": None if x["exit"] is None else ms(x["exit"]),
             "late": x.get("late", False)} for x in sorted(keep, key=lambda x: x["t"], reverse=True)]
    ref = pd.read_csv(ROOT / "playbook/results/reference.csv")
    eq = pd.read_csv(LIVE / "cuenta.csv", parse_dates=["t"])
    cut = ms(now) - 86_400_000
    liq = {c: {"long": 0, "short": 0} for c in ("BTC", "ETH")}
    if (LIVE / "liquidaciones_okx.csv").exists():
        q = pd.read_csv(LIVE / "liquidaciones_okx.csv", names=["ts", "coin", "side", "px", "usd"])
        for (c, side), v in q[q.ts > cut].groupby(["coin", "side"]).usd.sum().items():
            liq[c][side] = int(v)
    data = dict(at=min(a["at"] for a in infos), start=ms(pd.Timestamp(state["start"])), account=ACCOUNT, wild=WILD,
                coins=infos, trades=rows, hot=state.get("hot", {}), liq=liq,
                equity=[[ms(t), v] for t, v in zip(eq.t, eq.value, strict=True)],
                reference=ref.to_numpy().tolist(), history=history(), bot=testnet())
    tmp = LIVE / "data.tmp"
    tmp.write_text("window.DATA=" + json.dumps(data, default=float, allow_nan=False) + ";")
    tmp.replace(LIVE / "data.js")


if __name__ == "__main__":
    loop = "--loop" in sys.argv
    LIVE.mkdir(exist_ok=True)
    lock = (LIVE / "lock").open("w")
    if loop:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print("El vigilante ya estaba en marcha en otra ventana. Abro el panel. Para cambiar de modo, cierra antes esa ventana.")
            subprocess.run(["open", str(ROOT / "playbook/panel.html")], check=False)
            sys.exit()
    robot = None
    if "--bot" in sys.argv:
        import bot
        robot = bot.connect()
        with robot.state():
            print("Bot conectado a la red de PRUEBAS de Hyperliquid, con dinero ficticio.", flush=True)
    opened = False
    while True:
        try:
            t, info, new = check(bot=robot)
            print(f"{pd.Timestamp.now():%d/%m %H:%M} " + " | ".join(f"{a['coin']} {num(a['price'])}" for a in info), flush=True)
            for r in new:
                print("  ", r[1], r[2], flush=True)
        except Exception as err:  # keep watching through network cuts; the panel shows when data is old
            if not loop:
                raise
            print(f"{pd.Timestamp.now():%d/%m %H:%M} sin datos, reintento en 5 min: {err!r}", flush=True)
        if not loop:
            break
        if not opened:
            opened = True
            subprocess.run(["open", str(ROOT / "playbook/panel.html")], check=False)
        time.sleep(300)
