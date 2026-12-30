"""Discretionary-style setups (ranges, sweeps/PO3, golden pocket, breakouts) on BTC and ETH, with stop and targets.

Protocol, written before the first run:
  design  2021-2024 futures (already explored)   exam 1  2017-2020 spot (never looked at)
  exam 2  2025-2026 futures, opened once, only for setups that pass design AND exam 1
  pass =  mean R > 0 and p(random) < 0.10, where random = same coin, year, direction, stop %, targets and exit rule,
          entered at a random time.
Costs: 6 bps per market fill, 2 bps per limit fill, actual funding (none before 2021). Inside a bar the stop goes first.
Usage: python playbook/study.py design early | python playbook/study.py final setup_a,setup_b
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
COINS = ("BTCUSDT", "ETHUSDT")
N, Q, DRAWS = 48, 3, 300
SETUPS = ["sweep_mid", "sweep_2tp", "sweep_2tp_rr3", "sweep_2tp_trend", "sweep_2tp_golden", "sweep_2tp_impulse",
          "golden_pullback", "break20_2R", "break20_long_2R", "break20_long_trail", "break20_trail",
          "range_break_trend", "cascade_long"]


def load(period):
    if period == "early":
        x = pd.read_parquet(ROOT / "data/early.parquet")
        out = {}
        for s in COINS:
            d = x[x.s == s].drop(columns="s")
            d = d[~d.index.duplicated()].asfreq("15min")
            d["c"] = d.c.ffill()
            for k in "ohl":
                d[k] = d[k].fillna(d.c)
            out[s] = d.assign(v=d.v.fillna(0), f=0.0)
        return out, pd.Timestamp("2017-01-01")
    from gauntlet import data
    p = data.load(include_holdout=period == "final")
    k = dict(zip(("open", "high", "low", "close", "volume", "funding_event"), "ohlcvf", strict=True))
    out = {s: pd.DataFrame({b: p[a][s] for a, b in k.items()}) for s in COINS}
    return out, pd.Timestamp("2025-01-01" if period == "final" else "2021-01-01")


class Market:
    TAKER, MAKER = 6, 2  # bps per fill

    def __init__(self, d):
        self.idx = d.index
        self.O, self.H, self.L, self.C = (d[k].to_numpy() for k in "ohlc")
        self.cf = np.r_[0, d.f.cumsum().to_numpy()]
        b = d.resample("4h").agg({"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum"})
        lo = b.l.rolling(60).min().shift(1).reindex(d.index).ffill().to_numpy()
        hi = b.h.rolling(60).max().shift(1).reindex(d.index).ffill().to_numpy()
        self.trail = {1: lo, -1: hi}  # 10-day low/high of completed 4h bars
        self.b = b

    def trade(self, i, D, stop, tps=(), tmax=768, be=False, trail=False, limit=None):
        """Enter at the open of 15m bar i (or at a limit filled inside it). Returns (exit bar, R net of everything)."""
        e = self.O[i] if limit is None else limit
        risk = D * (e - stop)
        if not risk > 0 or any(D * (t - e) <= 0 for t in tps) or (len(tps) == 2 and D * (tps[1] - tps[0]) <= 0):
            return None
        end = min(i + tmax, len(self.O) - 1)
        if end <= i:
            return None
        o = self.O[i:end]
        adv, fav = (self.L[i:end], self.H[i:end]) if D > 0 else (self.H[i:end], self.L[i:end])
        st = np.full(end - i, stop)
        if trail:
            t = np.nan_to_num(self.trail[D][i:end], nan=stop)
            st = np.maximum.accumulate(np.maximum(st, t)) if D > 0 else np.minimum.accumulate(np.minimum(st, t))
        big = 10**9

        def first(m, start=0):
            m = m[start:]
            return int(m.argmax()) + start if m.any() else big

        def fill(k, level):  # stops fill at the open when price gaps through them
            return level if k == 0 and limit is not None else (min(level, o[k]) if D > 0 else max(level, o[k]))
        s0 = 0 if limit is None else 1  # a target in the same bar as a limit entry does not count
        a = first(D * (adv - st) <= 0)
        cost = self.MAKER if limit is not None else self.TAKER
        legs = []  # (weight, price, cost, bar)
        t1 = first(D * (fav - tps[0]) >= 0, s0) if tps else big
        if a == big and t1 == big:
            legs = [(1, self.O[end], self.TAKER, end - i)]
        elif a <= t1:
            legs = [(1, fill(a, st[a]), self.TAKER, a)]
        elif len(tps) == 1:
            legs = [(1, tps[0], self.MAKER, t1)]
        else:
            legs = [(.5, tps[0], self.MAKER, t1)]
            t2, lv = first(D * (fav - tps[1]) >= 0, t1), e if be else stop
            a2 = first(D * (adv - lv) <= 0, t1 + 1)
            if t2 == a2 == big:
                legs.append((.5, self.O[end], self.TAKER, end - i))
            elif a2 <= t2:
                legs.append((.5, fill(a2, lv), self.TAKER, a2))
            else:
                legs.append((.5, tps[1], self.MAKER, t2))
        pnl = -cost / 1e4
        for w, x, c, k in legs:
            pnl += w * (D * (x / e - 1) - c / 1e4 - D * (self.cf[i + k + 1] - self.cf[i + 1]) * (k > 0))
        return i + legs[-1][3], pnl / (risk / e)


def signals(m, setup):
    """Yield (15m entry bar, direction, stop, targets, options). Only completed bars are used."""
    b = m.b
    pos = m.idx.get_indexer(b.index)
    if setup == "cascade_long":
        c, v = pd.Series(m.C, m.idx), pd.Series(m.vol, m.idx)
        r, lv = np.log(c / c.shift(4)), np.log1p(v.rolling(4).sum())
        z = r / r.rolling(2880).std().shift(4)
        vz = (lv - lv.rolling(2880).mean().shift(4)) / lv.rolling(2880).std().shift(4)
        for t in np.flatnonzero((z < -4) & (vz > 2)):
            if t + 1 < len(m.O):
                drop, e = m.C[t - 4] - m.C[t], m.O[t + 1]
                yield t + 1, 1, e - .5 * drop, (e + .5 * drop,), dict(tmax=96)
        return
    o, h, l, c = (b[k].to_numpy() for k in "ohlc")  # noqa: E741
    ema = b.c.ewm(span=200, min_periods=200).mean().to_numpy()
    if setup.startswith("break20"):
        hi, lo = (x.to_numpy() for x in (b.h.rolling(120).max().shift(1), b.l.rolling(120).min().shift(1)))
        for t in range(121, len(c)):
            D = 1 if c[t] > hi[t] and c[t-1] <= hi[t-1] else -1 if c[t] < lo[t] and c[t-1] >= lo[t-1] else 0
            i = pos[t] + 16
            if D == 0 or i >= len(m.O) or (D < 0 and "long" in setup):
                continue
            st, e = (hi[t] + lo[t]) / 2, m.O[i]
            if "trail" in setup:
                yield i, D, st, (), dict(tmax=96 * 90, trail=True)
            else:
                yield i, D, st, (e + 2 * (e - st),), dict(tmax=96 * 20)
        return
    if setup == "golden_pullback":
        atr = (b.h - b.l).rolling(42).mean().to_numpy()
        for t in range(103, len(c)):
            for D in (1, -1):
                a, z = (l, h) if D > 0 else (-h, -l)      # mirrored prices: always an up-leg
                w = slice(t - 60, t)
                kh = t - 60 + int(z[w].argmax())
                if kh < t - 58 or kh >= t - 1:
                    continue
                top, bot = z[kh], a[t-60:kh+1].min()
                leg = top - bot
                lvl = top - .618 * leg
                if leg < 6 * atr[kh] or a[kh+1:t].min() <= lvl or a[t] > lvl:
                    continue
                q = slice(pos[t], pos[t] + 16)
                x = m.L[q] if D > 0 else -m.H[q]
                i = pos[t] + int((x <= lvl).argmax())
                e = min(lvl, D * m.O[i])
                yield i, D, D * (top - .80 * leg), (D * (top - .236 * leg), D * top), dict(be=True, limit=D * e)
        return
    hi, lo = b.h.rolling(N).max().shift(Q), b.l.rolling(N).min().shift(Q)
    w, n2 = hi - lo, N // 2
    h1, h2 = b.h.rolling(n2).max().shift(Q + n2), b.h.rolling(n2).max().shift(Q)
    l1, l2 = b.l.rolling(n2).min().shift(Q + n2), b.l.rolling(n2).min().shift(Q)
    box = ((np.minimum(h1, h2) > hi - .2 * w) & (np.maximum(l1, l2) < lo + .2 * w)
           & ((b.c.shift(Q) - b.c.shift(Q + N)).abs() < .35 * w)).to_numpy()
    imp = ((b.c.shift(Q + N) - b.c.shift(Q + 2 * N)).abs() >= 1.5 * w).to_numpy()
    hi, lo, w = hi.to_numpy(), lo.to_numpy(), w.to_numpy()
    for t in np.flatnonzero(box):
        i, HI, LO, W, mid = pos[t] + 16, hi[t], lo[t], w[t], (hi[t] + lo[t]) / 2
        if i >= len(m.O):
            continue
        if setup == "range_break_trend":
            D = 1 if c[t] > HI >= c[t-1] and c[t] > ema[t] else -1 if c[t] < LO <= c[t-1] and c[t] < ema[t] else 0
            if D:
                yield i, D, mid, (m.O[i] + 2 * (m.O[i] - mid),), {}
            continue
        h3, l3 = h[t-2:t+1].max(), l[t-2:t+1].min()
        for D in (1, -1):
            if D > 0 and not (l3 < LO < c[t] < mid and (l[t] < LO or c[t-1] < LO)):
                continue
            if D < 0 and not (h3 > HI > c[t] > mid and (h[t] > HI or c[t-1] > HI)):
                continue
            st, tp2 = (l3 - .05 * W, HI - .1 * W) if D > 0 else (h3 + .05 * W, LO + .1 * W)
            e = m.O[i]
            if setup == "sweep_mid":
                yield i, D, st, (mid,), {}
                continue
            if setup == "sweep_2tp_rr3" and D * (tp2 - e) < 3 * D * (e - st):
                continue
            if setup == "sweep_2tp_trend" and not D * (c[t] - ema[t]) > 0:
                continue
            if setup == "sweep_2tp_impulse" and not imp[t]:
                continue
            if setup == "sweep_2tp_golden":
                s = slice(max(0, t - 179), t + 1)
                a, z = (l[s], h[s]) if D > 0 else (-h[s], -l[s])
                kh = int(z.argmax())
                top, bot = z[kh], a[:kh+1].min()
                if not .5 <= (top - D * e) / (top - bot) <= .8:
                    continue
            yield i, D, st, (mid, tp2), dict(be=True)


def run(job):
    period, setup = job
    raw, start = load(period)
    rng, rows, rand = np.random.default_rng(1), [], []
    for s in COINS:
        m = Market(raw[s])
        m.vol = raw[s].v.to_numpy()
        yr, free = m.idx.year.to_numpy(), 0
        pools = {y: np.flatnonzero((yr == y) & (np.arange(len(yr)) > 96 * 22)) for y in set(yr)}
        for i, D, st, tps, kw in signals(m, setup):
            if i < free or m.idx[i] < start:
                continue
            r = m.trade(i, D, st, tps, **kw)
            if r is None:
                continue
            free = r[0] + 1
            e = kw.get("limit") or m.O[i]
            rows.append((setup, s, m.idx[i], m.idx[r[0]], D, abs(e - st) / e, r[1]))
            kr = {k: v for k, v in kw.items() if k != "limit"}
            z = []
            for j in rng.choice(pools[yr[i]], DRAWS):
                f = m.O[j] / e
                q = m.trade(j, D, st * f, tuple(t * f for t in tps), **kr)
                z.append(q[1] if q else 0.0)
            rand.append(z)
    x = pd.DataFrame(rows, columns=["setup", "coin", "t", "exit", "d", "stop", "R"])
    return period, setup, x, np.array(rand)


def summary(x, rand):
    k = x.t.dt.to_period("M").astype(str)
    g = x.groupby(k).R.agg(["sum", "count"]).to_numpy()
    ix = np.random.default_rng(0).integers(0, len(g), (4000, len(g)))
    bs = g[ix, 0].sum(1) / g[ix, 1].sum(1)
    years = max((x.t.max() - x.t.min()).days / 365, .5)
    eq = (1 + .01 * x.sort_values("exit").R).cumprod()
    dd = (eq / eq.cummax().clip(lower=1) - 1).min()
    c = x.groupby("coin").R.mean()
    return {"n": len(x), "per_yr": len(x) / years, "win%": (x.R > 0).mean() * 100, "R": x.R.mean(),
            "lo95": np.quantile(bs, .025), "hi95": np.quantile(bs, .975), "randR": rand.mean(),
            "p": (1 + (rand.mean(0) >= x.R.mean()).sum()) / (1 + rand.shape[1]),
            "BTC": c.get("BTCUSDT"), "ETH": c.get("ETHUSDT"), "long": x.R[x.d > 0].mean(), "short": x.R[x.d < 0].mean(),
            "stop%": x["stop"].median() * 100, "ann%@1%": (eq.iloc[-1] ** (1 / years) - 1) * 100, "maxDD%": dd * 100}


if __name__ == "__main__":
    args = sys.argv[1:]
    setups, periods = (args[1].split(","), ["final"]) if args[0] == "final" else (SETUPS, args)
    with Pool(8) as pool:
        res = pool.map(run, [(p, s) for p in periods for s in setups], chunksize=1)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    out = ROOT / "playbook/results"
    out.mkdir(exist_ok=True)
    for p in periods:
        rs = [r for r in res if r[0] == p]
        pd.concat([r[2] for r in rs]).to_csv(out / f"trades_{p}.csv", index=False)
        t = pd.DataFrame({r[1]: summary(r[2], r[3]) for r in rs if len(r[2])}).T
        t.round(3).to_csv(out / f"summary_{p}.csv")
        print(f"\n== {p}\n{t.round(2).to_string()}")
