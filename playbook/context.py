"""Trendline breaks and a long/short bias, on 4h bars. Same pass rule as study.py, fixed before the first run.

  trendline   through the last two confirmed swing lows (rising) or highs (falling), 5 bars each side, never closed
              through before; the signal is a 4h close beyond it by 0.25 ATR, against the old trend
  stop        beyond the extreme of the last 10 bars
  exits       2R | trailing 10-day stop | edge: only near the 20-day range edge, targets mid-range and the other edge
  bias        fast = close against the 200-bar average (33 days), slow = close against the 200-day average;
              +bias keeps trades in its direction, and random entries are drawn from moments with the same bias
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from po3 import load, orders
from study import COINS, ROOT, Market, summary

BASE = ["break20", "po3", "line_2R", "line_trail", "line_edge"]
TESTS = [f"{b}{s}" for b in BASE for s in ("", "+fast", "+slow")]
DAY = 288


def lines(b, live=None):
    """Yield (bar, direction) for every first close through a live trendline. `live` collects intact levels."""
    atr = (b.h - b.l).rolling(42).mean().to_numpy()
    for D in (1, -1):                                   # D = trade direction; mirrored so the line is always rising
        low, close = (-b.h.to_numpy(), -b.c.to_numpy()) if D > 0 else (b.l.to_numpy(), b.c.to_numpy())
        piv = [j for j in range(5, len(low) - 5) if low[j] == low[j-5:j+6].min()]
        used, k = None, 0
        for t in range(60, len(low)):
            while k < len(piv) and piv[k] + 5 <= t - 1:
                k += 1
            if k < 2:
                continue
            p, q = piv[k-2], piv[k-1]
            if q - p < 10 or low[q] <= low[p] or used == (p, q):
                continue
            line = low[p] + (low[q] - low[p]) / (q - p) * (np.arange(p, t + 1) - p)
            gap = close[p:t+1] - line
            if (gap[:-1] < -.25 * atr[t]).any():
                used = (p, q)
            elif gap[-1] < -.25 * atr[t]:
                used = (p, q)
                yield t, D
            elif live is not None and t == len(low) - 1:
                live[D] = -D * (line[-1] - .25 * atr[t])


def entries(m, d, base):
    b, pos = m.b, m.idx.get_indexer(m.b.index)
    if base == "po3":
        yield from orders(m, d, 48, "close_2tp")
        return
    h, l, c = (b[k].to_numpy() for k in "hlc")  # noqa: E741
    hi, lo = (x.to_numpy() for x in (b.h.rolling(120).max().shift(1), b.l.rolling(120).min().shift(1)))
    if base == "break20":
        for t in range(121, len(c)):
            D = 1 if c[t] > hi[t] and c[t-1] <= hi[t-1] else -1 if c[t] < lo[t] and c[t-1] >= lo[t-1] else 0
            if D and pos[t] + 48 < len(m.O):
                yield pos[t] + 48, D, (hi[t] + lo[t]) / 2, (), dict(tmax=DAY * 90, trail=True)
        return
    atr = (b.h - b.l).rolling(42).mean().to_numpy()
    for t, D in sorted(lines(b)):
        i = pos[t] + 48
        if t < 121 or i >= len(m.O):
            continue
        st = l[t-9:t+1].min() - .1 * atr[t] if D > 0 else h[t-9:t+1].max() + .1 * atr[t]
        e, W = m.O[i], hi[t] - lo[t]
        if base == "line_2R":
            yield i, D, st, (e + 2 * (e - st),), dict(tmax=DAY * 20)
        elif base == "line_trail":
            yield i, D, st, (), dict(tmax=DAY * 90, trail=True)
        elif (l[t-19:t+1].min() < lo[t] + .2 * W) if D > 0 else (h[t-19:t+1].max() > hi[t] - .2 * W):
            tp2 = hi[t] - .1 * W if D > 0 else lo[t] + .1 * W
            yield i, D, st, ((hi[t] + lo[t]) / 2, tp2), dict(tmax=DAY * 20, be=True)


def bias(m, kind):
    c = m.b.c
    avg = c.ewm(span=200, min_periods=200).mean() if kind == "fast" else c.rolling(1200).mean()
    s = np.sign(c - avg).shift(1)                       # value known at the open of each 4h bar
    return s.reindex(m.idx).ffill().fillna(0).to_numpy()


def run(job):
    period, name = job
    base, _, kind = name.partition("+")
    start = pd.Timestamp("2025-01-01" if period == "final" else "2017-01-01")
    rng, rows, rand = np.random.default_rng(1), [], []
    for s in COINS:
        d = load(period, s)
        m, free, yr = Market(d), 0, d.index.year.to_numpy()
        B = bias(m, kind) if kind else None
        ok = (np.arange(len(yr)) > DAY * 22) & (d.index >= start)
        for i, D, st, tps, kw in entries(m, d, base):
            if i < free or d.index[i] < start or (kind and B[i] != D):
                continue
            r = m.trade(i, D, st, tps, **kw)
            if r is None:
                continue
            free, e = r[0] + 1, m.O[i]
            rows.append((name, s, d.index[i], d.index[r[0]], D, abs(e - st) / e, r[1]))
            pool = np.flatnonzero(ok & (yr == yr[i]) & (B == D if kind else True))
            z = []
            for j in rng.choice(pool if len(pool) else np.array([i]), 200):
                f = m.O[j] / e
                q = m.trade(j, D, st * f, tuple(t * f for t in tps), **kw)
                z.append(q[1] if q else 0.0)
            rand.append(z)
    return period, pd.DataFrame(rows, columns=["setup", "coin", "t", "exit", "d", "stop", "R"]), np.array(rand)


if __name__ == "__main__":
    periods, names = sys.argv[1].split(","), sys.argv[2].split(",") if len(sys.argv) > 2 else TESTS
    with Pool(8) as pool:
        res = pool.map(run, [(p, n) for p in periods for n in names], chunksize=1)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    for p in periods:
        rs = [r for r in res if r[0] == p and len(r[1])]
        pd.concat([r[1] for r in rs]).to_csv(ROOT / f"playbook/results/context_trades_{p}.csv", index=False)
        t = pd.DataFrame({r[1].setup.iloc[0]: summary(r[1], r[2]) for r in rs}).T
        t.round(3).to_csv(ROOT / f"playbook/results/context_summary_{p}.csv")
        print(f"\n== {p}\n{t.round(2).to_string()}")
