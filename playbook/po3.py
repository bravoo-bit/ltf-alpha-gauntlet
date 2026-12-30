"""PO3 (power of three) as traders draw it: range, manipulation outside it, reclaim, retest of the edge, distribution.

Fixed before the first run (same pass rule as study.py: mean R > 0 and p(random) < 0.10 in design AND exam 1):
  range         last 48 bars, both edges touched in both halves, little net drift; then frozen
  manipulation  within 48 bars, goes 0.2 to 1.0 range heights beyond an edge; up to 24 bars until a close back inside
  entry         limit at the reclaimed edge within 24 bars (retest), or at the reclaim close for comparison
  stop          just beyond the manipulation extreme (5% of the range height)
  targets       opposite edge (half, stop to entry), then one range height beyond it; or everything at the latter
  reversal      only against the leg before the range, as in the drawing
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from study import COINS, ROOT, Market, summary

N, WAIT, RECLAIM, RETEST = 48, 48, 24, 24
TFS = {"5m": 1, "15m": 3, "1h": 12, "4h": 48}
VARIANTS = ["retest_2tp", "retest_far", "close_2tp", "retest_2tp_reversal"]


def load(period, coin):
    x = pd.read_parquet(ROOT / f"data/{period}5.parquet")
    d = x[x.s == coin].drop(columns="s")
    d = d[~d.index.duplicated()].asfreq("5min")
    d["c"] = d.c.ffill()
    for k in "ohl":
        d[k] = d[k].fillna(d.c)
    d["f"] = 0.0
    if period in ("design", "final"):
        p = pd.read_parquet(ROOT / "data/panel.parquet")[("funding_event", coin)]
        d["f"] = p.reindex(d.index).fillna(0.0)
    return d.assign(v=d.v.fillna(0))


def boxes(b):
    """Range test at every bar: (is a range, high, low, move before the range)."""
    H, L, C = b.h, b.l, b.c
    hi, lo, n2 = H.rolling(N).max(), L.rolling(N).min(), N // 2
    w = hi - lo
    h1, h2 = H.rolling(n2).max().shift(n2), H.rolling(n2).max()
    l1, l2 = L.rolling(n2).min().shift(n2), L.rolling(n2).min()
    box = ((np.minimum(h1, h2) > hi - .2 * w) & (np.maximum(l1, l2) < lo + .2 * w)
           & ((C - C.shift(N)).abs() < .35 * w) & (w > 0))
    return box.to_numpy(), hi.to_numpy(), lo.to_numpy(), (C.shift(N) - C.shift(2 * N)).to_numpy()


def setups(d, m, live=None):
    """Yield every completed range + manipulation + reclaim on bars of m x 5 minutes, using closed bars only.
    `live`, if given, ends up holding the unfinished setup, if there is one."""
    b = d.resample(f"{5 * m}min").agg({"o": "first", "h": "max", "l": "min", "c": "last"})
    box, hi, lo, leg = boxes(b)
    h, l, c = (b[k].to_numpy() for k in "hlc")  # noqa: E741
    t, n = 0, len(c)
    cand = np.flatnonzero(box)
    while (k := np.searchsorted(cand, t)) < len(cand):
        t = cand[k]
        HI, LO = hi[t], lo[t]
        W, u, D = HI - LO, t + 1, 0
        while u < min(t + 1 + WAIT, n) and not D:           # first real break of the frozen range
            up, dn = h[u] - HI, LO - l[u]
            D = 0 if max(up, dn) < .2 * W else (-1 if up > dn else 1)
            u += not D
        if live is not None:
            live.clear()
            if u >= n - (D != 0):
                live.update(phase="manipulation" if D else "range", D=D, HI=HI, LO=LO)
        if not D:
            t += 1                                          # no manipulation: slide to the next range
            continue
        ext, done = (l[u] if D > 0 else h[u]), False
        for q in range(u, min(u + RECLAIM, n)):
            ext = min(ext, l[q]) if D > 0 else max(ext, h[q])
            if (LO - ext if D > 0 else ext - HI) > W:
                break
            if LO < c[q] < HI:
                done = True
                break
        if done:
            yield dict(D=D, HI=HI, LO=LO, W=W, ext=ext, q=q, box_end=b.index[t],
                       at=b.index[q] + pd.Timedelta(minutes=5 * m), reversal=D * leg[t] < 0)
        elif live is not None and q == n - 1 and q < u + RECLAIM - 1 and (LO - ext if D > 0 else ext - HI) <= W:
            live.update(phase="manipulation", D=D, HI=HI, LO=LO)
        t = max(q, t + 1)


def orders(m5, d, m, variant):
    idx0 = d.index[0]
    for s in setups(d, m):
        i = int((s["at"] - idx0) / pd.Timedelta("5min"))
        if i >= len(m5.O) - 1 or ("reversal" in variant and not s["reversal"]):
            continue
        D, W = s["D"], s["W"]
        edge, opp = (s["LO"], s["HI"]) if D > 0 else (s["HI"], s["LO"])
        stop, far, kw = s["ext"] - D * .05 * W, opp + D * W, dict(tmax=96 * m)
        if variant.startswith("retest"):
            z = slice(i, i + RETEST * m)
            hit = (m5.L[z] <= edge) if D > 0 else (m5.H[z] >= edge)
            gone = (m5.H[z] >= opp) if D > 0 else (m5.L[z] <= opp)
            if not hit.any() or (gone.any() and gone.argmax() < hit.argmax()):
                continue
            i += int(hit.argmax())
            kw["limit"] = min(edge, m5.O[i]) if D > 0 else max(edge, m5.O[i])
        yield i, D, stop, ((far,) if "far" in variant else (opp, far)), {**kw, "be": True}


def run(job):
    period, tf, variant = job
    rng, rows, rand = np.random.default_rng(1), [], []
    for s in COINS:
        d = load(period, s)
        m5, free, yr = Market(d), 0, d.index.year.to_numpy()
        pools = {y: np.flatnonzero((yr == y) & (np.arange(len(yr)) > 5000)) for y in set(yr)}
        for i, D, st, tps, kw in orders(m5, d, TFS[tf], variant):
            r = m5.trade(i, D, st, tps, **kw) if i >= free else None
            if r is None:
                continue
            free, e = r[0] + 1, kw.get("limit") or m5.O[i]
            rows.append((f"{tf} {variant}", s, d.index[i], d.index[r[0]], D, abs(e - st) / e, r[1]))
            z = []
            for j in rng.choice(pools[yr[i]], 100):
                f = m5.O[j] / e
                kr = {**kw, "limit": m5.O[j]} if "limit" in kw else kw
                q = m5.trade(j, D, st * f, tuple(t * f for t in tps), **kr)
                z.append(q[1] if q else 0.0)
            rand.append(z)
    return period, pd.DataFrame(rows, columns=["setup", "coin", "t", "exit", "d", "stop", "R"]), np.array(rand)


if __name__ == "__main__":
    periods, only = sys.argv[1].split(","), sys.argv[2].split(",") if len(sys.argv) > 2 else None
    jobs = [(p, tf, v) for p in periods for tf in TFS for v in VARIANTS if not only or f"{tf}:{v}" in only]
    with Pool(8) as pool:
        res = pool.map(run, jobs, chunksize=1)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    for p in periods:
        rs = [r for r in res if r[0] == p and len(r[1])]
        pd.concat([r[1] for r in rs]).to_csv(ROOT / f"playbook/results/po3_trades_{p}.csv", index=False)
        t = pd.DataFrame({r[1].setup.iloc[0]: summary(r[1], r[2]) for r in rs}).T
        t.round(3).to_csv(ROOT / f"playbook/results/po3_summary_{p}.csv")
        print(f"\n== {p}\n{t.round(2).to_string()}")
