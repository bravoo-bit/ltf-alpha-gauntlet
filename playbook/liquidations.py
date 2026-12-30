"""Do estimated liquidation clusters ("hot spots") say where price goes? Design period only; fixed before the first run.

Map, hourly: every rise in Binance open interest opens longs and shorts at that price, split over 10x/25x/50x/100x, each
with its liquidation price. Levels vanish when price trades through them, shrink when open interest falls, and halve
every 7 days. The leverage split is an assumption: nobody outside the exchange knows it.
  magnet     does price move towards the side with more liquidations within 5%?
  first      is the heavier of the two nearest big clusters touched first more often than its distance alone implies?
  po3        do 4h PO3 trades do better when the manipulation cleared many liquidations?
"""
# ruff: noqa: E501
import numpy as np
import pandas as pd
from po3 import load
from study import COINS, ROOT

LEV = {10: .3, 25: .3, 50: .2, 100: .2}
STEP, HALF = .001, 24 * 7


def heatmap(d, oi):
    h = d.resample("1h").agg({"o": "first", "h": "max", "l": "min", "c": "last"})
    q = oi.resample("1h").last().reindex(h.index).ffill(limit=6).to_numpy()
    base = np.log(h.l.min()) - .2
    n = int((np.log(h.h.max()) + .2 - base) / STEP) + 1
    L, S = np.zeros(n), np.zeros(n)                     # long liquidations (below price), short ones (above)
    k = lambda p: int((np.log(p) - base) / STEP)        # noqa: E731
    w5, w10, decay = int(.05 / STEP), int(.10 / STEP), .5 ** (1 / HALF)
    kern, out = np.ones(5), []
    for t in range(1, len(h)):
        hi, lo, c = h.h.iat[t], h.l.iat[t], h.c.iat[t]
        a, b = k(lo), k(hi)
        cl, cs = L[a:].sum(), S[:b + 1].sum()
        L[a:], S[:b + 1] = 0, 0
        L *= decay
        S *= decay
        x, y = q[t - 1], q[t]
        if x > 0 and y > 0:
            if y < x:
                L *= y / x
                S *= y / x
            else:
                p = (hi + lo + c) / 3
                for lev, w in LEV.items():
                    dn, up = p * (1 - 1 / lev + .005), p * (1 + 1 / lev - .005)
                    if dn < lo:
                        L[k(dn)] += (y - x) * c * w
                    if up > hi:
                        S[k(up)] += (y - x) * c * w
        i = k(c)
        up5, dn5 = S[i:i + w5].sum(), L[i - w5:i + 1].sum()
        su, sl = np.convolve(S[i + 5:i + w10], kern, "same"), np.convolve(L[i - w10:i - 5], kern, "same")
        ju, jl = int(su.argmax()), int(sl.argmax())
        out.append((h.index[t] + pd.Timedelta("1h"), c, up5, dn5, cl, cs, su[ju], sl[jl], (ju + 5) * STEP,
                    (w10 - jl) * STEP))
    return pd.DataFrame(out, columns="t c up dn cleared_long cleared_short mu md du dd".split()).set_index("t"), h


def tstat(x, by):
    m = x.groupby(by).mean()
    return m.mean() / m.std() * len(m) ** .5


if __name__ == "__main__":
    oi = pd.read_parquet(ROOT / "data/oi_design.parquet")
    trades = pd.read_csv(ROOT / "playbook/results/context_trades_design.csv", parse_dates=["t"])
    po3 = trades[trades.setup == "po3"]
    A, F, P = [], [], []
    for s in COINS:
        z = oi[(oi.symbol == s) & (oi.sum_open_interest > 0)].set_index("create_time").sum_open_interest.sort_index()
        d = load("design", s)
        d = d[z.index[0].floor("1h"):]
        m, h = heatmap(d, z)
        m = m.iloc[24 * 30:].copy()
        c = h.c.set_axis(h.index + pd.Timedelta("1h"))
        for n in (4, 24, 72):
            m[f"f{n}"] = (np.log(c.shift(-n) / c)).reindex(m.index) * 1e4
        m["past"] = np.log(c / c.shift(24)).reindex(m.index) * 1e4
        m["coin"], m["imb"] = s, (m.up - m.dn) / (m.up + m.dn)
        A.append(m)
        H, Lw = h.h.to_numpy(), h.l.to_numpy()
        pos = h.index.get_indexer(m.index)
        for j in range(0, len(m) - 200, 24):
            x, i = m.iloc[j], pos[j]
            if min(x.mu, x.md) <= 0 or i < 0:
                continue
            a = np.flatnonzero(np.log(H[i:i + 720] / x.c) >= x.du)
            b = np.flatnonzero(np.log(Lw[i:i + 720] / x.c) <= -x.dd)
            a, b = a[0] if len(a) else 9999, b[0] if len(b) else 9999
            if a != b:
                heavy_up = x.mu > x.md
                exp = x.dd / (x.du + x.dd)
                F.append((m.index[j], s, max(x.mu, x.md) / (x.mu + x.md), (a < b) == heavy_up, exp if heavy_up else 1 - exp))
        for x in po3[po3.coin == s].itertuples():
            w = m[(m.index > x.t - pd.Timedelta("4D")) & (m.index <= x.t)]
            if len(w):
                v = w.cleared_long.sum() if x.d > 0 else w.cleared_short.sum()
                ref = (m.cleared_long if x.d > 0 else m.cleared_short)[:x.t].iloc[-24 * 60:].sum() / 60 * 4
                P.append((x.t, s, v / ref if ref else np.nan, x.R))
    A = pd.concat(A).dropna()
    A["bucket"] = pd.cut(A.imb, [-1, -1 / 3, 1 / 3, 1], labels=["more below", "even", "more above"]).astype(str)
    print("magnet: next return in bps, by side with more liquidations")
    print(A.groupby("bucket")[["past", "f4", "f24", "f72"]].mean().round(1).assign(n=A.bucket.value_counts()).to_string())
    for n in (4, 24, 72):
        X = np.c_[np.ones(len(A)), A.imb, A.past / A.past.std()]
        e = A[f"f{n}"] - X @ np.linalg.lstsq(X, A[f"f{n}"], rcond=None)[0]
        b = np.linalg.lstsq(X, A[f"f{n}"], rcond=None)[0][1]
        g = pd.DataFrame(X * e.to_numpy()[:, None]).groupby(A.index.to_period("W").astype(str).to_numpy()).sum().to_numpy()
        B = np.linalg.inv(X.T @ X)
        print(f"  {n}h: {b:.1f} bps from balanced to all-above, t = {b / (B @ (g.T @ g) @ B)[1, 1] ** .5:.2f}",
              A.groupby(A.index.year).apply(lambda q, n=n: round(q.imb.corr(q[f'f{n}']), 3)).to_dict())
    F = pd.DataFrame(F, columns="t coin dom hit exp".split())
    for nm, q in (("all", F), ("one side at least 70%", F[F.dom > .7])):
        print("first touch", nm, len(q), f"observed {q.hit.mean():.1%} expected {q.exp.mean():.1%} t =",
              round(tstat(q.hit - q.exp, q.t.dt.to_period("M")), 2))
    P = pd.DataFrame(P, columns="t coin x R".split()).dropna()
    P["more"] = P.x > P.x.median()
    print("po3", P.groupby("more").R.agg(["count", "mean"]).round(2).to_dict("index"), "rank corr",
          round(P.x.corr(P.R, method="spearman"), 2))
