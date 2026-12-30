"""Daily mark-to-market of the breakout setup next to bitcoin. Each trade risks a fixed share of capital."""
import numpy as np
import pandas as pd
from study import COINS, ROOT, load

RISK = 0.01


def daily(cost_mult: float = 1.0) -> tuple[pd.Series, pd.Series, pd.Series]:
    pnl, expo, px = [], [], {}
    early, full = load("early")[0], load("final")[0]
    bars = {s: pd.concat([early[s], full[s]]) for s in COINS}
    trades = pd.concat(pd.read_csv(ROOT / f"playbook/results/trades_{p}.csv", parse_dates=["t", "exit"])
                       for p in ("early", "design", "final"))
    trades = trades[trades.setup == "break20_trail"]
    for s in COINS:
        d = bars[s]
        px[s] = d.c.resample("1D").last()
        for x in trades[trades.coin == s].itertuples():
            size, e = RISK / x.stop, d.o[x.t]
            path = x.d * (d.c[x.t:x.exit].resample("1D").last() / e - 1) * size
            step = path.diff().fillna(path.iloc[0])
            step.iloc[-1] += x.R * RISK - path.iloc[-1]                       # settle at the simulated net result
            step.iloc[-1] -= size * 12e-4 * (cost_mult - 1)
            pnl.append(step)
            expo.append(pd.Series(size, index=path.index))
    idx = px["BTCUSDT"].index
    total = pd.concat(pnl).groupby(level=0).sum().reindex(idx).fillna(0)
    return total, px["BTCUSDT"].pct_change().fillna(0), pd.concat(expo).groupby(level=0).sum().reindex(idx).fillna(0)


def stats(r: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    return {"annual %": (eq.iloc[-1] ** (365 / len(r)) - 1) * 100, "vol %": r.std() * 365**.5 * 100,
            "sharpe": r.mean() / r.std() * 365**.5, "max drawdown %": (eq / eq.cummax().clip(lower=1) - 1).min() * 100}


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    r, btc, expo = daily()
    half = .5 * btc
    for name, a in (("all 2017-2026", "2017"), ("since 2021", "2021"), ("since 2025", "2025")):
        t = pd.DataFrame({"breakout 1% risk": stats(r[a:]), "same, double costs": stats(daily(2)[0][a:]),
                          "bitcoin": stats(btc[a:]), "50% bitcoin": stats(half[a:]),
                          "50% bitcoin + breakout": stats((half + r)[a:])}).T
        print(f"\n{name}\n{t.round(2).to_string()}")
    m = pd.DataFrame({"r": r, "b": btc}).resample("ME").apply(lambda x: (1 + x).prod() - 1)
    bad = m[m.b < -.1]
    print("\ncorrelation with bitcoin: daily", round(r.corr(btc), 2), "monthly", round(m.r.corr(m.b), 2))
    print(f"months with bitcoin below -10%: {len(bad)}, breakout average {bad.r.mean():.2%}, "
          f"positive {np.mean(bad.r > 0):.0%}")
    print("by year %", {y: round(((1 + x).prod() - 1) * 100, 1) for y, x in r.groupby(r.index.year)})
    print("exposure: median", round(expo[expo > 0].median(), 2), "max", round(expo.max(), 2))
