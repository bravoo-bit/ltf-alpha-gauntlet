"""Does the volatility regime say when to trade, or which side? Decided before the first run: a tilt is used only if it
has the same sign in every period. Realised = 30-day volatility ranked within the past year; DVOL = Deribit's index."""
import json
import urllib.request

import numpy as np
import pandas as pd
from study import COINS, ROOT

SETUPS = ["break20", "po3", "line_trail+fast"]


def realised(c):
    r = np.log(c.resample("4h").last().ffill()).diff()
    v = r.rolling(180).std() * (6 * 365) ** .5 * 100
    return v, v.rolling(2190, min_periods=1500).rank(pct=True)


def dvol(cur, start="2021-03-24"):
    out, end = [], int(pd.Timestamp.now("UTC").timestamp() * 1000)
    lo = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    while end:
        u = ("https://www.deribit.com/api/v2/public/get_volatility_index_data"
             f"?currency={cur}&start_timestamp={lo}&end_timestamp={end}&resolution=1D")
        r = json.load(urllib.request.urlopen(u, timeout=20))["result"]
        out += r["data"]
        end = r.get("continuation")
    s = pd.DataFrame(out, columns=["t", *"ohlc"]).drop_duplicates("t").set_index("t").c.sort_index()
    s.index = pd.to_datetime(s.index, unit="ms")
    return s


def tag(x):
    parts = []
    for s in COINS:
        bars = [pd.read_parquet(ROOT / f"data/{p}5.parquet") for p in ("early", "design", "final")]
        c = pd.concat(b[b.s == s].c for b in bars)
        c = c[~c.index.duplicated()].sort_index()
        rank = realised(c)[1].shift(1)                      # known at the open of the bar
        dv = dvol(s[:3])
        dr = dv.rolling(365, min_periods=200).rank(pct=True).shift(1)
        y = x[x.coin == s].sort_values("t")
        y = y.assign(rv=rank.reindex(y.t, method="ffill").to_numpy(), dv=dr.reindex(y.t, method="ffill").to_numpy())
        parts.append(y)
    return pd.concat(parts)


if __name__ == "__main__":
    frames = [pd.read_csv(ROOT / f"playbook/results/context_trades_{p}.csv", parse_dates=["t"]).assign(period=p)
              for p in ("early", "design", "final")]
    x = pd.concat(frames, ignore_index=True)
    x = tag(x[x.setup.isin(SETUPS)])
    x["side"] = np.where(x.d > 0, "long", "short")
    pd.set_option("display.width", 220)
    for k in ("rv", "dv"):
        y = x.dropna(subset=[k]).copy()
        cuts = pd.cut(y[k], [0, 1 / 3, 2 / 3, 1], labels=["calm", "mid", "wild"], include_lowest=True)
        y["regime"] = cuts.astype(str)
        for by in (["regime"], ["side", "regime"]):
            t = y.groupby(["setup", *by, "period"]).R.agg(["count", "mean"]).unstack("period")
            print(f"\n{k} {by}\n{t.round(2).to_string()}")
