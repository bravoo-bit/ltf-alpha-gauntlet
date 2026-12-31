"""Monthly growth of 100 with the watcher's rules on past data, for the panel. Leaves out PO3, whose 2025-2026 result
was still unopened when this was made (history.py opened it on 31 December 2026). The
rules were chosen on this same history, so it flatters them."""
import numpy as np
import pandas as pd
from study import COINS, ROOT
from volatility import realised

if __name__ == "__main__":
    x = pd.concat([pd.read_csv(ROOT / f"playbook/results/context_trades_{p}.csv", parse_dates=["t", "exit"])
                   for p in ("design", "final")], ignore_index=True)
    slow = set(x[x.setup == "break20+slow"][["coin", "t"]].itertuples(index=False, name=None))
    x = x[x.setup.isin(["break20", "line_trail+fast"])].copy()
    rank = {}
    for s in COINS:
        bars = [pd.read_parquet(ROOT / f"data/{p}5.parquet") for p in ("early", "design", "final")]
        c = pd.concat(b[b.s == s].c for b in bars)
        rank[s] = realised(c[~c.index.duplicated()].sort_index())[1].shift(1)
    vol = np.array([rank[c].asof(t) for c, t in zip(x.coin, x.t, strict=True)])
    aligned = np.array([(c, t) in slow for c, t in zip(x.coin, x.t, strict=True)])
    risk = np.where(x.setup == "break20", np.where(aligned, 1, .5), .25) * (vol <= 2 / 3)
    m = (risk / 100 * x.R).groupby(x.exit.dt.to_period("M")).sum()
    m = m.reindex(pd.period_range("2021-01", "2026-11", freq="M")).fillna(0)
    out = (100 * (1 + m).cumprod()).round(2)
    out.to_csv(ROOT / "playbook/results/reference.csv", header=["value"], index_label="month")
    print(out.iloc[[0, 11, 23, 35, 47, 59, -1]])
