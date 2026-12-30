"""Two reference points: pure luck, and a standard machine-learning pipeline."""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import backtest, data, dsl, stats
from . import config as c

N_RANDOM = 500
_panel: dict = {}


def random_expr(rng: np.random.Generator) -> str:
    """A formula with no idea behind it, built from the same language the agent uses.

    Every term is centred on its own history or across coins. Without that, terms such as
    corr(x, x) or x * x are always positive and the "random" formula is buy-and-hold in disguise.
    """
    windows = [16, 96, 384, 672, 1344, 2880]
    base = ["ret", "funding", "btc_ret", "taker_buy / volume", "volume", "high / low"]

    def w():
        return int(rng.choice(windows))

    def term():
        x, y = (str(s) for s in rng.choice(base, 2, replace=False))
        kind = rng.integers(4)
        inner = [f"zscore({x}, {w()})", f"zscore(mean({x}, {w()}), {w()})",
                 f"zscore(corr({x}, {y}, {w()}), {w()})", f"demean(zscore(sum({x}, {w()}), {w()}))"][kind]
        return f"{rng.choice(['', '-'])}{inner}"

    return f"tanh({' + '.join(term() for _ in range(rng.integers(1, 4)))})"


def _init() -> None:
    _panel.update(data.load(include_holdout=True))
    _panel["market"] = buy_and_hold(_panel)


def buy_and_hold(panel: dict[str, pd.DataFrame]) -> pd.Series:
    """Daily return of holding all five coins, equally weighted."""
    return backtest.run(dsl.evaluate("close * 0 + 1", panel), panel, 96).daily()


def _score(job: tuple[str, int]) -> dict:
    expr, rebalance = job
    d = backtest.run(dsl.evaluate(expr, _panel), _panel, rebalance).daily()
    dev, out = d[d.index < c.HOLDOUT_START], d[d.index >= c.HOLDOUT_START]
    return {"expr": expr, "rebalance": rebalance, "dev": stats.sharpe(dev), "holdout": stats.sharpe(out),
            "market_corr": dev.corr(_panel["market"]),
            "naive_p": stats.deflated_sharpe(dev, 1, [])}


def random_null() -> None:
    rng = np.random.default_rng(42)
    jobs = [(random_expr(rng), int(rng.choice([32, 96]))) for _ in range(N_RANDOM)]
    with ProcessPoolExecutor(max(1, min(6, (os.cpu_count() or 2) - 2)), initializer=_init) as pool:
        df = pd.DataFrame(pool.map(_score, jobs, chunksize=5))
    df.round(4).to_csv(c.RESULTS / "random_null.csv", index=False)
    top = df.nlargest(10, "dev")
    print(f"{N_RANDOM} random formulas. Best development Sharpe {df.dev.max():.2f}; "
          f"{(df.naive_p > 0.95).sum()} look significant if you ignore how many were tried.")
    print(f"Top 10: average Sharpe {top.dev.mean():.2f} in development, {top.holdout.mean():.2f} on the holdout. "
          f"Average correlation with buy-and-hold: {top.market_corr.mean():.2f}.")


def features(p: dict[str, pd.DataFrame]) -> pd.DataFrame:
    exprs = {f"ret_{n}": f"sum(ret, {n}) / std(ret, 2880)" for n in (1, 4, 16, 96, 672, 2880)}
    exprs |= {f"flow_{n}": f"sum(2 * taker_buy - volume, {n}) / sum(volume, {n})" for n in (4, 96, 672)}
    exprs |= {f"vol_{n}": f"std(ret, {n}) / std(ret, 2880)" for n in (16, 96, 672)}
    exprs |= {"volume": "zscore(volume, 672)", "funding": "funding * 10000", "funding_z": "zscore(funding, 2880)",
              "btc_16": "sum(btc_ret, 16) / std(ret, 2880)", "rel_96": "demean(sum(ret, 96)) / std(ret, 2880)",
              "hour": "hour"}
    return pd.DataFrame({k: dsl.evaluate(e, p).stack(future_stack=True) for k, e in exprs.items()}).astype("float32")


def ml_baseline(horizon: int = 32) -> None:
    """Gradient boosting refitted every six months on all earlier data, predicting the next 8 hours.

    Labels that overlap the prediction window are purged. A position is taken in proportion to the
    predicted return over the round-trip cost, so the model has to believe a trade pays for itself.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor

    p = data.load(include_holdout=True)
    x = features(p)
    y = (p["open"].shift(-1 - horizon) / p["open"].shift(-1) - 1).stack(future_stack=True).astype("float32")
    t = x.index.get_level_values(0)
    on_clock = ((t - pd.Timestamp(0)) // pd.Timedelta(minutes=c.BAR_MINUTES) + 1) % 4 == 0  # hourly samples
    pred = pd.Series(np.nan, x.index)
    edges = pd.date_range("2022-01-01", t[-1] + pd.Timedelta(days=183), freq="6MS")
    for start, end in zip(edges[:-1], edges[1:], strict=True):
        purge = start - pd.Timedelta(minutes=c.BAR_MINUTES * (horizon + 2))
        train = (t < purge) & on_clock & y.notna().to_numpy()
        test = (t >= start) & (t < end)
        if not test.any():
            continue
        model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
                                              min_samples_leaf=500, l2_regularization=1.0, random_state=0)
        lo, hi = y[train].quantile([0.005, 0.995])
        pred[test] = model.fit(x[train], y[train].clip(lo, hi)).predict(x[test])
    signal = pred.unstack()[c.SYMBOLS] / (2 * c.COST_BPS / 1e4)
    res = backtest.run(signal, p, horizon).since("2022-01-01")
    ic = pred.corr(y, method="spearman")
    d, gross = res.daily(), res.daily(0.0)
    out = {"rank_ic": round(float(ic), 4)}
    for name, m in (("development_2022_2024", d.index < c.HOLDOUT_START), ("holdout", d.index >= c.HOLDOUT_START)):
        lo, hi = stats.bootstrap_ci(d[m])
        out[name] = {"sharpe_net": round(stats.sharpe(d[m]), 2),
                     "sharpe_before_costs": round(stats.sharpe(gross[m]), 2),
                     "sharpe_ci95": [round(lo, 2), round(hi, 2)]}
    (c.RESULTS / "ml_baseline.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
