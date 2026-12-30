"""Performance statistics that account for how many things were tried."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

DAYS = 365
EULER = 0.5772156649015329


def sharpe(daily: pd.Series) -> float:
    """Annualised Sharpe ratio of daily returns."""
    sd = daily.std()
    return float(daily.mean() / sd * np.sqrt(DAYS)) if sd > 1e-12 else 0.0


def max_drawdown(daily: pd.Series) -> float:
    eq = daily.cumsum()
    return float((eq - eq.cummax().clip(lower=0)).min())


def expected_max_sharpe(n_trials: int, sr_var: float) -> float:
    """Sharpe the best of n skill-less trials would show on average (same units as sqrt(sr_var))."""
    if n_trials < 2:
        return 0.0
    z = (1 - EULER) * norm.ppf(1 - 1 / n_trials) + EULER * norm.ppf(1 - 1 / (n_trials * np.e))
    return float(np.sqrt(sr_var) * z)


def deflated_sharpe(daily: pd.Series, n_trials: int, trial_sharpes: list[float]) -> float:
    """Probability that the true Sharpe is above zero once selection among n trials is priced in.

    Bailey and Lopez de Prado (2014). The variance across trials is floored at the sampling
    variance 1/T, so a handful of near-identical trials cannot make the hurdle vanish.
    """
    t = len(daily)
    if daily.std() <= 1e-12:
        return 0.0
    sr = sharpe(daily) / np.sqrt(DAYS)
    var = np.var(np.array(trial_sharpes) / np.sqrt(DAYS), ddof=1) if len(trial_sharpes) > 1 else 0.0
    hurdle = expected_max_sharpe(n_trials, max(float(var), 1 / t))
    denom = np.sqrt(max(1 - skew(daily) * sr + (kurtosis(daily, fisher=False) - 1) / 4 * sr**2, 1e-12))
    return float(norm.cdf((sr - hurdle) * np.sqrt(t - 1) / denom))


def bootstrap_ci(daily: pd.Series, block: int = 10, n: int = 5000, seed: int = 0) -> tuple[float, float]:
    """95% interval for the annualised Sharpe from a circular block bootstrap."""
    x, rng = daily.to_numpy(), np.random.default_rng(seed)
    starts = rng.integers(0, len(x), (n, int(np.ceil(len(x) / block))))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n, -1)[:, :len(x)] % len(x)
    s = x[idx]
    sr = s.mean(axis=1) / np.maximum(s.std(axis=1, ddof=1), 1e-12) * np.sqrt(DAYS)
    return float(np.quantile(sr, 0.025)), float(np.quantile(sr, 0.975))
