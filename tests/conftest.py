import numpy as np
import pandas as pd
import pytest

from gauntlet import config as c


@pytest.fixture
def panel():
    """Synthetic random-walk market with the same shape as the real one."""
    rng, n = np.random.default_rng(1), 6000
    idx = pd.date_range("2024-01-01", periods=n, freq="15min")

    def df(x):
        return pd.DataFrame(x, idx, c.SYMBOLS)

    close = df(100 * np.exp(np.cumsum(rng.normal(0, 0.003, (n, 5)), axis=0)))
    open_ = close.shift(1).fillna(100.0)
    vol = df(rng.lognormal(3, 1, (n, 5)))
    event = df(np.where((np.arange(n) % 32 == 0)[:, None], rng.normal(1e-4, 1e-4, (n, 5)), 0.0))
    return {"open": open_, "close": close, "high": np.maximum(open_, close) * 1.001,
            "low": np.minimum(open_, close) * 0.999, "volume": vol, "taker_buy": vol * rng.uniform(0, 1, (n, 5)),
            "funding_event": event, "funding": event.where(event != 0).ffill()}
