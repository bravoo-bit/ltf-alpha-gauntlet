"""Vectorised backtest of target positions on perpetual futures.

Timing: a signal uses data up to the close of bar t, trades at the open of bar t+1 and earns
open-to-open returns. Costs are charged on every change in position, funding on every settlement.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as c


@dataclass
class Result:
    gross: pd.DataFrame     # time x symbol, price return on the position
    funding: pd.DataFrame   # time x symbol, positive = received
    turnover: pd.DataFrame  # time x symbol, absolute change in position

    def net(self, cost_bps: float = c.COST_BPS) -> pd.DataFrame:
        return self.gross + self.funding - self.turnover * cost_bps / 1e4

    def daily(self, cost_bps: float = c.COST_BPS) -> pd.Series:
        """Daily return of an equal-weighted book whose gross exposure never exceeds 100%."""
        return self.net(cost_bps).mean(axis=1).resample("1D").sum()

    def since(self, start: str) -> Result:
        return Result(*(x[x.index >= start] for x in (self.gross, self.funding, self.turnover)))


def positions(signal: pd.DataFrame, rebalance: int) -> pd.DataFrame:
    """Clip to [-1, 1] and only update every `rebalance` bars, on a clock tied to UTC time."""
    pos = signal.clip(-1, 1).fillna(0.0)
    if rebalance > 1:
        bar = (pos.index - pd.Timestamp(0)) // pd.Timedelta(minutes=c.BAR_MINUTES)
        # the update is decided at a bar's close, so the last bar of each block sets the position
        pos = pos[np.asarray((bar + 1) % rebalance == 0)].reindex(pos.index).ffill().fillna(0.0)
    return pos


def run(signal: pd.DataFrame, panel: dict[str, pd.DataFrame], rebalance: int) -> Result:
    pos = positions(signal, rebalance)
    fwd = (panel["open"].shift(-2) / panel["open"].shift(-1) - 1).fillna(0.0)
    paid = panel["funding_event"].shift(-2).fillna(0.0)  # settled at the end of the holding interval
    return Result(gross=pos * fwd, funding=-pos * paid, turnover=pos.diff().fillna(pos).abs())
