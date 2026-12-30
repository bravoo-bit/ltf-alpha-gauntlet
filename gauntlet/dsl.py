"""A small, closed expression language for signals.

The model never submits Python. It submits an expression that is parsed, checked against a
whitelist and interpreted here. Every operator only looks backwards, so look-ahead bias
cannot be expressed, and there is nothing to sandbox.
"""
from __future__ import annotations

import ast

import numpy as np
import pandas as pd

MAX_WINDOW = 2880  # 30 days of 15-minute bars
MAX_NODES = 80
FIELDS = ("open", "high", "low", "close", "volume", "taker_buy", "funding", "ret", "btc_ret", "hour", "weekday")


class DSLError(ValueError):
    """The expression is not valid in the signal language."""


def _roll(x, n):
    return x.rolling(n, min_periods=n)


def _zscore(x, n):
    return (x - _roll(x, n).mean()) / _roll(x, n).std().replace(0.0, np.nan)


def _corr(x, y, n):
    mx, my = _roll(x, n).mean(), _roll(y, n).mean()
    cov = _roll(x * y, n).mean() - mx * my
    vx, vy = _roll(x * x, n).mean() - mx**2, _roll(y * y, n).mean() - my**2
    return (cov / np.sqrt(vx.clip(lower=0) * vy.clip(lower=0)).replace(0.0, np.nan)).clip(-1, 1)


# name -> (implementation, number of series arguments, takes a trailing window)
FUNCS = {
    "delay": (lambda x, n: x.shift(n), 1, True),
    "delta": (lambda x, n: x - x.shift(n), 1, True),
    "mean": (lambda x, n: _roll(x, n).mean(), 1, True),
    "std": (lambda x, n: _roll(x, n).std(), 1, True),
    "sum": (lambda x, n: _roll(x, n).sum(), 1, True),
    "max": (lambda x, n: _roll(x, n).max(), 1, True),
    "min": (lambda x, n: _roll(x, n).min(), 1, True),
    "ema": (lambda x, n: x.ewm(span=n, min_periods=n).mean(), 1, True),
    "zscore": (_zscore, 1, True),
    "corr": (_corr, 2, True),
    "sign": (np.sign, 1, False),
    "abs": (np.abs, 1, False),
    "log": (lambda x: np.log(x.where(x > 0)), 1, False),
    "tanh": (np.tanh, 1, False),
    "demean": (lambda x: x.sub(x.mean(axis=1), axis=0), 1, False),  # across symbols, same bar
    "where": (lambda cond, a, b: a.where(cond > 0, b).where(cond.notna()), 3, False),
}
BINOPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
          ast.Div: lambda a, b: a / b.replace(0.0, np.nan)}
COMPARE = {ast.Gt: lambda a, b: a > b, ast.Lt: lambda a, b: a < b}


def _env(p: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    env = {k: p[k] for k in ("open", "high", "low", "close", "volume", "taker_buy", "funding")}
    env["ret"] = np.log(p["close"]).diff()

    def broadcast(v):
        v = np.asarray(v, dtype=float)
        return pd.DataFrame(np.repeat(v[:, None], p["close"].shape[1], axis=1), p["close"].index, p["close"].columns)

    env["btc_ret"] = broadcast(env["ret"]["BTCUSDT"])
    env["hour"] = broadcast(p["close"].index.hour)
    env["weekday"] = broadcast(p["close"].index.day_of_week)
    return env


def parse(expr: str) -> ast.Expression:
    """Parse and validate. Raises DSLError with a message the model can act on."""
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        raise DSLError(f"syntax error: {e}") from None
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES * 2:
        raise DSLError("expression too long; prefer something simple enough to explain")
    _check(tree.body)
    return tree


def _check(n: ast.AST) -> None:
    if isinstance(n, ast.Constant):
        if type(n.value) not in (int, float):
            raise DSLError("only numeric constants are allowed")
    elif isinstance(n, ast.Name):
        if n.id not in FIELDS:
            raise DSLError(f"unknown field '{n.id}'; available: {', '.join(FIELDS)}")
    elif isinstance(n, ast.BinOp) and type(n.op) in BINOPS:
        _check(n.left)
        _check(n.right)
    elif isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
        _check(n.operand)
    elif isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in COMPARE:
        _check(n.left)
        _check(n.comparators[0])
    elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
        name = n.func.id
        if name not in FUNCS:
            raise DSLError(f"unknown function '{name}'; available: {', '.join(FUNCS)}")
        _, series, window = FUNCS[name]
        if len(n.args) != series + window:
            raise DSLError(f"{name} takes {series + window} arguments")
        for a in n.args[:series]:
            _check(a)
        if window:
            w = n.args[-1]
            if not (isinstance(w, ast.Constant) and type(w.value) is int and 1 <= w.value <= MAX_WINDOW):
                raise DSLError(f"the window of {name} must be a whole number from 1 to {MAX_WINDOW}")
    else:
        raise DSLError(f"'{type(n).__name__}' is not allowed in a signal")


def evaluate(expr: str, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Value of the expression at each bar's close, using data up to that close only."""
    tree, env = parse(expr), _env(panel)
    like = panel["close"]

    def run(n):
        if isinstance(n, ast.Constant):
            return pd.DataFrame(float(n.value), like.index, like.columns)
        if isinstance(n, ast.Name):
            return env[n.id]
        if isinstance(n, ast.BinOp):
            return BINOPS[type(n.op)](run(n.left), run(n.right))
        if isinstance(n, ast.UnaryOp):
            return -run(n.operand)
        if isinstance(n, ast.Compare):
            a, b = run(n.left), run(n.comparators[0])
            return COMPARE[type(n.ops[0])](a, b).astype(float).where(a.notna() & b.notna())
        fn, series, window = FUNCS[n.func.id]
        args = [run(a) for a in n.args[:series]]
        return fn(*args, n.args[-1].value) if window else fn(*args)

    with np.errstate(all="ignore"):
        return run(tree.body).replace([np.inf, -np.inf], np.nan)
