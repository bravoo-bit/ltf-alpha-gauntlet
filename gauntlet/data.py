"""Download Binance USD-M perpetual futures bars and funding, verify checksums, build aligned panels."""
from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from . import config as c

BASE = "https://data.binance.vision/data/futures/um/monthly"
FIELDS = ["open", "high", "low", "close", "volume", "taker_buy"]
KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
              "quote_volume", "count", "taker_buy", "taker_buy_quote", "ignore"]


def _get(url: str) -> bytes:
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except OSError:
            if attempt == 2:
                raise
    raise AssertionError("unreachable")


def _fetch(path: str) -> bytes:
    """Return the CSV inside a monthly zip, cached on disk after its SHA-256 has been verified."""
    local = c.DATA / "raw" / path.rsplit("/", 1)[1]
    if not local.exists():
        blob = _get(f"{BASE}/{path}")
        expected = _get(f"{BASE}/{path}.CHECKSUM").split()[0].decode()
        if hashlib.sha256(blob).hexdigest() != expected:
            raise ValueError(f"checksum mismatch: {path}")
        tmp = local.with_suffix(".part")
        tmp.write_bytes(blob)
        tmp.replace(local)
    with zipfile.ZipFile(local) as z:
        return z.read(z.namelist()[0])


def _csv(raw: bytes, names: list[str]) -> pd.DataFrame:
    """Older files have no header row, newer ones do."""
    header = 0 if raw[:1].isalpha() else None
    return pd.read_csv(io.BytesIO(raw), header=header, names=names)


def _symbol(sym: str, months: list[str], pool: ThreadPoolExecutor) -> pd.DataFrame:
    kl = pool.map(_fetch, [f"klines/{sym}/{c.BAR_MINUTES}m/{sym}-{c.BAR_MINUTES}m-{m}.zip" for m in months])
    bars = pd.concat([_csv(b, KLINE_COLS) for b in kl])
    bars.index = pd.to_datetime(bars["open_time"], unit="ms")
    fr = pool.map(_fetch, [f"fundingRate/{sym}/{sym}-fundingRate-{m}.zip" for m in months])
    fund = pd.concat([_csv(b, ["t", "hours", "rate"]) for b in fr])
    fund.index = pd.to_datetime(fund["t"], unit="ms").dt.floor(f"{c.BAR_MINUTES}min")
    out = bars[FIELDS].astype(float)
    out = out[~out.index.duplicated()]
    out["funding_event"] = fund.groupby(level=0)["rate"].sum()
    return out


def build() -> None:
    (c.DATA / "raw").mkdir(parents=True, exist_ok=True)
    months = [str(p) for p in pd.period_range(c.FIRST_MONTH, c.LAST_MONTH, freq="M")]
    with ThreadPoolExecutor(16) as pool:
        frames = {s: _symbol(s, months, pool) for s in c.SYMBOLS}
    grid = pd.date_range(min(f.index[0] for f in frames.values()),
                         max(f.index[-1] for f in frames.values()), freq=f"{c.BAR_MINUTES}min")
    panel = pd.concat({s: f.reindex(grid) for s, f in frames.items()}, axis=1).swaplevel(axis=1)
    panel.to_parquet(c.DATA / "panel.parquet")
    missing = panel["close"].isna().sum()
    print(f"{len(grid):,} bars x {len(c.SYMBOLS)} symbols, {grid[0]} to {grid[-1]}")
    print("missing bars:", missing.to_dict())


def clean(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Panel -> {field: time x symbol}. Gaps become flat, zero-volume bars; only past values fill them."""
    close = panel["close"].ffill()
    out = {"close": close}
    for f in ("open", "high", "low"):
        out[f] = panel[f].fillna(close)
    for f in ("volume", "taker_buy"):
        out[f] = panel[f].fillna(0.0)
    out["funding_event"] = panel["funding_event"].fillna(0.0)
    out["funding"] = panel["funding_event"].ffill()
    return {k: v[c.SYMBOLS] for k, v in out.items()}


def load(include_holdout: bool = False) -> dict[str, pd.DataFrame]:
    path = c.DATA / "panel.parquet"
    if not path.exists():
        raise SystemExit("No data yet. Run: python -m gauntlet data")
    panel = pd.read_parquet(path)
    if not include_holdout:
        panel = panel[panel.index < c.HOLDOUT_START]
    return clean(panel)
