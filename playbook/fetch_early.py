"""BTC and ETH 15-minute spot bars, August 2017 to December 2020, from Binance's public archive (checksums verified)."""
import hashlib
import io
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://data.binance.vision/data/spot/monthly/klines"


def get(url: str) -> bytes:
    for attempt in range(4):
        try:
            return urllib.request.urlopen(url, timeout=30).read()
        except OSError:
            if attempt == 3:
                raise
    raise AssertionError


def month(job: tuple[str, str]) -> pd.DataFrame:
    sym, m = job
    url = f"{BASE}/{sym}/15m/{sym}-15m-{m}.zip"
    blob = get(url)
    if hashlib.sha256(blob).hexdigest() != get(url + ".CHECKSUM").decode().split()[0]:
        raise ValueError(f"bad checksum {sym} {m}")
    z = zipfile.ZipFile(io.BytesIO(blob))
    x = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=range(6), names=["t", *"ohlcv"])
    x.index = pd.to_datetime(x.pop("t"), unit="ms")
    return x.assign(s=sym)


if __name__ == "__main__":
    months = [str(p) for p in pd.period_range("2017-08", "2020-12", freq="M")]
    with ThreadPoolExecutor(16) as pool:
        x = pd.concat(pool.map(month, [(s, m) for s in ("BTCUSDT", "ETHUSDT") for m in months]))
    x.to_parquet(ROOT / "data" / "early.parquet")
    print(x.groupby("s").agg(n=("c", "size"), first=("c", lambda c: c.index[0]), last=("c", lambda c: c.index[-1])))
