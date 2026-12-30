"""5-minute bars from Binance's archive, checksums verified: python playbook/fetch_5m.py NAME spot|um FROM TO SYM.."""
import sys
from concurrent.futures import ThreadPoolExecutor

import fetch_early as fe
import pandas as pd

BASES = {"spot": "https://data.binance.vision/data/spot/monthly/klines",
         "um": "https://data.binance.vision/data/futures/um/monthly/klines"}


def month(job):
    base, sym, m = job
    url = f"{base}/{sym}/5m/{sym}-5m-{m}.zip"
    blob = fe.get(url)
    if fe.hashlib.sha256(blob).hexdigest() != fe.get(url + ".CHECKSUM").decode().split()[0]:
        raise ValueError(f"bad checksum {sym} {m}")
    z = fe.zipfile.ZipFile(fe.io.BytesIO(blob))
    raw = z.read(z.namelist()[0])
    x = pd.read_csv(fe.io.BytesIO(raw), header=0 if raw[:1].isalpha() else None)
    x = x.iloc[:, :6].set_axis(["t", *"ohlcv"], axis=1)
    t = x.pop("t")
    x.index = pd.to_datetime(t, unit="us" if t.iloc[0] > 1e14 else "ms")
    return x.astype(float).assign(s=sym)


if __name__ == "__main__":
    name, kind, a, b, *syms = sys.argv[1:]
    months = [str(p) for p in pd.period_range(a, b, freq="M")]
    with ThreadPoolExecutor(12) as pool:
        x = pd.concat(pool.map(month, [(BASES[kind], s, m) for s in syms for m in months]))
    x.to_parquet(fe.ROOT / f"data/{name}.parquet")
    print(name, x.groupby("s").c.agg(["size", lambda c: c.index[0], lambda c: c.index[-1]]))
