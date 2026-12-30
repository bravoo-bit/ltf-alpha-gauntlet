"""Record real liquidation levels. No signal uses them: they are collected so they can be tested later.

Hyperliquid publishes every account's positions, so the levels are facts, but only for the ~400 large or active accounts
read here. Only totals per price are stored, never addresses. OKX publishes the liquidations that already happened.
"""
# ruff: noqa: E501
import csv
import json
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

HL = "https://api.hyperliquid.xyz/info"
BOARD = "https://stats-data.hyperliquid.xyz/Mainnet/leaderboard"
OKX = "https://www.okx.com/api/v5/public/liquidation-orders?instType=SWAP&state=filled&limit=100&uly="
CONTRACT = {"BTC": .01, "ETH": .1}      # coins per OKX contract
BIN = .005                              # levels are grouped every 0.5%


def ask(url, body=None):
    head = {"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"}
    for attempt in range(3):
        try:
            q = urllib.request.Request(url, json.dumps(body).encode() if body else None, head)
            return json.load(urllib.request.urlopen(q, timeout=20))
        except OSError:
            if attempt == 2:
                raise
            time.sleep(3)


def accounts(n=200):
    """The n largest accounts plus the n most active of the week."""
    rows = ask(BOARD)["leaderboardRows"]
    volume = {r["ethAddress"]: float(dict(r["windowPerformances"])["week"]["vlm"]) for r in rows}
    size = sorted(rows, key=lambda r: -float(r["accountValue"]))[:n]
    return list({r["ethAddress"] for r in size} | set(sorted(volume, key=volume.get, reverse=True)[:n]))


def group(positions, price):
    """[(size, value, liquidation price)] -> {(side, level): dollars} within 30% of the price."""
    out = defaultdict(float)
    for size, value, liq in positions:
        if liq and abs(liq / price - 1) < .3:
            level = price * (1 + round((liq / price - 1) / BIN) * BIN)
            out["long" if size > 0 else "short", round(level, 2)] += value
    return dict(out)


def levels(folder, prices, now):
    """Read the accounts, append grouped levels to disk and return them by coin."""
    def one(address):
        try:
            state = ask(HL, {"type": "clearinghouseState", "user": address})
        except OSError:
            return None
        return [(p["coin"], float(p["szi"]), float(p["positionValue"]), float(p["liquidationPx"] or 0))
                for p in (a["position"] for a in state["assetPositions"]) if p["coin"] in prices]
    with ThreadPoolExecutor(4) as pool:                 # stays under the public rate limit
        got = list(pool.map(one, accounts()))
    read = [g for g in got if g is not None]
    meta, ctx = ask(HL, {"type": "metaAndAssetCtxs"})
    interest = {u["name"]: float(c["openInterest"]) * float(c["markPx"]) for u, c in zip(meta["universe"], ctx, strict=True)}
    out = {}
    with (folder / "puntos_calientes.csv").open("a", newline="") as f:
        w = csv.writer(f)
        for coin, price in prices.items():
            pos = [p[1:] for g in read for p in g if p[0] == coin]
            g = group(pos, price)
            w.writerows([f"{now:%Y-%m-%d %H:%M}", coin, side, level, round(usd)] for (side, level), usd in sorted(g.items()))
            out[coin] = dict(at=int(now.timestamp() * 1000), accounts=len(read), positions=len(pos),
                             share=sum(p[1] for p in pos) / 2 / interest[coin],
                             levels=[[level, side, round(usd)] for (side, level), usd in sorted(g.items())])
    return out


def liquidations(folder, last):
    """Append new OKX liquidations; `last` maps coin -> latest timestamp stored, and is updated."""
    with (folder / "liquidaciones_okx.csv").open("a", newline="") as f:
        w = csv.writer(f)
        for coin, unit in CONTRACT.items():
            rows = [x for z in ask(f"{OKX}{coin}-USDT")["data"] for x in z["details"] if int(x["ts"]) > last.get(coin, 0)]
            for x in sorted(rows, key=lambda x: int(x["ts"])):
                side = "short" if x["side"] == "buy" else "long"    # a liquidated short is bought back
                w.writerow([x["ts"], coin, side, x["bkPx"], round(float(x["sz"]) * unit * float(x["bkPx"]))])
            if rows:
                last[coin] = max(int(x["ts"]) for x in rows)
