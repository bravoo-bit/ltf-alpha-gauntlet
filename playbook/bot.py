"""Sends the watcher's signals to Hyperliquid's TEST network. Fictitious money only: it cannot reach the real one.

python playbook/bot.py setup     connect a test account (the key goes to the macOS Keychain, never to a file)
python playbook/bot.py check     show the account and what the bot believes it holds
python playbook/bot.py stop      close everything, cancel every order and stay out
python playbook/bot.py resume    allow new trades again
python playbook/watch.py --loop --bot     run it

Each trade ("leg") has its own stop resting on the exchange, so it stays protected if this computer sleeps. Profits are
taken by the bot at its next check, up to five minutes later. Hyperliquid nets everything into one position per coin, so
the legs must always add up to it. If they do not, or the day loses more than DAY_LOSS, the bot closes everything and
waits for a person. Use an account for this bot alone.
"""
import csv
import fcntl
import json
import math
import subprocess
import sys
import time
from contextlib import contextmanager

import pandas as pd
from watch import LATE, LIVE, NAMES, api, notify, num, save

URL = "https://api.hyperliquid-testnet.xyz"
SERVICE = "hyperliquid-testnet"
COINS = ("BTC", "ETH")
DAY_LOSS = .04       # of the starting account; the worst simulated day was 3.1%
MAX_SIZE = 3         # open positions together, in times the starting account
MIN_ORDER = 12       # dollars; the exchange refuses less than 10
SLIP = .01


class Rejected(Exception):
    """The exchange answered no."""


class Testnet:
    """The few exchange calls the bot needs."""

    def __init__(self, address, key):
        from eth_account import Account
        from hyperliquid.exchange import Exchange
        from hyperliquid.info import Info
        no_spot = {"universe": [], "tokens": []}
        self.address = address
        self.info = Info(URL, skip_ws=True, spot_meta=no_spot, timeout=20)
        self.ex = Exchange(Account.from_key(key), URL, account_address=address, spot_meta=no_spot, timeout=20)
        self.digits = {c: self.info.asset_to_sz_decimals[self.info.name_to_asset(c)] for c in COINS}

    def lot(self, coin, size):
        k = 10 ** self.digits[coin]
        return math.floor(size * k + 1e-6) / k

    def price(self, coin, px):
        return round(float(f"{px:.5g}"), 6 - self.digits[coin])

    def equity(self):
        return float(self.info.user_state(self.address)["marginSummary"]["accountValue"])

    def positions(self):
        rows = self.info.user_state(self.address)["assetPositions"]
        return {r["position"]["coin"]: float(r["position"]["szi"]) for r in rows}

    def mid(self, coin):
        return float(self.info.all_mids()[coin])

    def orders(self):
        return {o["oid"]: o["coin"] for o in self.info.frontend_open_orders(self.address)}

    def filled(self, oid):
        rows = [f for f in self.info.user_fills(self.address) if f["oid"] == oid]
        size = sum(float(f["sz"]) for f in rows)
        return size, sum(float(f["sz"]) * float(f["px"]) for f in rows) / size if size else 0.0

    def _send(self, *a, **k):
        r = self.ex.order(*a, **k)
        if r["status"] != "ok":
            raise Rejected(r["response"])
        s = r["response"]["data"]["statuses"][0]
        if "error" in s:
            raise Rejected(s["error"])
        return s

    def market(self, coin, buy, size, reduce=False):
        """Immediate order within SLIP of the mid price. Returns size filled and average price."""
        px = self.price(coin, self.mid(coin) * (1 + SLIP if buy else 1 - SLIP))
        try:
            s = self._send(coin, buy, size, px, {"limit": {"tif": "Ioc"}}, reduce_only=reduce)
        except Rejected as err:
            if "could not immediately match" in str(err):
                return 0.0, 0.0
            raise
        return float(s["filled"]["totalSz"]), float(s["filled"]["avgPx"])

    def stop(self, coin, buy, size, px):
        """Stop order resting on the exchange. Returns its id."""
        worst = self.price(coin, px * (1.05 if buy else .95))
        s = self._send(coin, buy, size, worst, {"trigger": {"isMarket": True, "triggerPx": px, "tpsl": "sl"}})
        if "resting" not in s:
            raise Rejected(f"stop not resting: {s}")
        return s["resting"]["oid"]

    def cancel(self, coin, oid):
        self.ex.cancel(coin, oid)      # if it fails, the next check finds the stray order and cancels it


class Bot:
    def __init__(self, ex, folder=LIVE, tell=notify, ref=None, wait=2):
        self.ex, self.folder, self.tell, self.wait = ex, folder, tell, wait
        self.ref = ref or (lambda coin: float(api(f"ticker/price?symbol={coin}USDT")["price"]))
        self.halt = folder / "STOP"

    @contextmanager
    def state(self):
        """One process at a time: the stop command may arrive in the middle of a check."""
        with (self.folder / "bot.lock").open("w") as h:
            fcntl.flock(h, fcntl.LOCK_EX)
            f = self.folder / "bot_state.json"
            if f.exists():
                self.s = json.loads(f.read_text())
            else:
                self.s = {"base": self.ex.equity(), "day": "", "legs": {}}
                if self.s["base"] < 100:
                    raise SystemExit("La cuenta de pruebas tiene menos de 100 $. Pide antes fondos ficticios.")
            try:
                yield self.s
            finally:
                self.save()

    def save(self):
        save(self.folder / "bot_state.json", self.s)

    def log(self, event, key, size="", px="", note=""):
        f = self.folder / "bot.csv"
        new = not f.exists()
        with f.open("a", newline="") as h:
            w = csv.writer(h)
            if new:
                w.writerow("utc evento id tamano precio nota".split())
            w.writerow([f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M:%S}", event, key, size, px, note])

    def open(self):
        return [x for x in self.s["legs"].values() if x["status"] == "open"]

    def step(self, trades, now):
        """One check: settle stops that fired, look for trouble, follow open legs, take new signals."""
        with self.state() as s:
            if not self.halt.exists() and (why := self.trouble(now)):
                self.halt.write_text(why)
                self.tell("Bot parado", why)
            if self.halt.exists():
                self.flatten(self.halt.read_text() or "Parada manual")
            else:
                by = {x["id"]: x for x in trades}
                for leg in self.open():
                    self.follow(leg, by.get(leg["id"]))
                for x in trades:
                    if (x["paper"] and x["risk"] and not x["late"] and x["exit"] is None and not x["half"]
                            and now - x["t"] <= LATE and x["id"] not in s["legs"]):
                        self.enter(x)
            s["equity"], s["at"] = self.ex.equity(), f"{now:%Y-%m-%d %H:%M}"

    def trouble(self, now):
        s = self.s
        if not self.sync():
            return "La posición de la cuenta no cuadra con las operaciones del bot"
        value = self.ex.equity()
        if s["day"] != f"{now:%Y-%m-%d}":
            s["day"], s["day_equity"] = f"{now:%Y-%m-%d}", value
        if value <= s["day_equity"] - DAY_LOSS * s["base"]:
            return f"Pérdida del día superior al {DAY_LOSS:.0%}"
        return ""

    def sync(self):
        """Make the legs match the account. A stop that is no longer resting has fired, wholly, partly or not at all:
        whichever adds up to the real position is true. Asks again before giving up, as a stop can fire in between."""
        for attempt in range(3):
            if attempt:
                time.sleep(self.wait)
            orders, pos = self.ex.orders(), self.ex.positions()
            legs = self.open()
            gone = [x for x in legs if x["oid"] is not None and x["oid"] not in orders]
            fills = {x["id"]: self.ex.filled(x["oid"]) for x in gone}
            for hit in ({x["id"]: min(fills[x["id"]][0], x["size"]) for x in gone},
                        {x["id"]: x["size"] for x in gone}, {x["id"]: 0.0 for x in gone}):
                total = {c: sum(x["D"] * (x["size"] - hit.get(x["id"], 0)) for x in legs if x["coin"] == c)
                         for c in {*COINS, *pos}}
                if all(abs(total[c] - pos.get(c, 0)) < 1e-6 for c in total):
                    for x in gone:
                        x["oid"] = None
                        if hit[x["id"]]:
                            self.book(x, hit[x["id"]], fills[x["id"]][1] or x["stop"], "stop")
                    for x in self.s["legs"].values():
                        if x["status"] == "sending":          # interrupted before the order arrived
                            x["status"] = "skipped"
                    mine = {x["oid"] for x in legs}
                    for oid, coin in orders.items():
                        if oid not in mine:
                            self.ex.cancel(coin, oid)
                    return True
        return False

    def book(self, leg, size, px, why):
        """Write down that part of a leg was closed."""
        leg["size"] = self.ex.lot(leg["coin"], leg["size"] - size)
        leg["pnl"] += leg["D"] * (px - leg["entry"]) * size
        if not leg["size"]:
            leg["status"] = "closed"
        self.log(why, leg["id"], size, px)
        self.save()

    def close(self, leg, size, why):
        try:
            got, px = self.ex.market(leg["coin"], leg["D"] < 0, size)
        except Rejected as err:
            self.log("cierre rechazado", leg["id"], size, note=str(err))
            self.tell("Bot: cierre rechazado", f"{leg['id']}: {err}. Reintento en la próxima revisión.")
            return
        if got:
            self.book(leg, got, px, why)
        if not leg["size"] and leg["oid"] is not None:
            self.ex.cancel(leg["coin"], leg["oid"])
            leg["oid"] = None

    def guard(self, leg):
        """Rest a stop for the leg's exact size. The new one goes in before the old one comes out."""
        coin, D, old = leg["coin"], leg["D"], leg["oid"]
        if (self.ex.mid(coin) - leg["stop"]) * D <= 0:
            return self.close(leg, leg["size"], "stop cruzado")
        try:
            leg["oid"] = self.ex.stop(coin, D < 0, leg["size"], leg["stop"])
        except Rejected as err:
            self.log("stop rechazado", leg["id"], leg["size"], leg["stop"], str(err))
            self.tell("Bot: stop rechazado, cierro la operación", f"{leg['id']}: {err}")
            return self.close(leg, leg["size"], "sin stop")
        leg["guarded"] = leg["size"]
        self.save()
        if old is not None:
            self.ex.cancel(coin, old)

    def follow(self, leg, x):
        """Do on the exchange what the watcher has done on paper."""
        if x is None or x["exit"] is not None:
            return self.close(leg, leg["size"], "salida")
        if x["half"] and not leg["half"]:
            before = leg["size"]
            self.close(leg, self.ex.lot(leg["coin"], leg["first"] / 2), "mitad")
            leg["half"] = leg["size"] < before
        want = self.ex.price(leg["coin"], x["stop"] * leg["k"])
        better = (want - leg["stop"]) * leg["D"] > 0
        if better:
            leg["stop"] = want
        if better or leg["oid"] is None or leg["guarded"] != leg["size"]:
            self.guard(leg)

    def enter(self, x):
        coin, D, s = x["coin"][:3], x["D"], self.s
        mid = self.ex.mid(coin)
        k = mid / self.ref(coin)                        # both exchanges rarely agree to the dollar
        stop = self.ex.price(coin, x["stop"] * k)
        gap = (mid - stop) * D
        leg = dict(id=x["id"], coin=coin, D=D, setup=x["setup"], t=f"{x['t']:%Y-%m-%d %H:%M}", signal=x["entry"],
                   k=k, stop=stop, oid=None, guarded=0, half=False, pnl=0.0, entry=mid, size=0.0, first=0.0,
                   status="sending")
        s["legs"][x["id"]] = leg
        why = ""
        if abs(k - 1) > .03:
            why = "el precio de la red de pruebas se aleja más de un 3 % del real"
        elif gap < abs(x["entry"] - x["stop0"]) / 2:
            why = "el precio ya está demasiado cerca del stop"
        else:
            size = self.ex.lot(coin, s["base"] * x["risk"] / 100 / gap)
            held = sum(y["size"] * y["entry"] for y in self.open())
            if size * mid < MIN_ORDER * (2 if x["tps"] else 1):
                why = "la posición sería menor que el mínimo del exchange"
            elif held + size * mid > MAX_SIZE * s["base"]:
                why = f"superaría {MAX_SIZE} veces la cuenta"
        got = 0
        if not why:
            self.save()                                 # if the program dies now, the next check knows
            try:
                got, px = self.ex.market(coin, D > 0, size)
                why = "" if got else "sin contrapartida a menos de un 1 %"
            except Rejected as err:
                why = str(err)
        if not got:
            leg["status"] = "skipped"
            self.log("no entra", x["id"], note=why)
            return self.tell(f"Bot: no entra en {coin}", why)
        leg.update(size=got, first=got, entry=px, status="open")
        self.log("entrada", x["id"], got, px)
        self.guard(leg)
        self.tell(f"Bot (pruebas): {coin} {'LONG' if D > 0 else 'SHORT'} · {NAMES[x['setup']]}",
                  f"Entrada {num(px)} · Stop {num(leg['stop'])}")

    def flatten(self, why):
        """Close the real position, whatever the notes say, and leave no order behind."""
        for _ in range(3):
            left = {c: q for c, q in self.ex.positions().items() if q}
            orders = self.ex.orders()
            if not left and not orders:
                break
            for coin, q in left.items():
                try:
                    got, px = self.ex.market(coin, q < 0, abs(q), reduce=True)
                    self.log("cierre total", coin, got, px, why)
                    for leg in self.open():
                        if leg["coin"] == coin and got >= abs(q) - 1e-9:
                            self.book(leg, leg["size"], px, "cierre total")
                except Rejected as err:
                    self.log("cierre rechazado", coin, abs(q), note=str(err))
            for oid, coin in orders.items():
                self.ex.cancel(coin, oid)
            time.sleep(self.wait)
        else:
            self.tell("Bot: queda algo abierto", "No se ha podido cerrar todo. Ciérralo en app.hyperliquid-testnet.xyz")
            return False
        for leg in self.s["legs"].values():
            if leg["status"] in ("open", "sending"):
                leg["status"] = "closed"
            leg["oid"] = None
        return True


def role(agent):
    from hyperliquid.info import Info
    info = Info(URL, skip_ws=True, spot_meta={"universe": [], "tokens": []}, timeout=20)
    return info.post("/info", {"type": "userRole", "user": agent})


def connect():
    """The bot for the account saved by `setup`. Refuses a key that could move funds."""
    f = LIVE / "bot.json"
    key = subprocess.run(["security", "find-generic-password", "-a", "bot", "-s", SERVICE, "-w"], capture_output=True,
                         text=True, check=False).stdout.strip()
    if not f.exists() or not key:
        raise SystemExit("Falta conectar la cuenta de pruebas: python playbook/bot.py setup")
    from eth_account import Account
    address, agent = json.loads(f.read_text())["address"], Account.from_key(key).address
    if agent.lower() == address.lower():
        raise SystemExit("Esa es la clave principal de la cuenta. Crea una API wallet y usa la suya.")
    r = role(agent)
    if r.get("role") != "agent" or r["data"]["user"].lower() != address.lower():
        raise SystemExit("La red de pruebas no reconoce esa API wallet para esa cuenta. Revisa las dos direcciones.")
    return Bot(Testnet(address, key))


def main(cmd):
    LIVE.mkdir(exist_ok=True)
    if cmd == "setup":
        address = input("Dirección pública de tu cuenta de pruebas (0x…): ").strip()
        if len(address) != 42 or not address.startswith("0x"):
            raise SystemExit("Eso no parece una dirección: son 42 caracteres y empieza por 0x.")
        save(LIVE / "bot.json", {"address": address})
        print("Pega ahora la clave de la API wallet, dos veces. No se verá al escribir y se guarda en el Llavero.")
        subprocess.run(["security", "add-generic-password", "-U", "-a", "bot", "-s", SERVICE, "-w"], check=True)
        print(f"Conectado. Dinero ficticio en la cuenta: {num(connect().ex.equity())} $")
    elif cmd == "stop":
        halt = LIVE / "STOP"
        halt.write_text("Parada manual")                # first, so that a running watcher obeys even if this fails
        bot = connect()
        with bot.state():
            print("Todo cerrado. El bot no abrirá nada más." if bot.flatten("Parada manual") else "QUEDA ALGO ABIERTO.")
    elif cmd == "resume":
        (LIVE / "STOP").unlink(missing_ok=True)
        print("El bot puede volver a operar en la próxima revisión.")
    elif cmd == "check":
        bot = connect()
        print(f"Cuenta: {num(bot.ex.equity())} $ ficticios · Posiciones: {bot.ex.positions() or 'ninguna'}")
        with bot.state():
            for x in bot.open():
                print(f"{x['id']}: {x['size']} a {num(x['entry'])}, stop {num(x['stop'])}")
        print("PARADO: " + bot.halt.read_text() if bot.halt.exists() else "En marcha.")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
