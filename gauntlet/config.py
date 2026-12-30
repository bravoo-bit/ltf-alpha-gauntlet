"""Research protocol. Fixed before the first trial; changing it invalidates the ledger."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
LEDGER = RESULTS / "ledger.jsonl"

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"]
FIRST_MONTH, LAST_MONTH = "2021-01", "2026-11"
BAR_MINUTES = 15
BARS_PER_DAY = 24 * 60 // BAR_MINUTES
HOLDOUT_START = "2025-01-01"  # nothing at or after this is visible during research

COST_BPS = 6.0  # per unit of turnover: 5 bps taker fee + 1 bp slippage
REBALANCE_CHOICES = (1, 4, 16, 32, 96)  # bars between position updates
MAX_FINALISTS = 3

# Gates, all measured on the development period, net of costs and funding
MIN_DSR = 0.95           # deflated Sharpe ratio, given every trial in the ledger
MIN_POSITIVE_YEARS = 3   # of 4
MIN_POSITIVE_SYMBOLS = 4  # of 5
STRESS_COST_MULT = 2.0   # must still make money at twice the cost
