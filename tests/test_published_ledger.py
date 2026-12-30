from gauntlet import dsl
from gauntlet.research import Ledger


def test_published_ledger_is_intact():
    ledger = Ledger()  # raises if any record was edited or dropped
    assert ledger.holdout is ledger.records[-1]
    for t in ledger.trials:
        dsl.parse(t["expr"])
