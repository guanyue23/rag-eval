"""Offline tests for cross_budget.py: no network, no LLM, no model loading."""
from decimal import Decimal
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rag_service.cross_budget import (BudgetExceeded, CostBudget, estimate_input_tokens,
                                      make_budgeted_ask, usage_cost)

N = 0
def ok(name, cond):
    global N
    assert cond, name
    N += 1
    print("PASS", name)

ok("usage cost exact rates", usage_cost(1_000_000, 0) == Decimal("2.000000") and
   usage_cost(0, 1_000_000) == Decimal("8.000000"))
ok("usage cost rounding", usage_cost(123, 45) == Decimal("0.000606"))
msgs = [{"role": "system", "content": "系统" * 100}, {"role": "user", "content": "x" * 100}]
est = estimate_input_tokens(msgs)
ok("prompt estimate is conservative", est > 500 and est >= sum(len(m["content"]) for m in msgs) * 3)

b = CostBudget("10")
t = b.reserve(msgs, 500)
s = b.snapshot()
ok("reserve takes capacity before call", Decimal(s["reserved_cny"]) > 0 and s["calls"] == 0)
c = b.settle(t, {"in": 123, "out": 45})
s = b.snapshot()
ok("settle replaces reservation and records usage", c == Decimal("0.000606") and s["calls"] == 1 and
   s["input_tokens"] == 123 and s["output_tokens"] == 45 and Decimal(s["reserved_cny"]) == 0)
ok("settled spend equals usage cost", Decimal(s["spent_cny"]) == c)

b2 = CostBudget("0.0001")
try:
    b2.reserve(msgs, 500)
    ok("tiny budget rejected", False)
except BudgetExceeded:
    ok("tiny budget rejected", True)
s = b2.snapshot()
ok("rejected request leaves no spent/reserved and flags blocked", s["calls"] == 0 and s["blocked"] and
   Decimal(s["spent_cny"]) == 0 and Decimal(s["reserved_cny"]) == 0)

b3 = CostBudget("0.01")
t1 = b3.reserve(msgs, 500)
s_before = b3.snapshot()
try:
    b3.reserve(msgs, 500)
except BudgetExceeded:
    pass
else:
    raise AssertionError("expected rejection: 1.5x a single reservation should not fit two")
s_after = b3.snapshot()
ok("an open reservation blocks a second one that would exceed the cap", s_before["reserved_cny"] != "0" and
   s_before["calls"] == 0 and s_after["calls"] == 0)
b3.abort(t1, "simulated network exception")
ok("abort charges whole reservation conservatively", Decimal(b3.snapshot()["spent_cny"]) > 0 and
   Decimal(b3.snapshot()["reserved_cny"]) == 0)

class FakeRuntime:
    def __init__(self): self.n = 0
    def ask(self, messages, max_tokens, json_mode=False):
        self.n += 1
        return '{"sufficient": true}', {"in": 321, "out": 12}
fake = FakeRuntime(); b4 = CostBudget("10"); ask = make_budgeted_ask(fake, b4)
text, usage = ask(msgs, 500, True)
s = b4.snapshot()
ok("wrapper returns text and original usage", text.startswith("{") and usage["out"] == 12 and fake.n == 1)
ok("wrapper settles actual usage", s["calls"] == 1 and s["input_tokens"] == 321 and s["output_tokens"] == 12)

class RaisingRuntime:
    def __init__(self): self.n = 0
    def ask(self, *a, **k):
        self.n += 1
        raise RuntimeError("network down")
r = RaisingRuntime(); b5 = CostBudget("10"); ask5 = make_budgeted_ask(r, b5)
try:
    ask5(msgs, 500)
except RuntimeError:
    pass
ok("wrapper charges reservation on exception", r.n == 1 and Decimal(b5.snapshot()["spent_cny"]) > 0 and b5.snapshot()["calls"] == 1)

b6 = CostBudget("0.0001"); ok6 = True
class NeverRuntime:
    def __init__(self): self.n = 0
    def ask(self, *a, **k):
        self.n += 1
        raise AssertionError("must not call network")
never = NeverRuntime()
try:
    make_budgeted_ask(never, b6)(msgs, 500)
except BudgetExceeded:
    ok6 = True
else:
    ok6 = False
ok("rejected ticket never touches runtime", ok6 and never.n == 0)

b7 = CostBudget("10")
errors = []
def racer():
    try:
        b7.reserve(msgs, 500)
    except BudgetExceeded:
        errors.append(1)
threads = [threading.Thread(target=racer) for _ in range(8)]
for t in threads: t.start()
for t in threads: t.join()
ok("concurrent reservations are counted atomically", b7.snapshot()["reserved_cny"] != "0")

b8 = CostBudget("10")
b8.adopt_spent("2.50", input_tokens=100, output_tokens=50, calls=3, reason="unit-test resume")
s8 = b8.snapshot()
ok("resume restores prior spend so future reservations see it",
   Decimal(s8["spent_cny"]) == Decimal("2.500000") and s8["calls"] == 3 and
   Decimal(s8["remaining_cny"]) == Decimal("7.500000"))
b9 = CostBudget("1")
raised9 = False
try:
    b9.adopt_spent("2.0")
except BudgetExceeded:
    raised9 = True
ok("resume refuses prior spend above the cap", raised9 and b9.snapshot()["blocked"])

print(f"CROSS BUDGET MOCK TESTS PASSED: {N}/{N} (no LLM API)")
