"""Zero-API tests for manual-page budget accounting and ledger persistence."""
from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import serve_chat_manual as manual  # noqa: E402
from rag_service.cross_budget import BudgetExceeded, CostBudget, usage_cost  # noqa: E402


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


class FakeRuntime:
    def __init__(self):
        self.calls = 0

    def ask(self, messages, max_tokens, json_mode=False):
        self.calls += 1
        return "ok", {"in": 1000, "out": 100}

    def marker(self):
        return "forwarded"


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        dev = d / "dev.json"
        final = d / "final.json"
        ledger = d / "ledger.json"
        dev.write_text(json.dumps({"budget": {"spent_cny": "0.20", "input_tokens": 100,
                                              "output_tokens": 20, "calls": 3}}), encoding="utf-8")
        final.write_text(json.dumps({"budget": {"spent_cny": "0.30", "input_tokens": 200,
                                               "output_tokens": 30, "calls": 4}}), encoding="utf-8")
        expect(Decimal(manual.budget_plan("1.0", dev, final, ledger)["remaining_before_manual_cny"]) == Decimal("0.50"),
               "no ledger should mean prior manual spend is zero")
        ledger.write_text(json.dumps({"schema": "chat_manual_spend.v1", "manual_spent_cny": "0.10",
                                     "input_tokens": 10, "output_tokens": 2, "calls": 1,
                                     "aborted_calls": 0}), encoding="utf-8")
        prior = manual._read_ledger(ledger)
        plan = manual.budget_plan("1.0", dev, final, ledger)
        expect(Decimal(plan["remaining_before_manual_cny"]) == Decimal("0.40"), "dev+final+manual must all be subtracted")
        expect(plan["manual_calls"] == 1, "manual call count")
        budget = CostBudget("1.0")
        budget.adopt_spent(plan["recorded_spend_cny"], input_tokens=10, output_tokens=2, calls=1)
        runtime = FakeRuntime()
        wrapped = manual.BudgetedRuntime(runtime, budget, ledger, prior)
        expect(wrapped.marker() == "forwarded", "runtime attributes should be forwarded")
        text, usage = wrapped.ask([{"role": "user", "content": "hi"}], 16)
        expect(text == "ok" and runtime.calls == 1, "ask should return inner output")
        expected = usage_cost(1000, 100)
        expect(Decimal(budget.snapshot()["spent_cny"]) == Decimal("0.60") + expected,
               "shared budget should include dev, final, prior manual, and new actual usage")
        saved = json.loads(ledger.read_text(encoding="utf-8"))
        expect(saved["manual_spent_cny"] == str(Decimal("0.10") + expected), "ledger saves manual spend only")
        expect(saved["input_tokens"] == 1010 and saved["output_tokens"] == 102 and saved["calls"] == 2,
               "ledger should accumulate manual tokens and calls")
        tight = CostBudget("0.60")
        tight.adopt_spent("0.5999")
        rt2 = FakeRuntime()
        wrapped2 = manual.BudgetedRuntime(rt2, tight, d / "ledger2.json", prior)
        try:
            wrapped2.ask([{"role": "user", "content": "hi"}], 16)
            raise AssertionError("reserve should reject a call that would exceed the cap")
        except BudgetExceeded:
            pass
        expect(rt2.calls == 0, "a rejected reservation must not call the model")
        expect(not (d / "ledger2.json").exists(), "rejected call should not create a manual ledger entry")
        try:
            manual.budget_plan("1.0", dev, d / "missing.json", ledger)
            raise AssertionError("missing final summary should fail closed")
        except FileNotFoundError:
            pass
    print("CHAT MANUAL BUDGET TESTS PASSED: shared cap, ledger save, rejected-call zero network")


if __name__ == "__main__":
    main()
