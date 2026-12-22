"""No-API local checks for run_chat_pilot's budget wrapper and regex rubric."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from rag_service.cross_budget import BudgetExceeded, CostBudget
from run_chat_pilot import GloballyBudgetedRuntime, check_regression, check_turn


class FakeInner:
    def __init__(self):
        self.ask_calls = 0
        self.marker = "forwarded"

    def ask(self, messages, max_tokens, json_mode=False):
        self.ask_calls += 1
        return "ok", {"in": 10, "out": 2}


def main():
    inner = FakeInner()
    budget = CostBudget("1.0")
    wrapper = GloballyBudgetedRuntime(inner, budget)
    assert wrapper.marker == "forwarded"
    assert wrapper.ask([{"role": "user", "content": "x"}], 300) == ("ok", {"in": 10, "out": 2})
    snap = budget.snapshot()
    assert inner.ask_calls == 1 and snap["calls"] == 1
    assert snap["input_tokens"] == 10 and snap["output_tokens"] == 2
    # Too small: reserve fails before reaching the inner runtime.
    small = CostBudget("0.000001")
    w2 = GloballyBudgetedRuntime(inner, small)
    try:
        w2.ask([{"role": "user", "content": "x"}], 300)
        raise AssertionError("expected BudgetExceeded")
    except BudgetExceeded:
        pass
    assert inner.ask_calls == 1 and small.snapshot()["rejected_calls"] == 1

    clarify = {"status": "needs_clarification", "route": "clarify", "research": None,
               "citations": [], "usage": {"research": None}, "clarification": "你指谁？"}
    spec = {"expect": {"status": "needs_clarification", "route": "clarify"}}
    assert check_turn(clarify, spec)["passed"]
    bad = dict(clarify, research={"x": 1})
    assert not check_turn(bad, spec)["passed"]

    good = {"status": "completed", "route": "retrieve", "answer": "Kaiming 推荐",
            "resolved_question": "ReLU 用 Kaiming 初始值是谁推荐的",
            "citations": [{"cid": "book:c0449", "title": "t", "section": "s"}],
            "research": {"citations": {"n_refs": 1, "n_invalid_refs": 0}}}
    spec2 = {"expect": {"status": "completed", "route": "retrieve",
                        "checks": [{"name": "who", "any_regex": ["Kaiming"]}],
                        "anchor_any": ["Kaiming"]}}
    assert check_turn(good, spec2)["passed"]
    assert not check_turn(dict(good, resolved_question="它是谁"), spec2)["passed"]
    assert not check_turn(dict(good, answer="不对"), spec2)["passed"]
    assert not check_turn(dict(good, research={"citations": {"n_refs": 1, "n_invalid_refs": 1}}), spec2)["passed"]

    assert check_regression({"status": "completed", "route": "retrieve", "research": {"x": 1},
                             "frontdoor": {"gate": {"route": "retrieve"}}})["passed"]
    assert not check_regression({"status": "completed", "route": "direct", "answer": "hi",
                                 "frontdoor": {"gate": {"route": "direct"}}})["passed"]
    print("CHAT PILOT HELPER TESTS PASSED (no API)")


if __name__ == "__main__":
    main()
