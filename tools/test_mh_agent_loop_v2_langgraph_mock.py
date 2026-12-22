"""Mock-only tests for mh_agent_loop_v2_langgraph. NO network and NO LLM API calls.

Run from the rag-eval project root:
  .venv/Scripts/python.exe tools/test_mh_agent_loop_v2_langgraph_mock.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
# Staging-only: the module resolves ROOT from its own __file__, which is not the project
# until it is copied to src/. In the project it bootstraps this path itself.
_VENV_SP = ROOT / ".venv" / "Lib" / "site-packages"
if _VENV_SP.exists() and str(_VENV_SP) not in sys.path:
    sys.path.append(str(_VENV_SP))

import mh_agent_loop_v2_langgraph as lg  # noqa: E402

TEXT = {
    "c1": "Paris is the capital of France and its population is 2 million.",
    "c2": "The Eiffel Tower was designed by Gustave Eiffel.",
    "c3": "The Eiffel Tower is 330 metres tall.",
}
SECTIONS = {k: "test section" for k in TEXT}

Q_CAPITAL = {
    "qid": "qtest0001", "question_type": "comparison", "query": "What is the capital of France?",
    "answer": "Paris", "evidence_list": [{"fact": "Paris is the capital of France"}],
}
Q_TWO = {
    "qid": "qtest0002", "question_type": "comparison",
    "query": "What is the capital of France and who designed the Eiffel Tower?",
    "answer": "Paris; Gustave Eiffel",
    "evidence_list": [{"fact": "Paris is the capital of France"},
                      {"fact": "The Eiffel Tower was designed by Gustave Eiffel"}],
}


class ScriptedAsk:
    """Returns queued replies and checks that the prompt kind is what we expect."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def __call__(self, messages, max_tokens, json_mode=False):
        assert self.script, "unexpected extra LLM call"
        expected_kind, reply = self.script.pop(0)
        system = messages[0]["content"]
        if "evidence-gap checker" in system:
            kind = "gap"
        elif "strict claim verifier" in system:
            kind = "claim"
        elif "skeptical reviewer" in system:
            kind = "skeptic"
        else:
            kind = "answer"
        assert kind == expected_kind, (kind, expected_kind)
        self.calls.append({"kind": kind, "messages": messages,
                           "max_tokens": max_tokens, "json_mode": json_mode})
        return reply, {"in": 100, "out": 20}


class ScriptedSearch:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def __call__(self, query, top_n=5):
        self.calls.append((query, top_n))
        return self.results.pop(0) if self.results else []


def gap_done_capital():
    return json.dumps({"parts": [{"ask": "capital of France", "covered": True, "evidence": [1],
                                  "quotes": ["Paris is the capital of France"]}],
                       "done": True, "query": "", "missing": []})


def gap_done_two():
    return json.dumps({"parts": [
        {"ask": "capital of France", "covered": True, "evidence": [1],
         "quotes": ["Paris is the capital of France"]},
        {"ask": "designer of Eiffel Tower", "covered": True, "evidence": [2],
         "quotes": ["The Eiffel Tower was designed by Gustave Eiffel"]}],
        "done": True, "query": "", "missing": []})


def gap_open(query):
    return json.dumps({"parts": [{"ask": "a missing fact", "covered": False, "evidence": [],
                                  "quotes": []}], "done": False, "query": query,
                       "missing": ["a missing fact"]})


CLAIM_OK_CAPITAL = json.dumps({"claims": [{"text": "Paris is the capital of France", "supported": True,
                                           "evidence": [1], "quote": "Paris is the capital of France"}],
                               "all_ok": True, "missing": [], "query": ""})
CLAIM_OK_TWO = json.dumps({"claims": [
    {"text": "Paris is the capital of France", "supported": True, "evidence": [1],
     "quote": "Paris is the capital of France"},
    {"text": "Gustave Eiffel designed the Eiffel Tower", "supported": True, "evidence": [2],
     "quote": "The Eiffel Tower was designed by Gustave Eiffel"}],
    "all_ok": True, "missing": [], "query": ""})
SKEP_OK = json.dumps({"sufficient": True, "missing": [], "query": ""})
ANSWER_CAPITAL = 'The answer to the question is "Paris".'


def run_case(script, q=Q_CAPITAL, top=("c1",), search_results=(), max_rounds=2):
    ask = ScriptedAsk(script)
    search = ScriptedSearch(search_results)
    graph = lg.build_graph(ask, search, TEXT, SECTIONS, max_rounds=max_rounds)
    state = lg.make_initial_state(q, list(top), TEXT, SECTIONS)
    final = graph.invoke(state)
    return final, ask, search


def test_done_verified_first_round():
    final, ask, search = run_case([("gap", gap_done_capital()), ("answer", ANSWER_CAPITAL),
                                   ("claim", CLAIM_OK_CAPITAL), ("skeptic", SKEP_OK)])
    r = final["record"]
    assert final["stop_reason"] == "done_verified"
    assert [c["kind"] for c in ask.calls] == ["gap", "answer", "claim", "skeptic"]
    assert (r["n_gap_calls"], r["n_answer_calls"], r["n_claim_calls"], r["n_skeptic_calls"]) == (1, 1, 1, 1)
    assert r["n_queries"] == 0 and not search.calls
    assert r["final_coverage"] == 1.0 and r["final_all_gold"] == 1
    assert final["trace"][0]["claim_ok"] is True and final["trace"][0]["skeptic_ok"] is True
    assert r["quote_stats"] == {"n_parts": 1, "n_covered_true": 1, "n_quote_valid": 1, "n_demoted": 0}
    assert r["usage"]["gap_in"] == 100 and r["usage"]["ans_out"] == 20


def test_gap_search_then_done():
    final, ask, search = run_case(
        [("gap", gap_open("Eiffel Tower designer Gustave Eiffel")), ("gap", gap_done_two()),
         ("answer", "Paris and Gustave Eiffel."), ("claim", CLAIM_OK_TWO), ("skeptic", SKEP_OK)],
        q=Q_TWO, top=("c1",), search_results=(["c1", "c2"],))
    r = final["record"]
    assert final["stop_reason"] == "done_verified"
    assert search.calls == [("Eiffel Tower designer Gustave Eiffel", 5)]
    assert r["queries"] == ["Eiffel Tower designer Gustave Eiffel"]
    assert (r["n_gap_calls"], r["n_answer_calls"]) == (2, 1)
    assert r["trace"][0]["added"] == 1 and r["trace"][1]["round"] == 1
    assert r["initial_coverage"] == 0.5 and r["final_coverage"] == 1.0
    assert r["n_evidence_initial"] == 1 and r["n_evidence_final"] == 2
    # the second gap prompt must carry the history and the expanded evidence
    second_gap_user = ask.calls[1]["messages"][1]["content"]
    assert "Eiffel Tower designer Gustave Eiffel" in second_gap_user
    assert "Gustave Eiffel." in second_gap_user


def test_no_query_then_final_answer():
    bad = json.dumps({"parts": [{"ask": "x", "covered": False, "evidence": [], "quotes": []}],
                      "done": False, "query": "", "missing": ["x"]})
    final, ask, search = run_case([("gap", bad), ("answer", ANSWER_CAPITAL)])
    r = final["record"]
    assert final["stop_reason"] == "no_query"
    assert [c["kind"] for c in ask.calls] == ["gap", "answer"]
    assert (r["n_gap_calls"], r["n_answer_calls"], r["n_claim_calls"]) == (1, 1, 0)
    assert not search.calls and r["queries"] == []


def test_gap_parse_error_then_final_answer():
    final, ask, _ = run_case([("gap", "not valid json"), ("answer", ANSWER_CAPITAL)])
    assert final["stop_reason"] == "gap_parse_error"
    assert [c["kind"] for c in ask.calls] == ["gap", "answer"]
    assert final["record"]["n_answer_calls"] == 1


def test_claim_fail_then_search_then_verified():
    claim_fail = json.dumps({"claims": [{"text": "Paris", "supported": True, "evidence": [1],
                                          "quote": "Paris is the capital of France"}],
                             "all_ok": False, "missing": ["population"], "query": "Paris population"})
    final, ask, search = run_case(
        [("gap", gap_done_capital()), ("answer", ANSWER_CAPITAL), ("claim", claim_fail),
         ("gap", gap_done_capital()), ("answer", ANSWER_CAPITAL),
         ("claim", CLAIM_OK_CAPITAL), ("skeptic", SKEP_OK)],
        search_results=(["c1", "c3"],))
    r = final["record"]
    assert final["stop_reason"] == "done_verified"
    assert [c["kind"] for c in ask.calls] == ["gap", "answer", "claim", "gap", "answer", "claim", "skeptic"]
    assert r["queries"] == ["Paris population"] and search.calls[0][0] == "Paris population"
    assert r["trace"][0]["claim_ok"] is False and r["trace"][0]["claim_query"] == "Paris population"
    assert r["trace"][0]["added"] == 1
    assert (r["n_gap_calls"], r["n_answer_calls"], r["n_claim_calls"], r["n_skeptic_calls"]) == (2, 2, 2, 1)


def test_no_new_evidence():
    final, ask, search = run_case(
        [("gap", gap_open("a query returning only seen ids")), ("answer", ANSWER_CAPITAL)],
        search_results=(["c1"],))
    assert final["stop_reason"] == "no_new_evidence"
    assert final["queries"] == ["a query returning only seen ids"]
    assert final["trace"][-1]["added"] == 0
    assert final["record"]["n_evidence_final"] == 1


def test_repeat_query():
    q = gap_open("same query")
    final, ask, search = run_case([("gap", q), ("gap", q), ("answer", ANSWER_CAPITAL)],
                                   search_results=(["c1", "c2"],))
    assert final["stop_reason"] == "repeat_query"
    assert len(search.calls) == 1
    assert final["record"]["n_gap_calls"] == 2


def test_max_rounds_zero():
    final, ask, search = run_case([("gap", gap_open("some query")), ("answer", ANSWER_CAPITAL)],
                                   max_rounds=0)
    assert final["stop_reason"] == "max_rounds"
    assert not search.calls
    assert final["record"]["n_answer_calls"] == 1


def test_skeptic_fail_starts_new_round():
    skep_fail = json.dumps({"sufficient": False, "missing": ["height"],
                            "query": "Eiffel Tower height metres"})
    final, ask, search = run_case(
        [("gap", gap_done_capital()), ("answer", ANSWER_CAPITAL), ("claim", CLAIM_OK_CAPITAL),
         ("skeptic", skep_fail), ("gap", gap_done_capital()), ("answer", ANSWER_CAPITAL),
         ("claim", CLAIM_OK_CAPITAL), ("skeptic", SKEP_OK)],
        search_results=(["c1", "c3"],))
    assert final["stop_reason"] == "done_verified"
    assert final["queries"] == ["Eiffel Tower height metres"]
    assert final["record"]["n_skeptic_calls"] == 2
    assert final["trace"][0]["skeptic_ok"] is False
    assert final["trace"][1]["round"] == 1


def test_record_keys_match_v2_record():

    """The LangGraph port must emit exactly the same record schema as v2."""

    final, _, _ = run_case([("gap", gap_done_capital()), ("answer", ANSWER_CAPITAL),

                            ("claim", CLAIM_OK_CAPITAL), ("skeptic", SKEP_OK)])

    rec = final["record"]

    sample = ROOT / "out" / "mh_b2_v2_sample.jsonl"

    if sample.exists():

        v2rec = json.loads(sample.read_text(encoding="utf-8").splitlines()[0])

        assert list(rec.keys()) == list(v2rec.keys()), (list(rec.keys()), list(v2rec.keys()))

        assert set(rec["quote_stats"]) == set(v2rec["quote_stats"])

    assert rec["init_mode"] == "child"


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print("ALL", len(tests), "MOCK TESTS PASSED (no network / no LLM API)")
