"""Mock-only tests for the new cross-collection LangGraph research agent.

NO network, NO model loading, NO LLM API calls.
Run from the rag-eval project root:
  D:/anaconda/envs/minimind/python.exe tools/test_research_agent_mock.py
"""
import json
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_service.research_agent import build_research_graph, make_initial_state  # noqa: E402


def ev(cid):
    coll, raw = cid.split(":", 1)
    return {"cid": cid, "collection": coll, "raw_id": raw, "title": "T-" + raw,
            "section": "S", "text": "fact for " + cid, "score": 0.9, "rank": 1}


def role_of(messages):
    system = messages[0]["content"]
    if "planner of a cross-collection" in system:
        return "plan"
    if "sufficiency judge of a cross-collection" in system:
        return "assess"
    return "answer"


class ScriptedAsk:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.usage_by_role = {"plan": {"in": 100, "out": 20},
                              "assess": {"in": 200, "out": 30},
                              "answer": {"in": 300, "out": 40}}

    def __call__(self, messages, max_tokens, json_mode=False):
        kind = role_of(messages)
        assert self.script, "unexpected extra LLM call: " + kind
        expected, reply = self.script.pop(0)
        assert kind == expected, (kind, expected, messages[0]["content"][:120])
        self.calls.append({"kind": kind, "messages": messages, "max_tokens": max_tokens,
                           "json_mode": json_mode})
        text = reply(messages) if callable(reply) else reply
        return text, dict(self.usage_by_role[kind])


class ScriptedSearch:
    def __init__(self, mapping):
        self.mapping = mapping
        self.calls = []

    def __call__(self, collection, query, top_k):
        self.calls.append((collection, query, top_k))
        key = (collection, query)
        val = self.mapping.get(key, [])
        if callable(val):
            return val()
        return [dict(x) for x in val]


def plan(*qs):
    return json.dumps({"intent": "test", "subqueries": [
        {"collection": c, "query": q} for c, q in qs]})


def assess(sufficient, next_queries=None, missing=None):
    return json.dumps({"sufficient": sufficient, "missing": missing or [],
                       "next_queries": [{"collection": c, "query": q}
                                        for c, q in (next_queries or [])]})


def run(script, mapping, question="test question", max_rounds=3, checkpointer=None, qid="qtest"):
    ask = ScriptedAsk(script)
    search = ScriptedSearch(mapping)
    g = build_research_graph(ask, search, top_k=5, max_rounds=max_rounds,
                             checkpointer=checkpointer)
    cfg = {"configurable": {"thread_id": qid}} if checkpointer else None
    final = g.invoke(make_initial_state(question, qid=qid, max_rounds=max_rounds), config=cfg)
    return final, final["record"], ask, search


def test_single_source_sufficient():
    final, rec, ask, search = run(
        [("plan", plan(("book", "q1"))), ("assess", assess(True)),
         ("answer", "Paris is the capital [book:c1].")],
        {("book", "q1"): [ev("book:c1")]})
    assert rec["stop_reason"] == "sufficient" and rec["sufficient"] is True
    assert rec["n_retrieval_rounds"] == 1 and rec["n_evidence"] == 1
    assert (rec["n_plan"], rec["n_assess"], rec["n_answer"]) == (1, 1, 1)
    assert rec["citations"]["n_valid_refs"] == 1 and rec["citations"]["n_invalid_refs"] == 0
    assert rec["usage"] == {"plan_in": 100, "plan_out": 20, "assess_in": 200,
                            "assess_out": 30, "ans_in": 300, "ans_out": 40}
    assert ask.calls[0]["json_mode"] is True and ask.calls[1]["json_mode"] is True
    assert ask.calls[2]["json_mode"] is False
    assert search.calls == [("book", "q1", 5)]
    assert len(final["retrieval_events"]) == 1


def test_parallel_two_sources_sufficient():
    final, rec, ask, search = run(
        [("plan", plan(("book", "qA"), ("hetero", "qB"))), ("assess", assess(True)),
         ("answer", "One [book:c1]. Two [hetero:h1].")],
        {("book", "qA"): [ev("book:c1")], ("hetero", "qB"): [ev("hetero:h1")]})
    assert rec["stop_reason"] == "sufficient" and rec["n_evidence"] == 2
    assert {e["cid"] for e in rec["evidence"]} == {"book:c1", "hetero:h1"}
    assert len(rec["queries"]) == 2 and rec["n_retrieval_rounds"] == 1
    assert len(final["retrieval_events"]) == 2
    assert rec["citations"]["n_valid_refs"] == 2
    assert len(search.calls) == 2


def test_parallel_send_uses_worker_threads():
    barrier = threading.Barrier(2)
    def two_source_search():
        barrier.wait(timeout=3)
        return []
    ask = ScriptedAsk([("plan", plan(("book", "p1"), ("hetero", "p2"))),
                       ("answer", "INSUFFICIENT")])
    search = lambda c, q, k: (barrier.wait(timeout=3), [])[1]
    g = build_research_graph(ask, search, max_rounds=2)
    final = g.invoke(make_initial_state("parallel", "qpar", 2))
    # Both retrieval calls had to reach the barrier together, otherwise BrokenBarrierError.
    assert final["record"]["stop_reason"] == "no_evidence"
    assert len(final["retrieval_events"]) == 2


def test_gap_loop_then_sufficient():
    final, rec, ask, search = run(
        [("plan", plan(("book", "clue"))),
         ("assess", assess(False, [("news", "follow-up")], ["the linked fact"])),
         ("assess", assess(True)),
         ("answer", "Clue [book:c1]. Linked [news:n1].")],
        {("book", "clue"): [ev("book:c1")], ("news", "follow-up"): [ev("news:n1")]},
        max_rounds=3)
    assert rec["stop_reason"] == "sufficient" and rec["n_retrieval_rounds"] == 2
    assert (rec["n_plan"], rec["n_assess"], rec["n_answer"]) == (1, 2, 1)
    assert rec["queries"] == [{"collection": "book", "query": "clue"},
                              {"collection": "news", "query": "follow-up"}]
    assert [c[:2] for c in search.calls] == [("book", "clue"), ("news", "follow-up")]
    # Reducer sanity: with the full-state spread bug this would grow after each merge.
    assert len(final["retrieval_events"]) == 2
    assert [t["stage"] for t in rec["trace"]] == ["plan", "retrieve", "assess", "retrieve", "assess"]
    assert rec["citations"]["n_valid_refs"] == 2


def test_max_rounds_stops_before_extra_search():
    final, rec, ask, search = run(
        [("plan", plan(("book", "q1"))),
         ("assess", assess(False, [("news", "q2")])),
         ("assess", assess(False, [("hetero", "q3")])),
         ("answer", "Partial [book:c1] [news:n1].")],
        {("book", "q1"): [ev("book:c1")], ("news", "q2"): [ev("news:n1")]},
        max_rounds=2)
    assert rec["stop_reason"] == "max_rounds" and rec["sufficient"] is False
    assert rec["n_retrieval_rounds"] == 2 and rec["n_assess"] == 2
    assert len(search.calls) == 2 and len(rec["queries"]) == 2
    assert ask.calls[-1]["kind"] == "answer"


def test_repeat_query_filter_gives_no_query():
    final, rec, ask, search = run(
        [("plan", plan(("book", "same query"))),
         ("assess", assess(False, [("book", "same query")])),
         ("answer", "Partial [book:c1].")],
        {("book", "same query"): [ev("book:c1")]}, max_rounds=3)
    assert rec["stop_reason"] == "no_query"
    assert len(search.calls) == 1 and rec["n_assess"] == 1
    assert ask.calls[-1]["kind"] == "answer"


def test_no_new_evidence_skips_second_assess():
    final, rec, ask, search = run(
        [("plan", plan(("book", "q1"))),
         ("assess", assess(False, [("news", "q2")])),
         ("answer", "Partial [book:c1].")],
        {("book", "q1"): [ev("book:c1")], ("news", "q2"): [ev("book:c1")]},
        max_rounds=3)
    assert rec["stop_reason"] == "no_new_evidence"
    assert rec["n_evidence"] == 1 and rec["n_assess"] == 1 and rec["n_answer"] == 1
    assert len(final["retrieval_events"]) == 2
    assert len(search.calls) == 2


def test_source_fallback_switches_to_untried_book():
    question = "2015 年的 ResNet 错误率是多少，rsLoRA 又改了什么？"
    final, rec, ask, search = run(
        [("plan", plan(("news", "resnet news"), ("hetero", "rslora docs"))),
         ("assess", assess(False, [("news", "another news wording")], ["ResNet fact"])),
         ("assess", assess(True)),
         ("answer", "ResNet [book:b1]; rsLoRA [hetero:h1].")],
        {("news", "resnet news"): [ev("news:n1")],
         ("hetero", "rslora docs"): [ev("hetero:h1")],
         ("book", question): [ev("book:b1")]}, max_rounds=3, question=question)
    assert rec["stop_reason"] == "sufficient" and rec["n_retrieval_rounds"] == 2
    assert rec["queries"][:2] == [{"collection": "news", "query": "resnet news"},
                                   {"collection": "hetero", "query": "rslora docs"}]
    assert rec["queries"][2] == {"collection": "news", "query": "another news wording"}
    assert rec["queries"][3] == {"collection": "book", "query": question}
    assert len(rec["queries"]) == 4 and len(search.calls) == 4
    first_assess = [t for t in rec["trace"] if t["stage"] == "assess"][0]
    assert first_assess["n_model_next"] == 1 and first_assess["n_next"] == 2
    assert first_assess["auto_source_fallback"] == [{"collection": "book", "query": question}]
    book_calls = [c for c in search.calls if c[0] == "book"]
    assert book_calls == [("book", question, 5)], "one original-question fallback to the untried book"
    assess_prompt = [c for c in ask.calls if c["kind"] == "assess"][0]["messages"][1]["content"]
    assert "Collections already searched: hetero, news" in assess_prompt
    assert "Not yet searched: book" in assess_prompt


def test_source_fallback_does_not_override_a_real_library_switch():
    final, rec, ask, search = run(
        [("plan", plan(("news", "news clue"))),
         ("assess", assess(False, [("book", "model refined book query")])),
         ("assess", assess(True)), ("answer", "Done [book:b1].")],
        {("news", "news clue"): [ev("news:n1")],
         ("book", "model refined book query"): [ev("book:b1")]}, max_rounds=3)
    assert rec["queries"] == [{"collection": "news", "query": "news clue"},
                              {"collection": "book", "query": "model refined book query"}]
    assert len(search.calls) == 2 and rec["stop_reason"] == "sufficient"
    a = [t for t in rec["trace"] if t["stage"] == "assess"][0]
    assert a["auto_source_fallback"] == [] and a["n_next"] == 1


def test_source_fallback_helper_caps_and_conditions():
    from rag_service.research_agent import _source_fallback_queries
    q = "original question"
    news = [{"collection": "news", "query": "news query"}]
    cand = [{"collection": "news", "query": "retry news"}]
    chosen, fb = _source_fallback_queries(q, news, cand)
    assert chosen == [cand[0], {"collection": "book", "query": q}]
    assert fb == [{"collection": "book", "query": q}]
    # With two model candidates, keep the first and use the one spare slot.
    cand2 = [{"collection": "news", "query": "retry one"},
             {"collection": "news", "query": "retry two"}]
    chosen2, fb2 = _source_fallback_queries(q, news, cand2)
    assert chosen2 == [cand2[0], {"collection": "book", "query": q}]
    assert fb2 == [{"collection": "book", "query": q}]
    # Already switching to an untried collection: never override the model.
    done, fb2 = _source_fallback_queries(q, news, [{"collection": "book", "query": "refined"}])
    assert done == [{"collection": "book", "query": "refined"}] and fb2 == []
    # No candidate (judge gave up) or no untried collection: no synthetic query.
    assert _source_fallback_queries(q, news, []) == ([], [])
    all3 = [{"collection": c, "query": "x"} for c in ("book", "hetero", "news")]
    again, fb3 = _source_fallback_queries(q, all3, cand)
    assert again == cand and fb3 == []


def test_source_fallback_respects_explicit_source_and_keeps_model_query():
    from rag_service.research_agent import _explicit_source_cues, _source_fallback_queries
    assert _explicit_source_cues("2015 年的 ResNet 错误率是多少，rsLoRA 又改了什么？") == set()
    assert _explicit_source_cues("《深度学习入门》6.4.3 的准确率是多少？") == {"book"}
    assert _explicit_source_cues("PEFT 文档里这个参数的默认值是什么？") == {"hetero"}
    assert _explicit_source_cues("TechCrunch 报道说一共有多少成员？") == {"news"}
    news = [{"collection": "news", "query": "news query"}]
    cand = [{"collection": "news", "query": "retry news"}]
    q = "TechCrunch 报道说一共有多少成员？"
    chosen, fb = _source_fallback_queries(q, news, cand)
    assert chosen == cand and fb == []
    # A named source that was not searched can still receive the spare slot.
    q2 = "《深度学习入门》6.4.3 的准确率是多少？"
    chosen2, fb2 = _source_fallback_queries(q2, news, cand)
    assert chosen2 == [cand[0], {"collection": "book", "query": q2}]
    assert fb2 == [{"collection": "book", "query": q2}]


def test_source_cue_prompt_rules_are_present():
    from rag_service.research_agent import ANSWER_SYSTEM, ASSESS_SYSTEM, PLAN_SYSTEM
    assert "explicitly names a book/chapter" in PLAN_SYSTEM
    assert "around 45" in ASSESS_SYSTEM and "sufficient must be false" in ASSESS_SYSTEM
    assert "simple result" in ANSWER_SYSTEM and "background premise" in ANSWER_SYSTEM


def test_explicit_news_source_suppresses_fallback_in_graph():
    q = "TechCrunch 报道说 AI Alliance 一共有多少个正式成员？"
    final, rec, ask, search = run(
        [("plan", plan(("news", "AI Alliance members TechCrunch"))),
         ("assess", assess(False, [("news", "AI Alliance official member count TechCrunch")], ["exact member count"])),
         ("answer", "INSUFFICIENT")],
        {("news", "AI Alliance members TechCrunch"): [ev("news:n1")],
         ("news", "AI Alliance official member count TechCrunch"): []},
        max_rounds=3, question=q)
    assert rec["stop_reason"] == "no_new_evidence"
    assert len(rec["queries"]) == 2
    assert all(x["collection"] == "news" for x in rec["queries"])
    a = [t for t in rec["trace"] if t["stage"] == "assess"][0]
    assert a["auto_source_fallback"] == [] and a["n_next"] == 1
    assert len(search.calls) == 2


def test_no_evidence_abstains_without_assess():
    final, rec, ask, search = run(
        [("plan", plan(("book", "q1"))), ("answer", "INSUFFICIENT")],
        {("book", "q1"): []})
    assert rec["stop_reason"] == "no_evidence" and rec["abstain"] is True
    assert rec["n_evidence"] == 0 and rec["n_assess"] == 0 and rec["n_answer"] == 1
    assert rec["citations"]["n_refs"] == 0


def test_planner_parse_failure_falls_back_to_three_sources():
    final, rec, ask, search = run(
        [("plan", "this is not json"), ("assess", assess(True)),
         ("answer", "A [book:c1]. B [hetero:h1]. C [news:n1].")],
        {("book", "test question"): [ev("book:c1")],
         ("hetero", "test question"): [ev("hetero:h1")],
         ("news", "test question"): [ev("news:n1")]})
    assert rec["trace"][0]["fallback"] is True
    assert {q["collection"] for q in rec["queries"]} == {"book", "hetero", "news"}
    assert rec["stop_reason"] == "sufficient" and rec["n_evidence"] == 3
    assert len(search.calls) == 3


def test_assess_parse_failure_answers_from_available_evidence():
    final, rec, ask, search = run(
        [("plan", plan(("book", "q1"))), ("assess", "oops not json"),
         ("answer", "Available fact [book:c1].")],
        {("book", "q1"): [ev("book:c1")]})
    assert rec["stop_reason"] == "assess_parse_error"
    assert rec["n_assess"] == 1 and rec["n_answer"] == 1
    assert final["next_step"] == "END"


def test_invalid_and_repeated_citations_are_counted():
    final, rec, ask, search = run(
        [("plan", plan(("book", "q1"))), ("assess", assess(True)),
         ("answer", "A [book:c1] B [book:nope] C [book:c1].")],
        {("book", "q1"): [ev("book:c1")]})
    c = rec["citations"]
    assert c == {"n_refs": 3, "n_valid_refs": 2, "n_invalid_refs": 1,
                 "invalid": ["book:nope"], "n_unique_valid": 1}


def test_checkpointer_saves_final_record_per_thread():
    from langgraph.checkpoint.memory import InMemorySaver
    cp = InMemorySaver()
    script = [("plan", plan(("book", "q1"))), ("assess", assess(True)),
              ("answer", "Done [book:c1].")]
    mapping = {("book", "q1"): [ev("book:c1")]}
    ask = ScriptedAsk(script)
    search = ScriptedSearch(mapping)
    g = build_research_graph(ask, search, checkpointer=cp)
    cfg = {"configurable": {"thread_id": "t-save"}}
    g.invoke(make_initial_state("what?", qid="q-save", max_rounds=3), config=cfg)
    snap = g.get_state(cfg)
    assert snap.values["record"]["qid"] == "q-save"
    assert snap.values["record"]["answer"] == "Done [book:c1]."
    assert snap.next == ()


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print("RESEARCH AGENT MOCK TESTS PASSED: %d/%d (no LLM API)" % (len(tests), len(tests)))


if __name__ == "__main__":
    main()
