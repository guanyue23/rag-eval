"""Unit tests for per-query, per-stage retrieval diagnostics (no model loading / no LLM API).

Run from the rag-eval project root with the main conda Python:
  D:/anaconda/envs/minimind/python.exe tools/test_retrieval_diagnostics.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_service.cross_retrieval import SearchResults, _make_diagnostics  # noqa: E402
from rag_service.research_agent import build_research_graph, make_initial_state  # noqa: E402


def _ev(cid: str) -> dict:
    coll, raw = cid.split(":", 1)
    return {"cid": cid, "collection": coll, "raw_id": raw, "title": "T",
            "section": "S", "text": "fact " + cid, "score": 0.8, "rank": 1}


def test_search_results_is_still_a_plain_json_list():
    rows = [{"cid": "book:c1", "text": "abcdef"}]
    s = SearchResults(rows, diagnostics={"schema_version": 1, "selected": [{"raw_id": "c1"}]})
    assert isinstance(s, list) and s == rows
    assert s[0]["cid"] == "book:c1"
    assert s.diagnostics["schema_version"] == 1
    assert json.loads(json.dumps(s)) == rows
    assert SearchResults(rows).diagnostics == {}
    assert s == [{"cid": "book:c1", "text": "abcdef"}]


def test_make_diagnostics_contains_all_three_stages_without_text():
    c = [{"id": "a", "rrf": 0.0321234567, "vector_rank": 1, "bm25_rank": None,
          "vector_score": 0.8, "bm25_score": None, "n_paths": 1},
         {"id": "b", "rrf": 0.016, "vector_rank": 2, "bm25_rank": 3,
          "vector_score": 0.7, "bm25_score": 4.5, "n_paths": 2}]
    reranked = [dict(c[1], pre_rank=2, rerank_score=0.91),
                dict(c[0], pre_rank=1, rerank_score=0.82)]
    d = _make_diagnostics("book", "hybrid", 5, c, reranked, reranked[:1])
    assert d["schema_version"] == 1 and d["collection"] == "book" and d["route"] == "hybrid"
    assert d["top_k"] == 5
    assert (d["n_pre_rerank"], d["n_reranked"], d["n_selected"]) == (2, 2, 1)
    assert [x["raw_id"] for x in d["pre_rerank"]] == ["a", "b"]
    assert d["pre_rerank"][0]["pool_rank"] == 1 and d["pre_rerank"][0]["vector_rank"] == 1
    assert d["pre_rerank"][1]["bm25_rank"] == 3 and d["pre_rerank"][1]["n_paths"] == 2
    assert [x["rerank_rank"] for x in d["reranked"]] == [1, 2]
    assert d["reranked"][0]["raw_id"] == "b" and d["reranked"][0]["pre_rank"] == 2
    assert d["selected"][0]["rank"] == 1 and d["selected"][0]["raw_id"] == "b"
    assert "text" not in json.dumps(d)


def _fake_ask(messages, max_tokens, json_mode=False):
    system = messages[0]["content"]
    if "planner of a cross-collection" in system:
        return json.dumps({"intent": "x", "subqueries": [{"collection": "book", "query": "q1"}]}), {"in": 1, "out": 1}
    if "sufficiency judge of a cross-collection" in system:
        return json.dumps({"sufficient": True, "missing": [], "next_queries": []}), {"in": 2, "out": 1}
    return "Answer [book:c1].", {"in": 3, "out": 1}


def test_graph_record_keeps_diagnostics_but_prompt_does_not_receive_them():
    calls = []
    def ask(messages, max_tokens, json_mode=False):
        calls.append(messages)
        return _fake_ask(messages, max_tokens, json_mode)
    def search(collection, query, top_k):
        ev = [_ev("book:c1")]
        diag = {"schema_version": 1, "collection": collection, "route": "hybrid",
                "top_k": top_k, "pre_rerank": [{"raw_id": "c1", "pool_rank": 1}],
                "reranked": [{"raw_id": "c1", "rerank_rank": 1}],
                "selected": [{"raw_id": "c1", "rank": 1}]}
        return SearchResults(ev, diagnostics=diag)
    g = build_research_graph(ask, search, top_k=5, max_rounds=1)
    state = g.invoke(make_initial_state("what?", qid="diag-test", max_rounds=1))
    rec = state["record"]
    assert rec["retrieval_events"] == state["retrieval_events"]
    assert len(rec["retrieval_events"]) == 1
    event = rec["retrieval_events"][0]
    assert event["collection"] == "book" and event["query"] == "q1" and event["round"] == 1
    assert event["diagnostics"]["pre_rerank"][0]["raw_id"] == "c1"
    assert event["diagnostics"]["reranked"][0]["raw_id"] == "c1"
    assert event["diagnostics"]["selected"][0]["raw_id"] == "c1"
    assert event["hits"][0]["cid"] == "book:c1" and event["hits"][0]["round"] == 1
    prompt_text = "\n".join(m["content"] for ms in calls for m in ms)
    assert "pool_rank" not in prompt_text and "rerank_rank" not in prompt_text
    assert rec["answer"] == "Answer [book:c1]."


def test_plain_list_search_still_gets_empty_diagnostics():
    g = build_research_graph(_fake_ask, lambda c, q, k: [_ev("book:c1")], top_k=5, max_rounds=1)
    rec = g.invoke(make_initial_state("what?", qid="plain-test", max_rounds=1))["record"]
    assert rec["retrieval_events"][0]["diagnostics"] == {}
    assert rec["retrieval_events"][0]["hits"][0]["cid"] == "book:c1"


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print("RETRIEVAL DIAGNOSTICS TESTS PASSED: %d/%d (no model load, no LLM API)" % (len(tests), len(tests)))


if __name__ == "__main__":
    main()
