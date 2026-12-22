"""Mock-only tests for the FastAPI/HITL/function-calling layers. No model load, no API calls."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fastapi.testclient import TestClient  # noqa: E402

from mh_agent_loop import ANSWER_SYSTEM  # noqa: E402
from mh_agent_loop_v2 import CLAIM_SYSTEM, GAP_SYSTEM_V2, SKEPTIC_SYSTEM  # noqa: E402
from rag_service.app import create_app  # noqa: E402
from rag_service.tools import (  # noqa: E402
    FUNCTION_TOOLS, RagTools, dispatch_tool_call, get_function_tool_schemas,
)

CIDS = ["c1", "c2", "c3", "c4", "c5", "c6"]
TEXTS = {
    "c1": "Alpha evidence fact one.",
    "c2": "Beta evidence fact two.",
    "c3": "Gamma evidence fact three.",
    "c4": "Delta evidence fact four.",
    "c5": "Epsilon evidence fact five.",
    "c6": "Zeta new evidence fact six.",
}
ANSWER = "Alpha evidence fact one."

GAP_NOT_DONE = {"parts": [{"ask": "which fact?", "covered": False, "evidence": [], "quotes": []}],
                "missing": ["beta detail"], "done": False, "query": "initial gap query"}
GAP_DONE = {"parts": [{"ask": "which fact?", "covered": True, "evidence": [1],
                       "quotes": [ANSWER]}], "missing": [], "done": True, "query": ""}
GAP_DONE_C6 = {"parts": [{"ask": "which new fact?", "covered": True, "evidence": [6],
                          "quotes": [TEXTS["c6"]]}], "missing": [], "done": True, "query": ""}
CLAIM_OK = {"claims": [{"text": ANSWER, "supported": True, "evidence": [1], "quote": ANSWER}],
            "all_ok": True, "missing": [], "query": ""}
SKEPTIC_OK = {"sufficient": True, "missing": [], "query": ""}


class FakeRuntime:
    """A scripted runtime whose ask() recognizes the real prompt constants."""

    def __init__(self, gaps: list[dict]):
        self.text_by_id = dict(TEXTS)
        self.sections = {c: f"Title {c}" for c in CIDS}
        self.gap_script = list(gaps)
        self.gap_calls = 0
        self.search_calls: list[tuple[str, int]] = []
        self.ask_calls: list[str] = []

    def search(self, query: str, top_n: int = 5) -> list[str]:
        self.search_calls.append((query, top_n))
        if query.strip().lower() == "human query":
            return ["c6"]
        return CIDS[:top_n]

    def ask(self, messages: list[dict], max_tokens: int, json_mode: bool = False):
        system = messages[0]["content"]
        if system == GAP_SYSTEM_V2:
            idx = min(self.gap_calls, len(self.gap_script) - 1)
            self.gap_calls += 1
            self.ask_calls.append("gap")
            return json.dumps(self.gap_script[idx], ensure_ascii=False), {"in": 100, "out": 50}
        if system == ANSWER_SYSTEM:
            self.ask_calls.append("answer")
            return ANSWER, {"in": 100, "out": 50}
        if system == CLAIM_SYSTEM:
            self.ask_calls.append("claim")
            return json.dumps(CLAIM_OK, ensure_ascii=False), {"in": 100, "out": 50}
        if system == SKEPTIC_SYSTEM:
            self.ask_calls.append("skeptic")
            return json.dumps(SKEPTIC_OK, ensure_ascii=False), {"in": 100, "out": 50}
        raise AssertionError("fake runtime got an unknown prompt")


def _show(response, label):
    if response.status_code >= 400:
        raise AssertionError(f"{label}: HTTP {response.status_code}: {response.text[:800]}")
    return response.json()


def test_normal_ask(start_dir: Path) -> None:
    rt = FakeRuntime([GAP_DONE])
    app = create_app(runtime=rt, checkpoint_db=start_dir / "normal.sqlite3")
    with TestClient(app) as client:
        h = _show(client.get("/health"), "health")
        assert h["runtime_loaded"] is True and h["max_rounds"] == 2 and h["checkpointer"].endswith("sqlite")
        r = client.post("/api/ask", json={"question": "What is alpha?", "review": False})
        body = _show(r, "normal ask")
        assert body["status"] == "completed", body
        assert body["answer"] == ANSWER and body["stop_reason"] == "done_verified"
        assert body["review"] is None
        assert [e["cid"] for e in body["evidence"]] == CIDS[:5]
        assert len(body["trace"]) == 1 and body["trace"][0]["done"] is True
        assert body["usage"]["gap_in"] == 100 and body["usage"]["ans_in"] == 100
        assert rt.ask_calls == ["gap", "answer", "claim", "skeptic"]
        assert rt.search_calls == [("What is alpha?", 5)]
        # duplicate thread id is rejected; completed thread cannot be resumed
        tid = body["thread_id"]
        assert client.post("/api/ask", json={"question": "again", "thread_id": tid}).status_code == 409
        assert client.post(f"/api/ask/{tid}/resume", json={"action": "continue"}).status_code == 409
        assert client.post("/api/ask", json={"question": "   "}).status_code == 422
        assert client.post(f"/api/ask/{tid}/resume", json={"action": "edit_query"}).status_code == 422
        assert client.post("/api/ask/no-such-thread/resume", json={"action": "continue"}).status_code == 404
        assert h["runtime_loaded"] is True
    print("PASS normal ask: completed, usage preserved, validation/409/404 checks")


def test_hitl_edit_query_survives_restart(start_dir: Path) -> None:
    db = start_dir / "hitl.sqlite3"
    app1 = create_app(runtime=FakeRuntime([GAP_NOT_DONE]), checkpoint_db=db)
    with TestClient(app1) as c1:
        body = _show(c1.post("/api/ask", json={"question": "Q?", "thread_id": "hitl-thread-1", "review": True}), "hitl start")
        assert body["status"] == "needs_review", body
        assert body["answer"] is None and body["stop_reason"] is None
        rv = body["review"]
        assert rv["kind"] == "evidence_review" and rv["gap_done"] is False
        assert rv["proposed_query"] == "initial gap query"
        assert rv["actions"] == ["continue", "edit_query", "stop"]
        assert len(rv["evidence"]) == 5 and rv["round"] == 0
        assert c1.post("/api/ask", json={"question": "dup", "thread_id": "hitl-thread-1"}).status_code == 409
        assert c1.post("/api/ask/hitl-thread-1/resume", json={"action": "continue", "query": "x"}).status_code == 422
    # New app + new engine/connection against the same SQLite file: checkpoint must survive.
    rt2 = FakeRuntime([GAP_DONE_C6])
    app2 = create_app(runtime=rt2, checkpoint_db=db)
    with TestClient(app2) as c2:
        r = c2.post("/api/ask/hitl-thread-1/resume", json={"action": "edit_query", "query": "human query"})
        body = _show(r, "hitl edit resume")
        assert body["status"] == "needs_review", body
        assert rt2.search_calls == [("human query", 5)]
        assert body["queries"] == ["human query"]
        assert [e["cid"] for e in body["evidence"]] == CIDS
        assert body["evidence"][-1]["cid"] == "c6" and body["evidence"][-1]["round"] == 1
        assert body["review"]["round"] == 1 and body["review"]["gap_done"] is True
        assert body["review"]["proposed_query"] == "" and len(body["review"]["evidence"]) == 6
        assert body["trace"][0]["human_review"] == {"action": "edit_query", "query": "human query"}
        assert body["usage"]["gap_in"] == 200 and body["usage"]["gap_out"] == 100
        body = _show(c2.post("/api/ask/hitl-thread-1/resume", json={"action": "continue"}), "hitl final")
        assert body["status"] == "completed" and body["stop_reason"] == "done_verified"
        assert body["answer"] == ANSWER and body["review"] is None
        assert [e["cid"] for e in body["evidence"]][-1] == "c6"
        assert body["trace"][-1]["human_review"] == {"action": "continue", "query": ""}
        assert len(body["trace"]) == 2 and body["trace"][-1]["done"] is True
        assert c2.post("/api/ask/hitl-thread-1/resume", json={"action": "continue"}).status_code == 409
    print("PASS HITL: SQLite interrupt survived restart -> edit_query -> new evidence -> review -> complete")


def test_hitl_stop(start_dir: Path) -> None:
    app = create_app(runtime=FakeRuntime([GAP_NOT_DONE]), checkpoint_db=start_dir / "stop.sqlite3")
    with TestClient(app) as c:
        body = _show(c.post("/api/ask", json={"question": "stop me", "thread_id": "stop-1", "review": True}), "stop ask")
        assert body["status"] == "needs_review"
        body = _show(c.post("/api/ask/stop-1/resume", json={"action": "stop"}), "stop resume")
        assert body["status"] == "completed" and body["stop_reason"] == "human_stop"
        assert body["answer"] == ANSWER and body["trace"][0]["human_review"]["action"] == "stop"
        assert body["queries"] == []
    print("PASS HITL stop -> finalize with stop_reason=human_stop")


def test_function_tools() -> None:
    rt = FakeRuntime([GAP_DONE])
    ts = RagTools(rt)
    assert [t["function"]["name"] for t in FUNCTION_TOOLS] == ["search_kb", "get_evidence"]
    assert get_function_tool_schemas() is not FUNCTION_TOOLS
    res = json.loads(dispatch_tool_call("search_kb", json.dumps({"query": "alpha", "top_k": 2}), ts))
    assert res["top_k"] == 2 and len(res["hits"]) == 2
    assert res["hits"][0]["cid"] == "c1" and res["hits"][0]["title"] == "Title c1"
    assert res["hits"][0]["preview"] == TEXTS["c1"] and res["hits"][0]["chars"] == len(TEXTS["c1"])
    assert rt.search_calls == [("alpha", 2)]
    res = json.loads(dispatch_tool_call("get_evidence", {"cid": "c3"}, ts))
    assert res["found"] is True and res["text"] == TEXTS["c3"] and res["chars"] == len(TEXTS["c3"])
    assert json.loads(dispatch_tool_call("get_evidence", {"cid": "nope"}, ts))["found"] is False
    for name, args in [("unknown", {}), ("search_kb", "not json"), ("search_kb", {"query": "x", "z": 1}),
                       ("search_kb", {"query": "x", "top_k": 0}), ("search_kb", {"query": "  "})]:
        try:
            dispatch_tool_call(name, args, ts)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {name} {args!r}")
    print("PASS function calling: schemas + search_kb previews + get_evidence + validation")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="rag_service_test_") as tmp:
        start = Path(tmp)
        test_normal_ask(start)
        test_hitl_edit_query_survives_restart(start)
        test_hitl_stop(start)
        test_function_tools()
    print("ALL RAG SERVICE MOCK TESTS PASSED")


if __name__ == "__main__":
    main()
