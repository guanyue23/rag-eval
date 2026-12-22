"""Mock-only acceptance tests for the independent chat gateway (chat.v1).

No real LLM, embeddings, network, or production SQLite: fake runtime + temp DB.
Run with the project .venv Python:  python -B tools/test_chat_agent_mock.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

from rag_service.chat_agent import (  # noqa: E402
    AMBIGUOUS_READY_CLARIFICATION, ChatMeter, RESOLVER_FALLBACK, RESOLVER_SYSTEM,
    RESOLVER_USER, _is_broadened_singular_followup, history_window,
)
from rag_service.chat_app import create_chat_app  # noqa: E402
from rag_service.chat_gate import (  # noqa: E402
    RetrieveOnlyGate, SemanticRouterGate, direct_answer, retrieve_decision,
)
from rag_service.chat_schemas import GateDecision  # noqa: E402
from rag_service.cross_budget import (  # noqa: E402
    BudgetExceeded, CostBudget, estimate_input_tokens, usage_cost,
)
from rag_service.research_agent import (  # noqa: E402
    ASSESS_SYSTEM, ANSWER_SYSTEM, PLAN_SYSTEM, PLAN_USER,
)

USAGE = {"resolver": (300, 50), "plan": (200, 40), "assess": (110, 20), "answer": (180, 30)}


class FakeRuntime:
    def __init__(self):
        self.calls = []
        self.attempted = []
        self.search_calls = []
        self.resolver_handler = None
        self.fail_kinds = set()
        self.last_resolver_prompt = ""

    def kinds(self):
        return [c["kind"] for c in self.calls]

    def ask(self, messages, max_tokens, json_mode=False):
        system = messages[0]["content"]
        if system == RESOLVER_SYSTEM:
            kind = "resolver"
        elif system == PLAN_SYSTEM:
            kind = "plan"
        elif system == ASSESS_SYSTEM:
            kind = "assess"
        elif system == ANSWER_SYSTEM:
            kind = "answer"
        else:
            raise AssertionError("unexpected system prompt")
        if kind in self.fail_kinds:
            self.fail_kinds.remove(kind)
            self.attempted.append(kind)
            raise RuntimeError("boom-" + kind)
        self.calls.append({"kind": kind, "messages": messages,
                           "max_tokens": max_tokens, "json_mode": json_mode})
        if kind == "resolver":
            user = messages[1]["content"]
            self.last_resolver_prompt = user
            q = user.split("Current user message:\n", 1)[1].split(
                "\n\nReturn the JSON object only.", 1)[0].strip()
            if self.resolver_handler is not None:
                text = self.resolver_handler(q, user)
            else:
                text = json.dumps({"action": "ready", "resolved_question": q,
                                   "used_turn_ids": []})
        elif kind == "plan":
            text = json.dumps({"subqueries": [{"collection": "book", "query": "mock query"}]})
        elif kind == "assess":
            text = json.dumps({"sufficient": True, "missing": [], "next_queries": []})
        else:
            text = "答案依据 [book:mock1]，重复 [book:mock1]，另见 [book:ghost]。"
        cin, cout = USAGE[kind]
        return text, {"in": cin, "out": cout}

    def search(self, collection, query, top_k):
        self.search_calls.append((collection, query, top_k))
        cid = f"{collection}:mock1"
        return [{"cid": cid, "collection": collection, "raw_id": "mock1",
                 "title": "Mock Title", "section": "Mock Section",
                 "text": "mock evidence text", "score": 1.0, "rank": 1}]


class CallbackGate:
    mode = "test_callback"

    def __init__(self, fn):
        self.fn = fn
        self.questions = []

    def decide(self, question):
        self.questions.append(question)
        return self.fn(question)


def expect(cond, msg):
    if not cond:
        raise AssertionError(msg)


def post(client, message, **ids):
    return client.post("/api/chat", json={"message": message, **ids})


def expected_usage(kinds):
    kin = sum(USAGE[k][0] for k in kinds)
    kout = sum(USAGE[k][1] for k in kinds)
    return kin, kout, usage_cost(kin, kout)


def usage_consistent(body, resolver_kinds, research_kinds):
    u = body["usage"]
    rin = sum(USAGE[k][0] for k in resolver_kinds)
    rout = sum(USAGE[k][1] for k in resolver_kinds)
    sin = sum(USAGE[k][0] for k in research_kinds)
    sout = sum(USAGE[k][1] for k in research_kinds)
    expect(u["resolver"]["calls"] == len(resolver_kinds), "resolver calls")
    expect(u["resolver"]["input_tokens"] == rin and u["resolver"]["output_tokens"] == rout,
           "resolver tokens")
    if research_kinds:
        expect(u["research"] is not None, "research usage present")
        expect(u["research"]["calls"] == len(research_kinds), "research calls")
        expect(u["research"]["input_tokens"] == sin and u["research"]["output_tokens"] == sout,
               "research tokens")
    else:
        expect(u["research"] is None, "research usage null")
    expect(u["total"]["calls"] == len(resolver_kinds) + len(research_kinds), "total calls")
    expect(u["total"]["input_tokens"] == rin + sin and u["total"]["output_tokens"] == rout + sout,
           "total tokens = sum of parts")
    expect(Decimal(str(u["total"]["estimated_cny"])) == usage_cost(rin + sin, rout + sout),
           "total price is computed from summed tokens")


def test_default_health_and_validation():
    with tempfile.TemporaryDirectory() as td:
        app = create_chat_app(checkpoint_db=Path(td) / "chat.sqlite3")
        with TestClient(app) as c:
            h = c.get("/health")
            expect(h.status_code == 200, "health status")
            hb = h.json()
            expect(hb["service"] == "rag-eval-chat" and hb["gate_mode"] == "retrieve_only",
                   "health service/gate")
            expect(hb["runtime_loaded"] is False and hb["direct_enabled"] is False,
                   "no runtime is loaded and direct disabled by default")
            r = post(c, "   ")
            expect(r.status_code == 422 and r.json()["error"]["code"] == "invalid_request",
                   "blank message 422")
            expect(r.json()["usage"]["total"]["calls"] == 0, "validation has zero usage")
            r = post(c, "hello", thread_id="not valid!")
            expect(r.status_code == 422, "invalid thread id 422")
            r = c.post("/api/chat", json={"message": "hello", "unexpected": 1})
            expect(r.status_code == 422, "extra field forbidden")
            r = post(c, "hello", thread_id="missing-thread")
            expect(r.status_code == 404 and r.json()["error"]["code"] == "thread_not_found",
                   "unknown explicit thread 404")
            r = c.get("/api/chat/missing-thread")
            expect(r.status_code == 404, "unknown GET thread 404")
            expect(c.get("/health").json()["runtime_loaded"] is False,
                   "validation/404 does not load runtime")
    print("PASS default health / validation / no runtime loaded")


def test_retrieve_followup_and_usage():
    rt = FakeRuntime()
    with tempfile.TemporaryDirectory() as td:
        app = create_chat_app(runtime=rt, gate=RetrieveOnlyGate(), checkpoint_db=Path(td) / "x.sqlite3")
        with TestClient(app) as c:
            r = post(c, "什么是过拟合？", turn_id="t01_1")
            expect(r.status_code == 200, "first retrieve 200: " + r.text[:300])
            b = r.json()
            tid = b["thread_id"]
            expect(tid.startswith("chat-"), "server generated thread id")
            expect(b["route"] == "retrieve" and b["resolved_question"] == "什么是过拟合？",
                   "passthrough resolved question")
            expect(b["frontdoor"]["resolution"]["action"] == "passthrough", "passthrough")
            expect(b["frontdoor"]["gate"]["route"] == "retrieve" and b["frontdoor"]["gate"]["label"] == "gate_disabled",
                   "default retrieve gate observation")
            expect(b["research"] is not None and b["research"]["qid"] == tid + ":t01_1", "research record qid")
            expect(b["research"]["n_plan"] == 1 and b["research"]["n_assess"] == 1 and b["research"]["n_answer"] == 1,
                   "one planned research round")
            expect(b["research"]["n_retrieval_rounds"] == 1, "one retrieval round")
            expect(b["research"]["citations"]["n_refs"] == 3, "record keeps original citation stats")
            expect(b["research"]["citations"]["n_invalid_refs"] == 1, "invalid citation in record")
            expect(len(b["citations"]) == 1 and b["citations"][0]["cid"] == "book:mock1",
                   "response citations: valid, deduped only")
            expect(b["citations"][0]["title"] == "Mock Title" and b["citations"][0]["section"] == "Mock Section",
                   "citation title/section")
            usage_consistent(b, [], ["plan", "assess", "answer"])
            expect(rt.kinds() == ["plan", "assess", "answer"], "initial call order")
            expect(len(rt.search_calls) == 1 and rt.search_calls[0][:2] == ("book", "mock query"),
                   "one book search")
            expect(rt.search_calls[0][2] == 5, "top_k=5")
            expect(b["abstain"] is False, "answered, not abstain")
            first_elapsed = b["elapsed_ms"]

            def resolver(q, user):
                expect("什么是过拟合？" in user, "resolver sees prior user message")
                expect("它有哪些常见解决办法？" in user, "resolver sees current message")
                return json.dumps({"action": "ready", "resolved_question": "过拟合的常见解决办法有哪些？",
                                   "used_turn_ids": ["t01_1", "not-in-window"]})

            rt.resolver_handler = resolver
            r2 = post(c, "它有哪些常见解决办法？", thread_id=tid, turn_id="t01_2")
            expect(r2.status_code == 200, "followup 200: " + r2.text[:300])
            b2 = r2.json()
            expect(b2["route"] == "retrieve" and b2["resolved_question"] == "过拟合的常见解决办法有哪些？",
                   "rewritten followup used")
            expect(b2["frontdoor"]["resolution"]["action"] == "resolved", "resolution resolved")
            expect(b2["frontdoor"]["resolution"]["used_turn_ids"] == ["t01_1"],
                   "only visible turn ids retained")
            expect(b2["research"]["question"] == "过拟合的常见解决办法有哪些？", "research gets resolved q")
            expect("过拟合的常见解决办法有哪些？" in rt.calls[-3]["messages"][1]["content"],
                   "planner prompt gets resolved q")
            usage_consistent(b2, ["resolver"], ["plan", "assess", "answer"])
            expect(rt.kinds()[-4:] == ["resolver", "plan", "assess", "answer"], "resolver prepended")
            expect(len(rt.search_calls) == 2, "second search after followup")
            got = c.get("/api/chat/" + tid)
            expect(got.status_code == 200 and len(got.json()["turns"]) == 2, "thread read returns two turns")
            expect(got.json()["turns"][0]["elapsed_ms"] == first_elapsed, "first response persisted")
    print("PASS retrieve / followup context resolve / shared usage")


def test_clarify_skips_gate_and_research():
    rt = FakeRuntime()
    with tempfile.TemporaryDirectory() as td:
        app = create_chat_app(runtime=rt, gate=RetrieveOnlyGate(), checkpoint_db=Path(td) / "x.sqlite3")
        with TestClient(app) as c:
            setup = post(c, "什么是过拟合？", turn_id="cl1a")
            expect(setup.status_code == 200, "setup turn")
            tid = setup.json()["thread_id"]
            before_calls = len(rt.calls)
            before_search = len(rt.search_calls)
            rt.resolver_handler = lambda q, user: json.dumps(
                {"action": "clarify", "clarification": "你是指过拟合还是欠拟合？", "used_turn_ids": []})
            r = post(c, "那个呢？", thread_id=tid, turn_id="cl1b")
            expect(r.status_code == 200, "clarify is normal 200: " + r.text[:300])
            b = r.json()
            expect(b["route"] == "clarify" and b["status"] == "needs_clarification", "clarify shape")
            expect(b["answer"] is None and b["resolved_question"] is None, "no answer on clarify")
            expect(b["research"] is None and b["citations"] == [] and b["abstain"] is False, "no retrieval on clarify")
            expect(b["frontdoor"]["resolution"] == {"action": "clarify", "used_turn_ids": []}, "resolution clarify")
            expect(b["frontdoor"]["gate"] is None, "gate must not run on clarify")
            expect(b["clarification"] == "你是指过拟合还是欠拟合？", "clarification text")
            usage_consistent(b, ["resolver"], [])
            expect(len(rt.calls) == before_calls + 1 and rt.kinds()[-1] == "resolver", "only resolver called")
            expect(len(rt.search_calls) == before_search, "no search on clarify")

            rt.resolver_handler = lambda q, user: "not json at all"
            r = post(c, "我还是没说清楚", thread_id=tid, turn_id="cl1c")
            b = r.json()
            expect(r.status_code == 200 and b["route"] == "clarify", "parse failure is safe clarify")
            expect(b["clarification"] == RESOLVER_FALLBACK, "parse failure fallback text")
            usage_consistent(b, ["resolver"], [])
            expect(len(rt.search_calls) == before_search, "parse failure did not search")
    print("PASS clarify / parse error no gate, research or search")


def test_ambiguous_singular_followup_is_clarified_not_broadened():
    broadened = "PEFT 的 LoRA 初始化文档中，默认与 gaussian 设置时权重 A 各用什么分布？"
    assert _is_broadened_singular_followup("那它到底是哪种分布？", broadened)
    assert not _is_broadened_singular_followup("我问的是默认初始化。",
                                               "PEFT 的 LoRA 默认初始化时权重 A 用什么分布？")
    assert not _is_broadened_singular_followup("默认和 gaussian 两种情况分别用什么分布？", broadened)
    rt = FakeRuntime()
    with tempfile.TemporaryDirectory() as td:
        app = create_chat_app(runtime=rt, gate=RetrieveOnlyGate(), checkpoint_db=Path(td) / "amb.sqlite3")
        with TestClient(app) as c:
            setup = post(c, "PEFT 默认和 gaussian 时权重 A 各是什么分布？", turn_id="amb1a")
            assert setup.status_code == 200
            tid = setup.json()["thread_id"]
            before_calls, before_search = len(rt.calls), len(rt.search_calls)
            rt.resolver_handler = lambda q, user: json.dumps(
                {"action": "ready", "resolved_question": broadened, "used_turn_ids": ["amb1a"]})
            r = post(c, "那它到底是哪种分布？", thread_id=tid, turn_id="amb1b")
            assert r.status_code == 200, r.text[:300]
            b = r.json()
            assert b["route"] == "clarify" and b["status"] == "needs_clarification"
            assert b["answer"] is None and b["resolved_question"] is None and b["research"] is None
            assert b["clarification"] == AMBIGUOUS_READY_CLARIFICATION
            assert b["frontdoor"]["resolution"] == {"action": "clarify", "used_turn_ids": ["amb1a"]}
            usage_consistent(b, ["resolver"], [])
            assert len(rt.calls) == before_calls + 1 and rt.kinds()[-1] == "resolver"
            assert len(rt.search_calls) == before_search, "guard blocked gate/research/search"
    print("PASS ambiguous singular follow-up is clarified, not broadened")


def test_gate_direct_fallbacks_and_recap():
    def gate_fn(q):
        if q == "你好":
            return GateDecision(route="direct", label="greeting", confidence=.99,
                                threshold=.9, fallback=False)
        if q == "低置信问题":
            return GateDecision(route="direct", label="greeting", confidence=.2,
                                threshold=.9, fallback=False)
        if q == "非法标签问题":
            return GateDecision(route="direct", label="weather", confidence=.99,
                                threshold=.9, fallback=False)
        if q == "谢谢":
            return GateDecision(route="direct", label="thanks", confidence=.99,
                                threshold=.9, fallback=False)
        if q == "我刚才问了什么":
            return GateDecision(route="direct", label="recap", confidence=.99,
                                threshold=.9, fallback=False)
        if q == "故障问题":
            raise RuntimeError("gate exploded")
        return retrieve_decision("other", fallback=False)

    gate = CallbackGate(gate_fn)
    rt = FakeRuntime()
    with tempfile.TemporaryDirectory() as td:
        app = create_chat_app(runtime=rt, gate=gate, checkpoint_db=Path(td) / "x.sqlite3")
        with TestClient(app) as c:
            r = post(c, "你好", turn_id="d1a")
            expect(r.status_code == 200, "direct 200: " + r.text[:300])
            b = r.json()
            expect(b["route"] == "direct" and b["research"] is None, "direct has no research")
            expect(b["citations"] == [] and b["usage"]["total"]["calls"] == 0, "direct is template zero LLM")
            expect("你好" in b["answer"] and b["frontdoor"]["gate"]["label"] == "greeting", "greeting template")
            expect(rt.calls == [] and rt.search_calls == [], "direct no model/search")
            expect(b["frontdoor"]["resolution"]["action"] == "passthrough", "no history passthrough")

            r = post(c, "低置信问题", turn_id="d2a")
            b = r.json()
            expect(r.status_code == 200 and b["route"] == "retrieve", "low confidence demoted")
            expect(b["frontdoor"]["gate"]["route"] == "retrieve" and b["frontdoor"]["gate"]["fallback"] is True,
                   "low confidence fallback true")
            expect(b["frontdoor"]["gate"]["confidence"] == .2, "observation keeps confidence")
            expect(b["research"] is not None, "demoted turn does research")
            usage_consistent(b, [], ["plan", "assess", "answer"])

            r = post(c, "非法标签问题", turn_id="d3a")
            b = r.json()
            expect(r.status_code == 200 and b["route"] == "retrieve" and b["frontdoor"]["gate"]["label"] == "weather",
                   "non-whitelisted direct is demoted")
            expect(b["frontdoor"]["gate"]["fallback"] is True, "illegal label fallback")

            r = post(c, "故障问题", turn_id="d4a")
            b = r.json()
            expect(r.status_code == 200 and b["route"] == "retrieve" and b["frontdoor"]["gate"]["label"] == "gate_error",
                   "gate exception falls back to retrieve")
            expect(b["frontdoor"]["gate"]["fallback"] is True, "gate error marked fallback")

            # Direct after history still passes through the resolver (memory owner), but no research.
            rt2 = FakeRuntime()
            rt2.resolver_handler = lambda q, user: json.dumps(
                {"action": "ready", "resolved_question": "谢谢", "used_turn_ids": ["d5a"]})
            app2 = create_chat_app(runtime=rt2, gate=gate, checkpoint_db=Path(td) / "y.sqlite3")
            with TestClient(app2) as c2:
                first = post(c2, "资料问题", turn_id="d5a").json()
                expect(first["route"] == "retrieve", "setup retrieve")
                tid5 = first["thread_id"]
                r = post(c2, "多谢", thread_id=tid5, turn_id="d5b")
                b = r.json()
                expect(b["route"] == "direct" and b["answer"] == "不客气。", "direct thanks after history")
                usage_consistent(b, ["resolver"], [])
                expect(rt2.kinds()[-1] == "resolver" and b["research"] is None, "resolver but no research")
                # Resolver returns the standalone recap question; template uses the stored real user message.
                rt2.resolver_handler = lambda q, user: json.dumps(
                    {"action": "ready", "resolved_question": "我刚才问了什么", "used_turn_ids": ["d5b"]})
                r = post(c2, "我刚才问了什么", thread_id=tid5, turn_id="d5c")
                b = r.json()
                expect(b["route"] == "direct" and b["frontdoor"]["gate"]["label"] == "recap", "recap direct")
                expect(b["answer"] == "你上一条消息是：多谢", "recap reads stored user message: " + str(b["answer"]))
            unit = direct_answer("recap", [{"turn_id": "x", "message": "原问题",
                                             "response": {"question": "原问题"}}])
            expect(unit == "你上一条消息是：原问题", "recap helper direct input")
    print("PASS gate direct / low-confidence / illegal label / exception / recap")


def test_idempotency_conflict_busy_and_autogen():
    rt = FakeRuntime()
    with tempfile.TemporaryDirectory() as td:
        app = create_chat_app(runtime=rt, gate=RetrieveOnlyGate(), checkpoint_db=Path(td) / "x.sqlite3")
        with TestClient(app) as c:
            r = post(c, "固定的问题", turn_id="idem1")
            expect(r.status_code == 200, "setup idempotency turn")
            body = r.json()
            tid = body["thread_id"]
            calls = len(rt.calls); searches = len(rt.search_calls)
            r2 = post(c, "固定的问题", thread_id=tid, turn_id="idem1")
            expect(r2.status_code == 200 and r2.json() == body, "same turn replays exact response")
            expect(len(rt.calls) == calls and len(rt.search_calls) == searches, "replay has zero new calls")
            r3 = post(c, "不同的问题", thread_id=tid, turn_id="idem1")
            expect(r3.status_code == 409 and r3.json()["error"]["code"] == "turn_id_conflict",
                   "same id different message 409")
            expect(r3.json()["usage"]["total"]["calls"] == 0, "conflict zero usage")
            st = app.state
            lock = st.thread_locks[tid]
            expect(lock.acquire(blocking=False), "test can hold thread lock")
            try:
                r4 = post(c, "另一个问题", thread_id=tid, turn_id="idem2")
                expect(r4.status_code == 409 and r4.json()["error"]["code"] == "thread_busy",
                       "busy thread 409")
                expect(r4.json()["error"]["retryable"] is True, "busy retryable")
                expect(r4.json()["usage"]["total"]["calls"] == 0, "busy zero usage")
            finally:
                lock.release()
            r5 = post(c, "自动创建线程的问题")
            expect(r5.status_code == 200, "autogen thread")
            b = r5.json()
            expect(b["thread_id"].startswith("chat-") and b["turn_id"].startswith("t"), "autogenerated ids")
            expect(len(b["thread_id"]) <= 64 and len(b["turn_id"]) <= 64, "autogen ids within pattern")
            expect(c.get("/api/chat/" + b["thread_id"]).status_code == 200, "autogen thread readable")
    print("PASS idempotency / turn conflict / thread busy / auto ids")


def test_sqlite_persistence_across_apps():
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "persist.sqlite3"
        rt1 = FakeRuntime()
        app1 = create_chat_app(runtime=rt1, gate=RetrieveOnlyGate(), checkpoint_db=db)
        with TestClient(app1) as c:
            r = post(c, "什么是过拟合？", turn_id="p1")
            expect(r.status_code == 200, "first app turn")
            tid = r.json()["thread_id"]
        expect(db.exists(), "sqlite summary file exists")

        rt2 = FakeRuntime()
        rt2.resolver_handler = lambda q, user: json.dumps(
            {"action": "ready", "resolved_question": "过拟合有什么解决办法？", "used_turn_ids": ["p1"]})
        app2 = create_chat_app(runtime=rt2, gate=RetrieveOnlyGate(), checkpoint_db=db)
        with TestClient(app2) as c:
            r = post(c, "它有什么解决办法？", thread_id=tid, turn_id="p2")
            expect(r.status_code == 200, "second app can resume same thread: " + r.text[:300])
            b = r.json()
            expect(b["frontdoor"]["resolution"]["action"] == "resolved", "persisted history used after restart")
            expect(b["frontdoor"]["resolution"]["used_turn_ids"] == ["p1"], "persisted turn id visible")
            expect(b["resolved_question"] == "过拟合有什么解决办法？", "resolved after restart")
            usage_consistent(b, ["resolver"], ["plan", "assess", "answer"])
            expect("什么是过拟合？" in rt2.last_resolver_prompt, "restart loaded previous visible messages")
            got = c.get("/api/chat/" + tid).json()
            expect(len(got["turns"]) == 2 and got["turns"][0]["turn_id"] == "p1", "both turns persisted")
    print("PASS SQLite checkpointer persists messages/turns across app instances")


def test_shared_budget_stops_before_second_call():
    rt = FakeRuntime()
    msgs1 = [{"role": "system", "content": RESOLVER_SYSTEM},
             {"role": "user", "content": RESOLVER_USER.format(history="[t1] user: q\\n[t1] assistant: a",
                                                                 question="它是什么？")}]
    msgs2 = [{"role": "system", "content": PLAN_SYSTEM},
             {"role": "user", "content": PLAN_USER.format(question="x" * 2000)}]
    reserve1 = (Decimal(estimate_input_tokens(msgs1)) * 2 + Decimal(300) * 8) / Decimal(1_000_000)
    budget = CostBudget(reserve1)
    meter = ChatMeter(rt, budget)
    meter.ask("resolver")(msgs1, 300, True)
    expect(rt.kinds() == ["resolver"], "resolver allowed")
    try:
        meter.ask("research")(msgs2, 500, True)
        raise AssertionError("second call should be blocked")
    except BudgetExceeded:
        pass
    expect(budget.blocked is True, "budget blocked flag")
    expect(rt.kinds() == ["resolver"], "blocked call never touches runtime")
    u = meter.usage_payload(research=True)
    expect(u["resolver"]["calls"] == 1 and u["research"]["calls"] == 0, "shared meter shows one paid call")
    expect(u["total"]["calls"] == 1, "blocked call not counted as API call")
    expect(Decimal(u["total"]["estimated_cny"]) == usage_cost(*USAGE["resolver"]), "settled resolver cost")
    print("PASS shared budget blocks research after paid resolver without touching runtime")


def test_tiny_budget_429_and_provider_error_502():
    rt = FakeRuntime()
    with tempfile.TemporaryDirectory() as td:
        app = create_chat_app(runtime=rt, gate=RetrieveOnlyGate(),
                              checkpoint_db=Path(td) / "budget.sqlite3", max_cost_cny="0.0001")
        with TestClient(app) as c:
            r = post(c, "需要检索的问题", turn_id="b1")
            expect(r.status_code == 429, "tiny budget 429: " + r.text[:300])
            b = r.json()
            expect(b["error"]["code"] == "budget_exhausted", "budget code")
            expect(b["usage"]["total"]["calls"] == 0, "rejected reservation counts zero calls")
            expect(rt.calls == [] and rt.attempted == [], "no runtime ask attempted")
            expect(rt.search_calls == [], "no search attempted")

    rt = FakeRuntime()
    rt.fail_kinds.add("plan")
    with tempfile.TemporaryDirectory() as td:
        app = create_chat_app(runtime=rt, gate=RetrieveOnlyGate(), checkpoint_db=Path(td) / "b.sqlite3")
        with TestClient(app) as c:
            r = post(c, "会失败的问题", turn_id="f1")
            expect(r.status_code == 502, "provider error 502: " + r.text[:300])
            b = r.json()
            expect(b["error"]["code"] == "upstream_error", "upstream code")
            expect("boom-plan" in b["error"]["message"], "provider context visible")
            expect(b["usage"]["research"]["calls"] == 1, "failed attempt counted")
            expect(Decimal(str(b["usage"]["total"]["estimated_cny"])) > 0, "aborted reservation charged")
            expect(rt.attempted == ["plan"], "one failed provider attempt")
    print("PASS budget rejection 429 costs zero / provider error 502 reports charged usage")


def test_history_window_and_semantic_router_gate_contract():
    ms = [HumanMessage("q1"), AIMessage("a1"), HumanMessage("q2"), AIMessage("a2"),
          HumanMessage("q3"), AIMessage("a3")]
    ts = [{"turn_id": "t1"}, {"turn_id": "t2"}, {"turn_id": "t3"}]
    w = history_window(ms, ts, 2, 1000)
    expect([x["turn_id"] for x in w] == ["t2", "t3"], "newest 2 turns only")
    w2 = history_window(ms, ts, 5, len("q3") + len("a3"))
    expect([x["turn_id"] for x in w2] == ["t3"], "char cap drops older whole turn")
    w3 = history_window(ms, ts, 5, 1)
    expect([x["turn_id"] for x in w3] == ["t3"], "newest pair kept even if over cap")
    expect(history_window(ms, ts, 0, 100) == [], "max turns 0 disables history")

    class Choice:
        def __init__(self, name, confidence):
            self.name = name
            self.confidence = confidence
            self.calibrated = True

    class Router:
        def __init__(self, choice, calibrated=True):
            self.choice = choice
            self.calibrated = calibrated
            self.calls = []

        def __call__(self, question, limit=1, threshold=None):
            self.calls.append((question, limit, threshold))
            return self.choice

    router = Router(Choice("greeting", .95))
    gate = SemanticRouterGate(router, threshold=.9)
    d = gate.decide("你好")
    expect(d.route == "direct" and d.label == "greeting", "calibrated whitelist high confidence direct")
    router.choice = Choice("weather", .99)
    d = gate.decide("天气")
    expect(d.route == "retrieve" and d.label == "weather" and d.fallback is False,
           "calibrated non-whitelist route is retrieve")
    router.choice = Choice("greeting", .2)
    d = gate.decide("你好")
    expect(d.route == "retrieve" and d.fallback is True, "below threshold fail safe")
    router.choice = Choice("greeting", .99)
    router.calibrated = False
    d = gate.decide("你好")
    expect(d.route == "retrieve" and d.label == "gate_not_calibrated", "uncalibrated never direct")
    expect(router.calls == [("你好", 1, .9), ("天气", 1, .9), ("你好", 1, .9)],
           "uncalibrated router is not called")
    print("PASS history window limits / semantic-router gate adapter contract with fake router")


def test_lazy_runtime_direct_without_models_and_unavailable_503():
    def must_not_load():
        raise AssertionError("a no-history direct turn must not load the retrieval runtime")

    direct_gate = CallbackGate(lambda q: GateDecision(
        route="direct", label="greeting", confidence=.99, threshold=.9, fallback=False))
    with tempfile.TemporaryDirectory() as td:
        app = create_chat_app(runtime_factory=must_not_load, gate=direct_gate,
                              checkpoint_db=Path(td) / "lazy.sqlite3")
        with TestClient(app) as c:
            r = post(c, "你好", turn_id="lazy1")
            expect(r.status_code == 200 and r.json()["route"] == "direct", "direct before runtime load")
            expect(r.json()["usage"]["total"]["calls"] == 0, "direct uses zero model calls")
            expect(app.state.runtime is None, "direct did not construct runtime")
            expect(c.get("/health").json()["runtime_loaded"] is False, "health remains unloaded")

    def unavailable():
        raise RuntimeError("missing index in test")

    with tempfile.TemporaryDirectory() as td:
        app = create_chat_app(runtime_factory=unavailable, gate=RetrieveOnlyGate(),
                              checkpoint_db=Path(td) / "bad.sqlite3")
        with TestClient(app) as c:
            r = post(c, "必须检索的问题", turn_id="bad1")
            expect(r.status_code == 503, "runtime load failure is 503: " + r.text[:300])
            b = r.json()
            expect(b["error"]["code"] == "runtime_unavailable", "runtime code")
            expect("missing index in test" in b["error"]["message"], "cause is visible")
            expect(b["usage"]["total"]["calls"] == 0, "failed load spent nothing")
    print("PASS direct skips runtime construction / missing runtime returns 503")


def main():
    test_default_health_and_validation()
    test_retrieve_followup_and_usage()
    test_clarify_skips_gate_and_research()
    test_ambiguous_singular_followup_is_clarified_not_broadened()
    test_gate_direct_fallbacks_and_recap()
    test_idempotency_conflict_busy_and_autogen()
    test_sqlite_persistence_across_apps()
    test_shared_budget_stops_before_second_call()
    test_tiny_budget_429_and_provider_error_502()
    test_history_window_and_semantic_router_gate_contract()
    test_lazy_runtime_direct_without_models_and_unavailable_503()
    print("CHAT GATEWAY MOCK TESTS PASSED (no real LLM / no network / temp SQLite)")


if __name__ == "__main__":
    main()