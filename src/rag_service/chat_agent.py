"""Outer chat gateway: short-term thread memory + retrieval gate + existing research graph.

ChatState persists only visible user/assistant text for context_resolve.  The
original cross-collection ResearchState is compiled independently per retrieve
turn and its record is embedded unchanged in the response.  No model is loaded
at import time and no network call occurs until the app invokes this graph.
"""
from __future__ import annotations

import json
import re
import time
from typing import Annotated, Any, Callable, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from rag_service.chat_gate import DIRECT_LABELS, direct_answer, GateDecision, retrieve_decision
from rag_service.chat_schemas import ChatResponse, ChatUsage, GateObservation, Resolution
from rag_service.cross_budget import BudgetExceeded, CostBudget
from rag_service.research_agent import build_research_graph, make_initial_state

DEFAULT_MAX_ROUNDS = 3
DEFAULT_MAX_HISTORY_TURNS = 3
DEFAULT_MAX_HISTORY_CHARS = 3000
DEFAULT_MAX_COST_CNY = "0.10"
RESOLVER_MAX_TOKENS = 300
RESOLVER_FALLBACK = "请把刚才的问题写成完整一句，我再检索。"

_CITE_RE = re.compile(r"\[((?:book|hetero|news):[^\]\s]+)\]")


class ChatUpstreamError(RuntimeError):
    """A provider call inside the turn failed; response should be HTTP 502 with usage."""


class ChatState(TypedDict, total=False):
    messages: Annotated[list[Any], add_messages]
    turns: list[dict]
    current: dict
    resolved_question: str | None
    resolution: dict | None
    gate: dict | None
    clarification: str | None
    research: dict | None
    response: dict | None
    answer_text: str | None
    resolver_error: str | None


class ChatMeter:
    """Per-turn accounting shared by context_resolve and the research graph."""

    def __init__(self, runtime: Any, budget: CostBudget,
                 runtime_loader: Callable[[], Any] | None = None) -> None:
        self.runtime = runtime
        self.runtime_loader = runtime_loader
        self.budget = budget
        self.started = time.perf_counter()
        self.parts: dict[str, dict] = {
            "resolver": {"input_tokens": 0, "output_tokens": 0, "calls": 0},
            "research": {"input_tokens": 0, "output_tokens": 0, "calls": 0},
        }
        self.failures: list[str] = []

    def get_runtime(self) -> Any:
        """Load the retrieval runtime only when a node actually needs it."""
        if self.runtime is None:
            if self.runtime_loader is None:
                raise RuntimeError("chat runtime is not configured")
            self.runtime = self.runtime_loader()
        return self.runtime

    def ask(self, part: str) -> Callable[..., tuple]:
        if part not in self.parts:
            raise ValueError(f"unknown usage part: {part}")

        def ask(messages: list[dict], max_tokens: int, json_mode: bool = False):
            ticket = self.budget.reserve(messages, max_tokens)
            try:
                raw, usage = self.get_runtime().ask(messages, max_tokens, json_mode)
            except Exception as exc:
                # CostBudget charges the full reservation when the outcome is unknown.
                self.budget.abort(ticket, f"{type(exc).__name__}: {exc}")
                self.parts[part]["calls"] += 1
                self.failures.append(f"{part}: {type(exc).__name__}: {exc}"[:400])
                raise
            self.budget.settle(ticket, usage)
            self.parts[part]["input_tokens"] += int(usage.get("in", 0))
            self.parts[part]["output_tokens"] += int(usage.get("out", 0))
            self.parts[part]["calls"] += 1
            return raw, usage
        return ask

    def usage_payload(self, research: bool | None = None) -> dict:
        snap = self.budget.snapshot()
        if research is None:
            research = self.parts["research"]["calls"] > 0
        return {
            "resolver": dict(self.parts["resolver"]),
            "research": dict(self.parts["research"]) if research else None,
            "total": {
                "input_tokens": int(snap["input_tokens"]),
                "output_tokens": int(snap["output_tokens"]),
                "calls": int(snap["calls"]),
                "estimated_cny": str(snap["spent_cny"]),
            },
        }


def _meter_from_config(config: RunnableConfig | None) -> ChatMeter:
    meter = (config or {}).get("configurable", {}).get("chat_meter")
    if meter is None:
        raise RuntimeError("chat_meter is missing from graph config")
    return meter


def history_window(messages: list[Any], turns: list[dict], max_turns: int,
                   max_chars: int) -> list[dict]:
    """Select newest complete visible turns; always keep the newest pair.

    Char count covers user + assistant text.  Oldest whole pairs are dropped
    until the window fits; the newest pair is kept even if it alone is longer
    than the cap (the current user message is never trimmed).
    """
    if max_turns <= 0 or max_chars <= 0:
        return []
    n = min(len(messages) // 2, len(turns))
    pairs: list[dict] = []
    for i in range(n):
        h, a = messages[2 * i], messages[2 * i + 1]
        if not isinstance(h, HumanMessage) or not isinstance(a, AIMessage):
            continue
        tid = str(turns[i].get("turn_id") or "")
        pairs.append({"turn_id": tid, "user": str(h.content), "assistant": str(a.content)})
    pairs = pairs[-int(max_turns):]
    chosen: list[dict] = []
    total = 0
    for pair in reversed(pairs):
        size = len(pair["user"]) + len(pair["assistant"])
        if chosen and total + size > max_chars:
            break
        chosen.append(pair)
        total += size
    chosen.reverse()
    return chosen


def _format_history(pairs: list[dict]) -> str:
    lines: list[str] = []
    for pair in pairs:
        lines.append(f"[{pair['turn_id']}] user: {pair['user']}")
        lines.append(f"[{pair['turn_id']}] assistant: {pair['assistant']}")
    return "\n".join(lines)


RESOLVER_SYSTEM = (
    "You are the context resolver of a three-collection research chat. Your ONLY job is follow-up "
    "reference resolution, not answering. Rewrite the current user message into a standalone question "
    "using only the visible previous conversation, or ask one clarifying question if the reference is ambiguous.\n"
    "Rules:\n"
    "1. Use only information appearing in the provided conversation window. Do not use outside knowledge.\n"
    "2. The current user message takes precedence over older assistant answers.\n"
    "3. If the current message is already independent, keep its intent and wording as unchanged as possible; "
    "do not add constraints or answers.\n"
    "4. Clarify when the current message has multiple reasonable referents, or would require guessing which "
    "parameter/example/value is meant. In particular, if the previous assistant answer presented two or more "
    "alternatives with different answers (two settings, two fields, two datasets/examples) and the user asks a "
    "singular follow-up such as 那它到底是哪种… without selecting one, choose clarify. A singular follow-up is "
    "NOT ready merely because both interpretation cases can be repeated; do not turn it into a question that "
    "asks for all/各/分别. Only choose ready when the current message selects one alternative or only one is "
    "reasonable; then carry that selection into the standalone question. Ask one concrete question about what "
    "the user means.\n"
    "5. Do not answer the knowledge question and do not write retrieval subqueries or source names.\n"
    "6. Return ONE JSON object only, in one of these two exact shapes:\n"
    '{"action":"ready","resolved_question":"standalone question","used_turn_ids":["t1"]}\n'
    '{"action":"clarify","clarification":"one concrete clarifying question","used_turn_ids":[]}\n'
    "used_turn_ids may contain only IDs from the provided window; list only the past turns you actually used."
)
RESOLVER_USER = (
    "Previous visible conversation (oldest to newest):\n{history}\n\n"
    "Current user message:\n{question}\n\n"
    "Return the JSON object only."
)


def _json_object(raw: str) -> dict | None:
    s = str(raw or "").strip()
    if s.startswith(chr(96) * 3):
        s = s[3:].lstrip()
        if s[:4].lower() == "json":
            s = s[4:].lstrip()
    if s.endswith(chr(96) * 3):
        s = s[:-3].strip()
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        obj = json.loads(s[i:j + 1])
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


_ANAPHOR_RE = re.compile(r"它|这个|那个|这种|那种|前者|后者|该(?:项|值|设置|参数|模型|方法|分布)|\b(?:it|this|that|they)\b", re.I)
_SINGLE_WH_RE = re.compile(r"哪(?:种|个|一项|一个)|什么|啥|多少|谁|如何|怎么|\b(?:what|which|how many|who)\b", re.I)
_MULTI_SCOPE_RE = re.compile(r"各|分别|两者|两种|both|each|respectively", re.I)
AMBIGUOUS_READY_CLARIFICATION = "你指的是上一个回答中的哪一种情况？请写明具体对象或条件，我再检索。"


def _is_broadened_singular_followup(message: str, resolved: str) -> bool:
    """Narrow deterministic backstop for a failed ready resolution (no API call).

    A short anaphoric wh-question is turned into an all/各/分别 question, introducing
    multiple targets the user never asked for. That is the failure mode observed when
    a previous answer contrasted default and non-default settings. Prompt rule 4 tells
    the model to clarify; this guard catches the most obvious form if it still slips.
    """
    msg = str(message or "").strip()
    res = str(resolved or "")
    if not _ANAPHOR_RE.search(msg) or not _SINGLE_WH_RE.search(msg):
        return False
    return bool(_MULTI_SCOPE_RE.search(res)) and not bool(_MULTI_SCOPE_RE.search(msg))


def _validated_resolution(obj: dict | None, window_ids: set[str]) -> dict | None:
    if not isinstance(obj, dict):
        return None
    action = str(obj.get("action") or "").strip().lower()
    raw_ids = obj.get("used_turn_ids")
    used = [str(x) for x in raw_ids if str(x) in window_ids] if isinstance(raw_ids, list) else []
    if action == "clarify":
        clarification = str(obj.get("clarification") or "").strip()
        if not clarification or len(clarification) > 1000:
            return None
        return {"action": "clarify", "clarification": clarification, "used_turn_ids": used}
    if action in {"ready", "resolved"}:
        resolved = str(obj.get("resolved_question") or "").strip()
        if not resolved or len(resolved) > 4000:
            return None
        return {"action": "resolved", "resolved_question": resolved, "used_turn_ids": used}
    return None


def _derive_citations(answer: str, evidence: list[dict]) -> list[dict]:
    by_id = {str(e.get("cid")): e for e in evidence or [] if e.get("cid")}
    seen: set[str] = set()
    out: list[dict] = []
    for match in _CITE_RE.finditer(str(answer or "")):
        cid = match.group(1)
        if cid not in by_id or cid in seen:
            continue
        seen.add(cid)
        e = by_id[cid]
        out.append({"cid": cid, "title": str(e.get("title") or ""),
                    "section": str(e.get("section") or "")})
    return out


def build_chat_graph(gate: Any, *, max_rounds: int = DEFAULT_MAX_ROUNDS,
                     max_history_turns: int = DEFAULT_MAX_HISTORY_TURNS,
                     max_history_chars: int = DEFAULT_MAX_HISTORY_CHARS,
                     checkpointer: Any = None):
    """Compile the outer LangGraph graph. A ChatMeter is passed per invoke."""
    max_rounds = max(1, int(max_rounds))

    def begin_turn(state: ChatState) -> dict:
        return {"resolved_question": None, "resolution": None, "gate": None,
                "clarification": None, "research": None, "response": None,
                "answer_text": None, "resolver_error": None}

    def resolve(state: ChatState, config: RunnableConfig) -> dict:
        current = state.get("current") or {}
        question = str(current.get("message") or "").strip()
        pairs = history_window(state.get("messages") or [], state.get("turns") or [],
                               max_history_turns, max_history_chars)
        if not pairs:
            return {"resolved_question": question,
                    "resolution": {"action": "passthrough", "used_turn_ids": []}}
        meter = _meter_from_config(config)
        msgs = [{"role": "system", "content": RESOLVER_SYSTEM},
                {"role": "user", "content": RESOLVER_USER.format(
                    history=_format_history(pairs), question=question)}]
        raw, _usage = meter.ask("resolver")(msgs, RESOLVER_MAX_TOKENS, True)
        obj = _json_object(raw)
        window_ids = {p["turn_id"] for p in pairs if p["turn_id"]}
        parsed = _validated_resolution(obj, window_ids)
        if parsed is None:
            return {"resolved_question": None, "resolver_error": "parse_error",
                    "clarification": RESOLVER_FALLBACK,
                    "resolution": {"action": "clarify", "used_turn_ids": []}}
        if parsed["action"] == "clarify":
            return {"resolved_question": None,
                    "clarification": parsed["clarification"],
                    "resolution": {"action": "clarify", "used_turn_ids": parsed["used_turn_ids"]}}
        if _is_broadened_singular_followup(question, parsed["resolved_question"]):
            return {"resolved_question": None,
                    "resolver_error": "ambiguous_ready_guard",
                    "clarification": AMBIGUOUS_READY_CLARIFICATION,
                    "resolution": {"action": "clarify", "used_turn_ids": parsed["used_turn_ids"]}}
        return {"resolved_question": parsed["resolved_question"],
                "resolution": {"action": "resolved", "used_turn_ids": parsed["used_turn_ids"]}}

    def route_after_resolve(state: ChatState) -> str:
        return "finalize" if (state.get("resolution") or {}).get("action") == "clarify" else "gate"

    def gate_node(state: ChatState) -> dict:
        q = str(state.get("resolved_question") or "")
        try:
            decision = gate.decide(q)
            if isinstance(decision, dict):
                decision = GateDecision.model_validate(decision)
            elif not isinstance(decision, GateDecision):
                raise TypeError("gate must return GateDecision or dict")
        except Exception:
            decision = retrieve_decision("gate_error", fallback=True)
        if decision.route == "direct":
            template = direct_answer(decision.label, state.get("turns") or [])
            strong_enough = (
                decision.label in DIRECT_LABELS and template is not None and
                not decision.fallback and decision.confidence is not None and
                decision.threshold is not None and decision.confidence >= decision.threshold
            )
            if not strong_enough:
                decision = retrieve_decision(
                    str(decision.label or "invalid_direct_label"), fallback=True,
                    confidence=decision.confidence, threshold=decision.threshold)
        return {"gate": GateObservation(
            route=decision.route, label=str(decision.label), confidence=decision.confidence,
            threshold=decision.threshold, fallback=decision.fallback).model_dump()}

    def route_after_gate(state: ChatState) -> str:
        return "direct_answer" if (state.get("gate") or {}).get("route") == "direct" else "research_node"

    def direct_answer_node(state: ChatState) -> dict:
        gate_dict = state.get("gate") or {}
        text = direct_answer(str(gate_dict.get("label") or ""), state.get("turns") or [])
        if text is None:
            raise RuntimeError("direct gate label has no template")
        return {"answer_text": text}

    def research_node(state: ChatState, config: RunnableConfig) -> dict:
        meter = _meter_from_config(config)
        runtime = meter.get_runtime()
        current = state.get("current") or {}
        qid = f"{current.get('thread_id')}:{current.get('turn_id')}"
        inner = build_research_graph(
            ask=meter.ask("research"), search=runtime.search, top_k=5,
            max_rounds=max_rounds, checkpointer=None)
        init = make_initial_state(str(state.get("resolved_question") or ""), qid=qid,
                                  max_rounds=max_rounds)
        out = inner.invoke(init)
        record = out.get("record")
        if not isinstance(record, dict):
            raise ChatUpstreamError("research graph returned no record")
        if meter.budget.blocked:
            raise BudgetExceeded("chat turn budget exhausted before the next model call")
        if meter.failures:
            raise ChatUpstreamError("; ".join(meter.failures))
        return {"research": record, "answer_text": str(record.get("answer") or "")}

    def finalize(state: ChatState, config: RunnableConfig) -> dict:
        meter = _meter_from_config(config)
        current = state.get("current") or {}
        resolution = state.get("resolution") or {}
        action = str(resolution.get("action") or "passthrough")
        if action == "clarify":
            route = "clarify"
            status = "needs_clarification"
            answer = None
            clarification = state.get("clarification") or RESOLVER_FALLBACK
            abstain = False
            citations: list[dict] = []
            research = None
            resolved = None
            gate_obs = None
        else:
            gate_dict = state.get("gate") or {}
            route = str(gate_dict.get("route") or "retrieve")
            status = "completed"
            clarification = None
            resolved = str(state.get("resolved_question") or "")
            if route == "direct":
                answer = str(state.get("answer_text") or "")
                abstain = False
                citations = []
                research = None
            else:
                route = "retrieve"
                research = state.get("research") or {}
                answer = str(research.get("answer") or "")
                abstain = bool(research.get("abstain", False))
                citations = _derive_citations(answer, list(research.get("evidence") or []))
            gate_obs = GateObservation.model_validate(gate_dict).model_dump()
        usage = ChatUsage.model_validate(meter.usage_payload(research=(route == "retrieve")))
        elapsed_ms = max(0, int(round((time.perf_counter() - meter.started) * 1000)))
        response_model = ChatResponse(
            thread_id=str(current.get("thread_id") or ""), turn_id=str(current.get("turn_id") or ""),
            status=status, route=route, question=str(current.get("message") or ""),
            resolved_question=resolved, answer=answer, clarification=clarification,
            abstain=abstain, citations=citations, research=research,
            frontdoor={"resolution": {"action": action,
                                      "used_turn_ids": list(resolution.get("used_turn_ids") or [])},
                       "gate": gate_obs},
            usage=usage, elapsed_ms=elapsed_ms)
        response = response_model.model_dump(mode="json")
        turn = {"turn_id": str(current.get("turn_id") or ""),
                "message": str(current.get("message") or ""), "response": response}
        reply = clarification if route == "clarify" else str(answer or "")
        return {"messages": [HumanMessage(content=str(current.get("message") or "")),
                             AIMessage(content=reply)],
                "turns": list(state.get("turns") or []) + [turn],
                "response": response}

    g = StateGraph(ChatState)
    g.add_node("begin_turn", begin_turn)
    g.add_node("resolve", resolve)
    g.add_node("gate", gate_node)
    g.add_node("direct_answer", direct_answer_node)
    g.add_node("research_node", research_node)
    g.add_node("finalize", finalize)
    g.add_edge(START, "begin_turn")
    g.add_edge("begin_turn", "resolve")
    g.add_conditional_edges("resolve", route_after_resolve,
                            {"finalize": "finalize", "gate": "gate"})
    g.add_conditional_edges("gate", route_after_gate,
                            {"direct_answer": "direct_answer", "research_node": "research_node"})
    g.add_edge("direct_answer", "finalize")
    g.add_edge("research_node", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)