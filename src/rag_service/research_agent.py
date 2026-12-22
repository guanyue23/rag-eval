"""Cross-collection research agent as a LangGraph StateGraph.

Flow (one question):
  START -> planner -> (Send fanout) -> retrieve_one[book/hetero/news] -> merge_evidence
             ^                                                                   |
             |                                                                   v
             +--------- (Send fanout, if more rounds) -------- assess (judge) --+
                                                                                 |
                                                                                 v
                                                                             answer -> finalize -> END

The model plans source-specific subqueries, sees the evidence after each retrieval round,
and either marks the evidence sufficient or asks for the next missing facts. Retrieval is a
deterministic local adapter; the LLM only plans, judges and answers. Search calls are
serialized inside CrossCorpusRuntime even when LangGraph fans them out concurrently.

This module has no import-time API calls and no eval side effects.
"""
from __future__ import annotations

import json
import operator
import re
import sys
from pathlib import Path
from typing import Annotated, Any, Callable, TypedDict

ROOT = Path(__file__).resolve().parents[2]
_VENV_SP = ROOT / ".venv" / "Lib" / "site-packages"
if _VENV_SP.exists() and str(_VENV_SP) not in sys.path:
    sys.path.append(str(_VENV_SP))

from langgraph.graph import END, START, StateGraph  # noqa: E402
from langgraph.types import Send  # noqa: E402

from rag_service.cross_retrieval import COLLECTION_DESCRIPTIONS, COLLECTION_NAMES  # noqa: E402

MAX_PLAN_QUERIES = 3
MAX_NEXT_QUERIES = 2
PLAN_MAX_TOKENS = 500
ASSESS_MAX_TOKENS = 500
ANSWER_MAX_TOKENS = 500

_CATALOG_TEXT = "\n".join(
    f"- {name}: {COLLECTION_DESCRIPTIONS[name]}" for name in COLLECTION_NAMES
)

PLAN_SYSTEM = (
    "You are the planner of a cross-collection research assistant. You choose what to search; you do NOT answer.\n"
    "The three collections are separate and non-overlapping:\n" + _CATALOG_TEXT + "\n\n"
    "Return ONE JSON object only, exactly this shape:\n"
    '{"intent":"one short sentence","subqueries":[{"collection":"book","query":"..."}]}\n'
    "Rules:\n"
    "1. Give 1 to 3 focused subqueries. collection must be exactly book, hetero, or news.\n"
    "2. Use multiple collections only when the question genuinely needs them; a simple question deserves ONE source.\n"
    "3. Choose the collection where the requested fact is most likely stated, not where its keywords merely appear. "
    "book is the primary source for concepts, algorithms, experiments and numeric results taught in the Chinese "
    "textbook (e.g. ResNet error rate, ReLU initialization, Dropout). hetero is for library/API docs, code usage, "
    "configuration defaults and implementation details (e.g. PyTorch, Transformers, PEFT/LoRA). news is for "
    "newsworthy events, announcements, people, companies or dated facts; never choose news merely because a "
    "textbook or technical topic was mentioned in technology news.\n"
    "4. A compound question may have one subquery per fact. Choose the collection independently for every clause; "
    "do not send every clause to one collection. For a question whose clue leads to a follow-up fact, search the "
    "clue first; later rounds may ask the next hop after seeing evidence.\n"
    "   When the question explicitly names a book/chapter or a dated news source, make sure its subqueries cover "
    "each named source that supplies a requested fact; do not omit that source just because the main entity "
    "sounds newsworthy.\n"
    "5. Use language likely present in the collection (Chinese textbook; English technical docs/news), "
    "while preserving names and technical terms.\n"
    "6. Query must be a self-contained search string (<= 300 characters), no evidence ids, no URLs, no repeated queries.\n"
    "7. Never invent a collection name. If unsure between book and hetero for a technical concept, use the question "
    "wording/source to choose (Chinese textbook vs API docs); do not fall back to news for a technical concept."
)

PLAN_USER = (
    "Question:\n{question}\n\n"
    "Plan the first retrieval round only. Return JSON only."
)

ASSESS_SYSTEM = (
    "You are the evidence sufficiency judge of a cross-collection research assistant. You do NOT answer the question.\n"
    "The three collections are separate:\n" + _CATALOG_TEXT + "\n\n"
    "Using ONLY the numbered CURRENT EVIDENCE, decide whether the ENTIRE question is supported.\n"
    "Return ONE JSON object only, exactly this shape:\n"
    '{"sufficient":false,"missing":["short missing fact"],"next_queries":[{"collection":"news","query":"..."}]}\n'
    "Rules:\n"
    "1. sufficient=true only if every required part is explicitly supported by the evidence, including bridge facts/relations. "
    "Do not use outside knowledge. Ambiguous similarity is not support.\n"
    "2. If sufficient=true: missing=[] and next_queries=[].\n"
    "3. If sufficient=false: list missing parts briefly and give 1 to 2 NEW focused queries. Each targets exactly one "
    "collection (book, hetero or news). A query may depend on what you just learned, so include discovered names/entities.\n"
    "4. Choose the next collection by where the missing fact lives. A different wording in the same wrong collection is "
    "not progress. If a missing fact was sought only in news, retrying news is usually wrong for a textbook concept or "
    "API detail: target an unsearched collection that the catalog says covers it. If an unsearched collection plausibly "
    "supplies the missing fact, use it rather than staying in an already-failed collection.\n"
    "5. A query may use a discovered bridge name, but must not repeat any query in Previous queries. If no useful query "
    "can be formed, return next_queries=[].\n"
    "6. Do not answer the question inside missing or next_queries. Never invent an evidence id or collection."
    "\n7. A fact can be supported by a value computed from a formula and numbers explicitly present in the evidence; "
    "it need not be written verbatim. However, when the question asks for an exact count, number, date or percentage, "
    "an approximation (for example 'around 45') or a related value does NOT support the exact request. "
    "If that exact value is absent, sufficient must be false."
)

ASSESS_USER = (
    "Question:\n{question}\n\n"
    "Previous queries (do not repeat):\n{history}\n\n"
    "Collections already searched: {searched}\nNot yet searched: {unsearched}\n\n"
    "CURRENT EVIDENCE ({n} items; bracket ids are the citation ids):\n{context}\n\n"
    "Judge sufficiency for the entire question. Return the JSON object only."
)

ANSWER_SYSTEM = (
    "You are a careful cross-collection research assistant. Answer using ONLY the provided numbered evidence.\n"
    "Rules:\n"
    "- Reply in the question's language, concisely (at most 4 sentences).\n"
    "- Put the exact evidence citation id after every factual sentence, e.g. [book:c0001], [hetero:some_id], [news:d001_c002]. "
    "Use only ids that exist in the evidence; never invent ids.\n"
    "- For a multi-hop question, combine the needed sources and show the link. If the question cannot be answered "
    "from the evidence, output exactly INSUFFICIENT. Do not use outside memory.\n"
    "- Treat source names and background premises in the question as context, not as separate facts that need "
    "evidence. If the evidence states the requested fact, answer it; do not refuse because a cited book/article "
    "or a background premise is not quoted separately.\n"
    "- You may compute a simple result from numbers or a formula stated explicitly in the evidence, and cite the "
    "evidence that supplies the inputs/formula. Do not refuse just because the result is not written verbatim.\n"
    "- Output exactly INSUFFICIENT only when no evidence supports the requested answer. Do not use it merely because "
    "the sources phrase things differently or do not repeat a premise from the question.\n"
    "- If different items conflict, state the conflict briefly."
)

ANSWER_USER = (
    "Evidence:\n{context}\n\n"
    "Question:\n{question}\n\n"
    "Answer with citations (or exactly INSUFFICIENT):"
)

_FENCE = chr(96) * 3
_CITE_RE = re.compile(r"\[((?:book|hetero|news):[^\]\s]+)\]")


class ResearchState(TypedDict, total=False):
    qid: str
    question: str
    max_rounds: int
    evidence: list[dict]
    retrieval_events: Annotated[list[dict], operator.add]
    cursor: int
    round: int
    pending: list[dict]
    all_queries: list[dict]
    trace: list[dict]
    usage: dict
    n_plan: int
    n_assess: int
    n_answer: int
    sufficient: bool
    stop_reason: str
    answer_text: str
    next_step: str
    record: dict


def _add_usage(usage: dict, prefix: str, u: dict) -> dict:
    out = dict(usage)
    out[prefix + "_in"] = out.get(prefix + "_in", 0) + int(u.get("in", 0))
    out[prefix + "_out"] = out.get(prefix + "_out", 0) + int(u.get("out", 0))
    return out


def _json_obj(raw: str) -> dict | None:
    s = str(raw or "").strip()
    if s.startswith(_FENCE):
        s = s[3:].lstrip()
        if s[:4].lower() == "json":
            s = s[4:].lstrip()
    if s.endswith(_FENCE):
        s = s[:-3].strip()
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        obj = json.loads(s[i:j + 1])
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def _norm(q: str) -> str:
    return " ".join(str(q).lower().split())


def _clean_query_list(items: Any, limit: int) -> list[dict]:
    """Validate runtime-produced query records; drop unknowns/empties/duplicates."""
    out: list[dict] = []
    seen: set[str] = set()
    if not isinstance(items, list):
        return out
    for it in items:
        if not isinstance(it, dict):
            continue
        col = str(it.get("collection") or "").strip().lower()
        q = str(it.get("query") or "").strip()[:300]
        if col not in COLLECTION_NAMES or not q:
            continue
        key = col + "\0" + _norm(q)
        if key in seen:
            continue
        seen.add(key)
        out.append({"collection": col, "query": q})
        if len(out) >= limit:
            break
    return out


def _fmt_evidence(ev: list[dict], max_chars_per_item: int = 0) -> str:
    parts: list[str] = []
    for i, e in enumerate(ev, 1):
        title = str(e.get("title") or e.get("section") or "")
        section = str(e.get("section") or "")
        head = f"[{i}] [{e['cid']}] {title}"
        if section and section != title:
            head += f" | {section}"
        text = str(e.get("text") or "")
        if max_chars_per_item and len(text) > max_chars_per_item:
            text = text[:max_chars_per_item] + " ..."
        parts.append(head + "\n" + text)
    return "\n\n".join(parts)


def _history_lines(all_queries: list[dict]) -> str:
    if not all_queries:
        return "(none)"
    return "\n".join(f"{i}. [{q['collection']}] {q['query']}" for i, q in enumerate(all_queries, 1))


def _source_fallback_queries(question: str, all_queries: list[dict], candidates: list[dict],
                             limit: int = MAX_NEXT_QUERIES) -> tuple[list[dict], list[dict]]:
    """Deterministic, one-shot library switch when the judge keeps targeting tried collections.

    Only used after an insufficient assess result. If every proposed query stays in a
    collection that was already searched and at least one collection is still untouched,
    use an untouched collection that the wording points to (or any untouched one when it
    names no source). The fallback fills spare slots and keeps the model's first candidate;
    it never replaces every model query. No LLM call here; the fallback appears in the
    trace and all_queries.
    """
    searched = {str(q.get("collection") or "") for q in all_queries}
    untried = [name for name in COLLECTION_NAMES if name not in searched]
    if not candidates or not untried:
        return list(candidates), []
    if any(q["collection"] not in searched for q in candidates):
        return list(candidates), []
    explicit = _explicit_source_cues(question)
    if explicit:
        untried = [name for name in untried if name in explicit]
        if not untried:
            return list(candidates), []
    query = " ".join(str(question).split())[:300].strip()
    if not query:
        return list(candidates), []
    # Reserve the last slot for one synthetic query and keep the model's first candidate.
    kept = list(candidates[:max(0, limit - 1)])
    slots = max(0, limit - len(kept))
    fallback = [{"collection": name, "query": query} for name in untried[:slots]]
    if not fallback:
        return list(candidates), []
    return kept + fallback, fallback


def _explicit_source_cues(question: str) -> set[str]:
    """Collections explicitly named by the question, if any (local regex; no model call)."""
    text = str(question or "")
    cues: set[str] = set()
    if _BOOK_CUE_RE.search(text):
        cues.add("book")
    if _HETERO_CUE_RE.search(text):
        cues.add("hetero")
    if _NEWS_CUE_RE.search(text):
        cues.add("news")
    return cues


_BOOK_CUE_RE = re.compile(
    r"《[^》\n]{1,40}》|第\s*\d+(?:\.\d+)*\s*[章节]|(?:教材|课本|教科书|原书|书中|本节)"
)
_HETERO_CUE_RE = re.compile(
    r"\b(?:API|SDK|docs?|documentation|functions?|methods?|librar(?:y|ies)|package|config(?:uration)?|parameters?|default)\b"
    r"|文档|接口|函数|参数|配置|默认(?:值|设置)?|类库",
    re.IGNORECASE,
)
_NEWS_CUE_RE = re.compile(
    r"\b(?:TechCrunch|The Age|Fortune|The Independent|Reuters|Bloomberg|CNBC|BBC)\b"
    r"|新闻|报道|媒体|采访",
    re.IGNORECASE,
)


def make_initial_state(question: str, qid: str = "q", max_rounds: int = 3) -> ResearchState:
    q = str(question).strip()
    if not q:
        raise ValueError("question must not be blank")
    if int(max_rounds) < 1:
        raise ValueError("max_rounds must be >= 1 (round 1 is the planned retrieval)")
    return {
        "qid": str(qid), "question": q, "max_rounds": int(max_rounds),
        "evidence": [], "retrieval_events": [], "cursor": 0, "round": 0,
        "pending": [], "all_queries": [], "trace": [], "usage": {},
        "n_plan": 0, "n_assess": 0, "n_answer": 0, "sufficient": False,
        "stop_reason": "", "answer_text": "", "next_step": "",
    }


def _make_plan_fallback(question: str) -> list[dict]:
    # Used only when the planner returns malformed JSON: try every source rather than fail.
    return [{"collection": c, "query": question[:300]} for c in COLLECTION_NAMES]


def build_research_graph(ask: Callable[..., tuple], search: Callable[[str, str, int], list[dict]],
                         top_k: int = 5, max_rounds: int = 3, checkpointer=None):
    """Compile the planner -> Send(retrieve) -> assess loop -> answer graph.

    ask(messages, max_tokens, json_mode=False) -> (text, {"in": int, "out": int})
    search(collection, query, top_k) -> list of evidence dicts (cid, collection, raw_id, title, section, text, ...)
    """

    def planner(s: ResearchState) -> dict:
        msgs = [{"role": "system", "content": PLAN_SYSTEM},
                {"role": "user", "content": PLAN_USER.format(question=s["question"])}]
        try:
            raw, u = ask(msgs, PLAN_MAX_TOKENS, True)
        except Exception as exc:
            return {"stop_reason": "plan_error", "next_step": "finalize", "trace": s["trace"] + [
                {"stage": "plan", "error": repr(exc)[:300]}]}
        usage = _add_usage(s["usage"], "plan", u)
        obj = _json_obj(raw)
        items = []
        if obj is not None:
            items = obj.get("subqueries") if isinstance(obj.get("subqueries"), list) else obj.get("queries")
        queries = _clean_query_list(items, MAX_PLAN_QUERIES)
        fallback = False
        if not queries:
            queries = _make_plan_fallback(s["question"])
            fallback = True
        tr = s["trace"] + [{"stage": "plan", "queries": queries, "fallback": fallback,
                             "raw_ok": obj is not None}]
        return {
            "usage": usage, "n_plan": s["n_plan"] + 1, "pending": queries,
            "all_queries": list(queries), "trace": tr,
            "next_step": "retrieve",
        }

    def retrieve_one(task: dict) -> dict:
        rd = int(task.get("round", 1))
        c = str(task["collection"])
        q = str(task["query"])
        diag: dict = {}
        try:
            hits = search(c, q, top_k)
            maybe_diag = getattr(hits, "diagnostics", None)
            if isinstance(maybe_diag, dict):
                diag = maybe_diag
            clean: list[dict] = []
            for h in hits:
                hh = dict(h)
                hh["round"] = rd
                hh["query"] = q
                clean.append(hh)
            err = ""
        except Exception as exc:
            clean = []
            err = (type(exc).__name__ + ": " + str(exc))[:500]
        return {"retrieval_events": [{"collection": c, "query": q, "round": rd,
                                       "hits": clean, "error": err, "diagnostics": diag}]}

    def merge_evidence(s: ResearchState) -> dict:
        events = list(s.get("retrieval_events", []))
        cur = int(s.get("cursor", 0))
        fresh = events[cur:]
        ev = list(s.get("evidence", []))
        by = {e["cid"]: e for e in ev}
        added = 0
        errs: list[str] = []
        for e in fresh:
            if e.get("error"):
                errs.append(str(e["error"]))
            for h in e.get("hits") or []:
                cid = str(h.get("cid") or "")
                if cid and cid not in by:
                    by[cid] = h
                    added += 1
        ev = list(by.values())
        rnum = int(s.get("round", 0)) + 1
        tr = s["trace"] + [{
            "stage": "retrieve", "round": rnum, "n_events": len(fresh), "n_new": added,
            "n_evidence": len(ev), "errors": errs[:3],
            "queries": [{"collection": e["collection"], "query": e["query"]} for e in fresh],
        }]
        out = {"evidence": ev, "cursor": len(events), "round": rnum, "trace": tr,
               "next_step": "assess", "stop_reason": ""}
        if not ev:
            out["stop_reason"] = "no_evidence"
            out["next_step"] = "answer"
        elif added == 0 and rnum > 1:
            out["stop_reason"] = "no_new_evidence"
            out["next_step"] = "answer"
        return out

    def assess(s: ResearchState) -> dict:
        ctx = _fmt_evidence(s["evidence"])
        searched_names = [c for c in COLLECTION_NAMES if any(q["collection"] == c for q in s["all_queries"])]
        untried_names = [c for c in COLLECTION_NAMES if c not in searched_names]
        msgs = [{"role": "system", "content": ASSESS_SYSTEM},
                {"role": "user", "content": ASSESS_USER.format(
                    question=s["question"], history=_history_lines(s["all_queries"]),
                    searched=", ".join(searched_names) or "(none)",
                    unsearched=", ".join(untried_names) or "(none)",
                    n=len(s["evidence"]), context=ctx)}]
        base = {"n_assess": s["n_assess"] + 1}
        try:
            raw, u = ask(msgs, ASSESS_MAX_TOKENS, True)
            base["usage"] = _add_usage(s["usage"], "assess", u)
        except Exception as exc:
            return {**base, "stop_reason": "assess_error", "next_step": "answer",
                    "trace": s["trace"] + [{"stage": "assess", "round": s["round"],
                                             "error": repr(exc)[:300]}]}
        obj = _json_obj(raw)
        if obj is None:
            return {**base, "stop_reason": "assess_parse_error", "next_step": "answer",
                    "trace": s["trace"] + [{"stage": "assess", "round": s["round"],
                                             "error": "invalid JSON", "raw": str(raw)[:240]}]}
        sufficient = bool(obj.get("sufficient", obj.get("done", False)))
        missing = [str(x)[:200] for x in (obj.get("missing") or []) if str(x).strip()][:4]
        candidates = _clean_query_list(obj.get("next_queries"), MAX_NEXT_QUERIES)
        seen = {q["collection"] + "\0" + _norm(q["query"]) for q in s["all_queries"]}
        candidates = [q for q in candidates
                      if q["collection"] + "\0" + _norm(q["query"]) not in seen]
        entry = {"stage": "assess", "round": s["round"], "sufficient": sufficient,
                 "missing": missing, "n_next": len(candidates),
                 "n_model_next": len(candidates), "auto_source_fallback": []}
        tr = s["trace"] + [entry]
        if sufficient:
            return {**base, "trace": tr, "sufficient": True,
                    "stop_reason": "sufficient", "next_step": "answer"}
        if s["round"] >= s["max_rounds"]:
            return {**base, "trace": tr, "sufficient": False,
                    "stop_reason": "max_rounds", "next_step": "answer"}
        if not candidates:
            return {**base, "trace": tr, "sufficient": False,
                    "stop_reason": "no_query", "next_step": "answer"}
        candidates, auto_fallback = _source_fallback_queries(
            s["question"], s["all_queries"], candidates)
        if auto_fallback:
            entry["auto_source_fallback"] = auto_fallback
            entry["n_next"] = len(candidates)
        return {**base, "trace": tr, "sufficient": False, "pending": candidates,
                "all_queries": list(s["all_queries"]) + candidates,
                "next_step": "retrieve"}

    def answer(s: ResearchState) -> dict:
        ctx = _fmt_evidence(s["evidence"])
        msgs = [{"role": "system", "content": ANSWER_SYSTEM},
                {"role": "user", "content": ANSWER_USER.format(context=ctx, question=s["question"])}]
        try:
            raw, u = ask(msgs, ANSWER_MAX_TOKENS, False)
            return {"answer_text": raw, "usage": _add_usage(s["usage"], "ans", u),
                    "n_answer": s["n_answer"] + 1, "next_step": "finalize"}
        except Exception as exc:
            return {"answer_text": "", "stop_reason": "answer_error",
                    "next_step": "finalize", "trace": s["trace"] + [
                        {"stage": "answer", "error": repr(exc)[:300]}]}

    def finalize(s: ResearchState) -> dict:
        ans = str(s.get("answer_text") or "")
        ev_ids = {e["cid"] for e in s["evidence"]}
        cites = [m.group(1) for m in _CITE_RE.finditer(ans)]
        valid = [c for c in cites if c in ev_ids]
        invalid = [c for c in cites if c not in ev_ids]
        abstain = ans.strip().upper().strip(". ") == "INSUFFICIENT"
        record = {
            "qid": s["qid"], "question": s["question"], "answer": ans,
            "stop_reason": s.get("stop_reason", ""),
            "sufficient": bool(s.get("sufficient", False)),
            "abstain": bool(abstain),
            "n_retrieval_rounds": int(s["round"]), "n_evidence": len(s["evidence"]),
            "queries": s["all_queries"], "evidence": s["evidence"],
            "usage": s["usage"], "n_plan": s["n_plan"], "n_assess": s["n_assess"],
            "n_answer": s["n_answer"], "trace": s["trace"],
            # Detailed per-query retrieval log (kept out of the evidence prompt). The
            # diagnostics hold pre-rerank / reranked / selected ids and scores; mock search
            # functions that return a plain list simply produce an empty diagnostics dict.
            "retrieval_events": s.get("retrieval_events", []),
            "citations": {"n_refs": len(cites), "n_valid_refs": len(valid),
                          "n_invalid_refs": len(invalid), "invalid": invalid[:10],
                          "n_unique_valid": len(set(valid))},
        }
        return {"record": record, "next_step": "END"}

    def route_after_plan(s: ResearchState):
        if s.get("next_step") == "retrieve" and s.get("pending"):
            return [Send("retrieve_one", {"collection": q["collection"], "query": q["query"],
                                          "round": s["round"] + 1}) for q in s["pending"]]
        return "finalize"

    def route_after_merge(s: ResearchState) -> str:
        return "assess" if s.get("next_step") == "assess" else "answer"

    def route_after_assess(s: ResearchState):
        if s.get("next_step") == "retrieve" and s.get("pending"):
            return [Send("retrieve_one", {"collection": q["collection"], "query": q["query"],
                                          "round": s["round"] + 1}) for q in s["pending"]]
        return "answer"

    g = StateGraph(ResearchState)
    g.add_node("planner", planner)
    g.add_node("retrieve_one", retrieve_one)
    g.add_node("merge_evidence", merge_evidence)
    g.add_node("assess", assess)
    g.add_node("answer", answer)
    g.add_node("finalize", finalize)
    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", route_after_plan,
                            {"retrieve_one": "retrieve_one", "finalize": "finalize"})
    g.add_edge("retrieve_one", "merge_evidence")
    g.add_conditional_edges("merge_evidence", route_after_merge,
                            {"assess": "assess", "answer": "answer"})
    g.add_conditional_edges("assess", route_after_assess,
                            {"retrieve_one": "retrieve_one", "answer": "answer"})
    g.add_edge("answer", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)
