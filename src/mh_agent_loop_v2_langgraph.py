"""mh_agent_loop_v2_langgraph.py — LangGraph port of the v2 agent loop (same prompts/search/eval).

Same v2 sample, same initial evidence (B0 rerank top5 child), same search, same prompt constants,
same JSON validators and same coverage record fields as mh_agent_loop_v2.py.
The ONLY change is the control flow: a LangGraph StateGraph replaces the hand-written for-loop.

Graph (per question):
  START -> gap_check -> (answer -> claim_check -> skeptic_check -> query_gate)
                       -> finalize
  query_gate -> search -> gap_check     (when a new, non-repeated query is allowed)
  query_gate -> finalize                (no_query / verify_no_query / repeat_query / max_rounds)
  search -> finalize                    (no_new_evidence)
  finalize -> END

What is intentionally NOT changed: ANSWER_SYSTEM/ANSWER_USER, GAP_SYSTEM_V2/CLAIM/SKEPTIC prompts,
validate_gap / verify_claim, search config (hybrid RRF -> bge-reranker 20->5), max_rounds=2,
coverage definitions, and the stop_reason vocabulary/stages. "Generation" = answer calls;
"evaluation" = coverage/all-gold computation in finalize + _summ in main.

Run (makes LLM API calls; ask the user for explicit approval first):
  & 'D:/anaconda/envs/minimind/python.exe' src/mh_agent_loop_v2_langgraph.py
  # langgraph is imported from the project's .venv site-packages by the bootstrap below;
  # torch/jieba/numpy still come from the main minimind env.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, TypedDict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# The main minimind env has torch/jieba/numpy; langgraph lives in the project's RAGAS .venv.
# Append its site-packages so langgraph imports without shadowing the main env's packages.
_VENV_SP = ROOT / ".venv" / "Lib" / "site-packages"
if _VENV_SP.exists() and str(_VENV_SP) not in sys.path:
    sys.path.append(str(_VENV_SP))

from langgraph.graph import END, START, StateGraph  # noqa: E402
from langgraph.types import interrupt  # noqa: E402

import hybrid  # noqa: E402
import generate as G  # noqa: E402
from mh_bm25 import BM25Index  # noqa: E402
from mh_agent_loop import (  # noqa: E402
    ANSWER_MAX_TOKENS, ANSWER_SYSTEM, ANSWER_USER, GAP_MAX_TOKENS, GAP_USER,
    chat, coverage, fmt_evidence, load_jsonl,
)
from mh_agent_loop_v2 import (  # noqa: E402
    CLAIM_MAX_TOKENS, CLAIM_SYSTEM, CLAIM_USER, GAP_SYSTEM_V2,
    SKEPTIC_MAX_TOKENS, SKEPTIC_SYSTEM, SKEPTIC_USER,
    _jobj, _summ, validate_gap, verify_claim,
)

OUT = ROOT / "out"
QSTAT_KEYS = ("n_parts", "n_covered_true", "n_quote_valid", "n_demoted")


class MHState(TypedDict, total=False):
    """Per-question state carried through the graph."""

    # problem / initial evidence (set once)
    qid: str
    question: str
    question_type: str
    gold_answer: str
    facts: list[str]
    initial_coverage: float
    n_evidence_initial: int
    # evolving state
    ev: list[dict]
    usage: dict
    n_gap: int
    n_ans: int
    n_claim: int
    n_skep: int
    qstats: dict
    queries: list[str]
    trace: list[dict]
    stop_reason: str
    answer_text: str
    # internal control fields
    pending_query: str
    gate_from_gap: bool
    next_step: str
    record: dict
    review_enabled: bool


def _add_usage(usage: dict, prefix: str, u: dict) -> dict:
    """Same accumulation convention as mh_agent_loop_v2.add_usage (prefix_in/out)."""
    out = dict(usage)
    out[prefix + "_in"] = out.get(prefix + "_in", 0) + int(u.get("in", 0))
    out[prefix + "_out"] = out.get(prefix + "_out", 0) + int(u.get("out", 0))
    return out


def _add_qstats(qstats: dict, st: dict) -> dict:
    return {k: qstats.get(k, 0) + int(st.get(k, 0)) for k in QSTAT_KEYS}


def _answer_messages(question: str, ev: list[dict]) -> list[dict]:
    return [{"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": ANSWER_USER.format(context=fmt_evidence(ev), question=question)}]


def make_initial_state(q: dict, top_ids: list[str], text_by_id: dict, sections: dict,
                       review_enabled: bool = False) -> MHState:
    """Build the same initial state the v2 works() function starts from."""
    facts = [e["fact"] for e in q.get("evidence_list") or []]
    init_ids = [str(c) for c in top_ids[:5]]
    ev = [{"cid": c, "text": text_by_id[c], "title": sections.get(c, ""), "round": 0} for c in init_ids]
    init_cov = coverage(ev, facts)
    return {
        "qid": q["qid"], "question": q["query"], "question_type": q["question_type"],
        "gold_answer": q["answer"], "facts": facts, "initial_coverage": init_cov,
        "n_evidence_initial": len(init_ids), "ev": ev, "usage": {},
        "n_gap": 0, "n_ans": 0, "n_claim": 0, "n_skep": 0,
        "qstats": {k: 0 for k in QSTAT_KEYS}, "queries": [], "trace": [],
        "stop_reason": "max_rounds", "answer_text": "", "pending_query": "",
        "gate_from_gap": False, "next_step": "", "review_enabled": bool(review_enabled),
    }


def build_graph(ask: Callable[..., tuple], search: Callable[[str, int], list[str]],
                text_by_id: dict, sections: dict, max_rounds: int = 2, checkpointer=None):
    """Compile the v2 control flow as a LangGraph StateGraph.

    ask(messages, max_tokens, json_mode=False) -> (text, {"in": int, "out": int})
    search(query, top_n) -> list of child chunk ids (same hybrid+rerank search as v2)

    The LLM prompts, validators and coverage math come from mh_agent_loop_v2 / mh_agent_loop;
    this function only decides the order of calls via graph nodes and conditional edges.

    Optional human-in-the-loop (review_enabled=True in the initial state): after every
    gap_check the graph pauses at human_review via interrupt(), showing the evidence and
    letting the caller continue, edit the proposed query, or stop before a final answer.
    This requires the compiled graph to have a checkpointer (for example SqliteSaver).
    """

    def gap_check(s: MHState) -> dict:
        rnd = len(s["queries"])
        hist = "; ".join(s["queries"]) if s["queries"] else "none"
        msgs = [{"role": "system", "content": GAP_SYSTEM_V2},
                {"role": "user", "content": GAP_USER.format(question=s["question"], history=hist,
                                                            n=len(s["ev"]), context=fmt_evidence(s["ev"]))}]
        raw, u = ask(msgs, GAP_MAX_TOKENS, True)
        base = {"usage": _add_usage(s["usage"], "gap", u), "n_gap": s["n_gap"] + 1}
        obj = _jobj(raw)
        if obj is None:
            return {**base, "stop_reason": "gap_parse_error", "next_step": "finalize"}
        payload, st = validate_gap(obj, s["ev"])
        base["qstats"] = _add_qstats(s["qstats"], st)
        if payload is None:
            return {**base, "stop_reason": "gap_parse_error", "next_step": "finalize"}
        trace = [dict(t) for t in s["trace"]]
        trace.append({
            "round": rnd, "n_ev": len(s["ev"]), "done": payload["done"],
            "raw_done": bool(obj.get("done")), "missing": payload["missing"][:4],
            "query": payload["query"], "n_parts": st["n_parts"], "n_covered": st["n_covered_true"],
            "n_demoted": st["n_demoted"], "n_quote_valid": st["n_quote_valid"],
        })
        out = {**base, "trace": trace}
        if payload["done"]:
            # A consumed proposal must not reappear as the next round's suggestion.
            return {**out, "pending_query": "",
                    "next_step": "human_review" if s.get("review_enabled") else "answer"}
        return {**out, "pending_query": payload["query"], "gate_from_gap": True,
                "next_step": "human_review" if s.get("review_enabled") else "query_gate"}

    def human_review(s: MHState) -> dict:
        """Interrupt after gap_check; resume with {"action": ...} via Command(resume=...)."""
        if not s["trace"]:
            raise ValueError("human_review requires a gap_check trace entry")
        last = s["trace"][-1]
        payload = {
            "kind": "evidence_review", "qid": s["qid"], "question": s["question"],
            "round": len(s["queries"]), "gap_done": bool(last.get("done")),
            "evidence": [{"cid": e["cid"], "title": e.get("title", ""),
                          "round": int(e.get("round", 0)), "chars": len(e.get("text") or ""),
                          "preview": (e.get("text") or "")[:300]} for e in s["ev"]],
            "proposed_query": s.get("pending_query", ""),
            "missing": list(last.get("missing") or []), "queries": list(s["queries"]),
            "actions": ["continue", "edit_query", "stop"],
        }
        decision = interrupt(payload)
        if isinstance(decision, str):
            action, edited = decision.strip().lower(), ""
        elif isinstance(decision, dict):
            action = str(decision.get("action") or "continue").strip().lower()
            edited = str(decision.get("query") or "").strip()
        else:
            raise ValueError("human review decision must be a dict or action string")
        if action in {"approve", "continue"}:
            action = "continue"
            out = {"next_step": "answer" if last.get("done") else "query_gate"}
        elif action in {"edit", "edit_query"}:
            action = "edit_query"
            if not edited:
                raise ValueError("edit_query requires a non-empty decision['query']")
            out = {"pending_query": edited, "gate_from_gap": True, "next_step": "query_gate"}
        elif action in {"finish", "stop"}:
            action = "stop"
            out = {"next_step": "finalize", "stop_reason": "human_stop"}
        else:
            raise ValueError(f"unknown human review action: {action!r}")
        trace = [dict(t) for t in s["trace"]]
        trace[-1]["human_review"] = {"action": action, "query": edited if action == "edit_query" else ""}
        return {**out, "trace": trace}

    def answer(s: MHState) -> dict:
        try:
            ans, u = ask(_answer_messages(s["question"], s["ev"]), ANSWER_MAX_TOKENS, False)
        except Exception as exc:  # same handling as v2: record then break; finalize retries answer
            return {"answer_text": f"__ERROR__ {exc!r}"[:200], "stop_reason": "answer_error",
                    "next_step": "finalize"}
        return {"answer_text": ans, "n_ans": s["n_ans"] + 1,
                "usage": _add_usage(s["usage"], "ans", u), "next_step": "claim_check"}

    def claim_check(s: MHState) -> dict:
        cmsgs = [{"role": "system", "content": CLAIM_SYSTEM},
                 {"role": "user", "content": CLAIM_USER.format(question=s["question"], n=len(s["ev"]),
                                                               context=fmt_evidence(s["ev"]), answer=s["answer_text"])}]
        craw, cu = ask(cmsgs, CLAIM_MAX_TOKENS, True)
        base = {"usage": _add_usage(s["usage"], "claim", cu), "n_claim": s["n_claim"] + 1}
        cobj = _jobj(craw)
        if cobj is None:
            return {**base, "stop_reason": "claim_parse_error", "next_step": "finalize"}
        cv = verify_claim(cobj, s["ev"])
        trace = [dict(t) for t in s["trace"]]
        trace[-1].update({"claim_ok": cv["all_ok"], "claim_n": len(cv["claims"]),
                          "claim_missing": cv["missing"][:3], "claim_query": cv["query"]})
        out = {**base, "trace": trace}
        if cv["all_ok"]:
            return {**out, "next_step": "skeptic_check"}
        q_next = cv["query"] or " ".join(cv["missing"])[:300]
        return {**out, "pending_query": q_next, "gate_from_gap": False, "next_step": "query_gate"}

    def skeptic_check(s: MHState) -> dict:
        smsgs = [{"role": "system", "content": SKEPTIC_SYSTEM},
                 {"role": "user", "content": SKEPTIC_USER.format(question=s["question"], answer=s["answer_text"],
                                                                 n=len(s["ev"]), context=fmt_evidence(s["ev"]))}]
        sraw, su = ask(smsgs, SKEPTIC_MAX_TOKENS, True)
        base = {"usage": _add_usage(s["usage"], "skep", su), "n_skep": s["n_skep"] + 1}
        sobj = _jobj(sraw)
        if sobj is None:
            return {**base, "stop_reason": "skeptic_parse_error", "next_step": "finalize"}
        ok = bool(sobj.get("sufficient"))
        sk_query = str(sobj.get("query") or "")[:300]
        trace = [dict(t) for t in s["trace"]]
        trace[-1].update({"skeptic_ok": ok, "skeptic_query": sk_query})
        out = {**base, "trace": trace}
        if ok:
            return {**out, "stop_reason": "done_verified", "next_step": "finalize"}
        q_next = sk_query or " ".join(str(x) for x in (sobj.get("missing") or []))[:300]
        return {**out, "pending_query": q_next, "gate_from_gap": False, "next_step": "query_gate"}

    def query_gate(s: MHState) -> dict:
        q_next = s.get("pending_query", "")
        if not q_next:
            stop = "no_query" if s.get("gate_from_gap") else "verify_no_query"
            return {"stop_reason": stop, "next_step": "finalize"}
        if q_next in s["queries"]:
            return {"stop_reason": "repeat_query", "next_step": "finalize"}
        if len(s["queries"]) >= max_rounds:
            return {"stop_reason": "max_rounds", "next_step": "finalize"}
        return {"next_step": "search"}

    def do_search(s: MHState) -> dict:
        q_next = s["pending_query"]
        queries = list(s["queries"]) + [q_next]
        hit_ids = search(q_next, 5)
        seen = {e["cid"] for e in s["ev"]}
        added = [c for c in hit_ids if c not in seen]
        ev = list(s["ev"]) + [{"cid": c, "text": text_by_id[c], "title": sections.get(c, ""),
                               "round": len(queries)} for c in added]
        trace = [dict(t) for t in s["trace"]]
        trace[-1]["added"] = len(added)
        out = {"queries": queries, "ev": ev, "trace": trace}
        if not added:
            return {**out, "stop_reason": "no_new_evidence", "next_step": "finalize"}
        return {**out, "next_step": "gap_check"}

    def finalize(s: MHState) -> dict:
        final_cov = coverage(s["ev"], s["facts"])
        usage = dict(s["usage"])
        n_ans = s["n_ans"]
        answer_text = s["answer_text"]
        if s["stop_reason"] != "done_verified":
            try:
                a2, ua2 = ask(_answer_messages(s["question"], s["ev"]), ANSWER_MAX_TOKENS, False)
                answer_text = a2
                n_ans += 1
                usage = _add_usage(usage, "ans", ua2)
            except Exception as exc:
                answer_text = f"__ERROR__ {exc!r}"[:200]
        record = {
            "qid": s["qid"], "question_type": s["question_type"], "question": s["question"],
            "gold_answer": s["gold_answer"],
            "initial_coverage": round(s["initial_coverage"], 4), "final_coverage": round(final_cov, 4),
            "initial_all_gold": int(s["initial_coverage"] == 1.0), "final_all_gold": int(final_cov == 1.0),
            "init_mode": "child", "n_evidence_initial": s["n_evidence_initial"], "n_evidence_final": len(s["ev"]),
            "n_gap_calls": s["n_gap"], "n_queries": len(s["queries"]), "queries": s["queries"],
            "trace": s["trace"], "stop_reason": s["stop_reason"], "usage": usage,
            "latency_ms": 0, "answer": answer_text, "n_answer_calls": n_ans,
            "n_claim_calls": s["n_claim"], "n_skeptic_calls": s["n_skep"], "quote_stats": s["qstats"],
        }
        return {"answer_text": answer_text, "n_ans": n_ans, "usage": usage, "next_step": "END", "record": record}

    def route(state: MHState) -> str:
        return state["next_step"]

    g = StateGraph(MHState)
    g.add_node("gap_check", gap_check)
    g.add_node("human_review", human_review)
    g.add_node("answer", answer)
    g.add_node("claim_check", claim_check)
    g.add_node("skeptic_check", skeptic_check)
    g.add_node("query_gate", query_gate)
    g.add_node("search", do_search)
    g.add_node("finalize", finalize)
    g.add_edge(START, "gap_check")
    for src in ("gap_check", "human_review", "answer", "claim_check", "skeptic_check", "query_gate", "search"):
        g.add_conditional_edges(src, route, {"answer": "answer", "claim_check": "claim_check",
                                              "skeptic_check": "skeptic_check", "query_gate": "query_gate",
                                              "search": "search", "gap_check": "gap_check",
                                              "finalize": "finalize", "human_review": "human_review"})
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-rounds", type=int, default=2)
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--sample", default=str(OUT / "mh_b2_v2_sample_qids.json"))
    ap.add_argument("--out", default=str(OUT / "mh_b2_v2_langgraph_sample.jsonl"))
    ap.add_argument("--summary", default=str(OUT / "mh_b2_v2_langgraph_sample_summary.json"))
    ap.add_argument("--limit", type=int, default=0, help="0 = all sample questions (default)")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    chunks = load_jsonl(OUT / "mh_chunks.jsonl")
    qs = json.loads((ROOT / "data" / "multihop" / "questions.json").read_text(encoding="utf-8"))
    for i, q in enumerate(qs):
        q["qid"] = f"q{i:04d}"
    samp = json.loads(Path(args.sample).read_text(encoding="utf-8"))
    early = set(samp["early_done_qids"])
    ctrl = set(samp["control_done_qids"])
    keep = early | ctrl
    ans_qs = [q for q in qs if q.get("question_type") != "null_query" and q["qid"] in keep]
    assert len(ans_qs) == 300, len(ans_qs)
    if args.limit:
        ans_qs = ans_qs[:args.limit]

    top = json.loads((OUT / "mh_b0_predictions.json").read_text(encoding="utf-8"))["rerank"]
    emb = np.load(OUT / "mh_embeddings.npy")
    cids = [c["id"] for c in chunks]
    text_by_id = {c["id"]: c["text"] for c in chunks}
    sections = {c["id"]: str(c.get("title") or "") for c in chunks}
    bm = BM25Index(chunks)

    client = G.build_client()
    print("loading encoder + reranker ...", flush=True)
    import torch
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("D:/DSH-data/workspace_history_chat/models/bge-m3",
                              device="cuda" if torch.cuda.is_available() else "cpu")
    enc.max_seq_length = 512
    rr = hybrid.load_reranker(hybrid.RERANK_MODEL_DIR, device="cuda")
    gpu_lock = threading.Lock()
    print("models ready", flush=True)

    def search(query: str, top_n: int = 5):
        with gpu_lock:
            qv = enc.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0].astype("float32")
            cands = hybrid.build_candidates(query, qv, emb, cids, sections, bm, fusion="rrf")
            out = hybrid.rerank_candidates(query, cands, text_by_id, rr, top_in=20, top_out=top_n)
        return [str(c["id"]) for c in out]

    def ask(messages: list[dict], max_tokens: int, json_mode: bool = False):
        text, u, _lat = chat(client, args.model, messages, max_tokens, json_mode)
        return text, u

    graph = build_graph(ask, search, text_by_id, sections, args.max_rounds)

    def works(q: dict) -> dict:
        t0 = time.perf_counter()
        init = make_initial_state(q, top[q["qid"]], text_by_id, sections)
        final = graph.invoke(init)
        rec = dict(final["record"])
        rec["latency_ms"] = int((time.perf_counter() - t0) * 1000)
        return rec

    print("questions", len(ans_qs), "workers", args.workers, "max_rounds", args.max_rounds, flush=True)
    recs = []
    errs = []
    tstart = time.time()
    outp = Path(args.out)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(works, q): q for q in ans_qs}
        for f in as_completed(futs):
            try:
                recs.append(f.result())
            except Exception as exc:
                errs.append(repr(exc))
                print("ERR", repr(exc), flush=True)
            if args.debug and len(recs) <= 5:
                print(json.dumps(recs[-1], ensure_ascii=False)[:800], flush=True)
            if len(recs) % 25 == 0:
                print("done", len(recs), round(time.time() - tstart, 1), "s", flush=True)
                recs.sort(key=lambda r: r["qid"])
                outp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs), encoding="utf-8")
    recs.sort(key=lambda r: r["qid"])
    outp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs), encoding="utf-8")
    print("saved", args.out, len(recs), "errors", len(errs), flush=True)

    overall = _summ(recs)
    groups = {"early": _summ([r for r in recs if r["qid"] in early]),
              "control": _summ([r for r in recs if r["qid"] in ctrl])}
    quote_total = {k: sum(r["quote_stats"].get(k, 0) for r in recs) for k in QSTAT_KEYS}
    summary = {"n": len(recs), "max_rounds": args.max_rounds, "model": args.model,
               "overall": overall, "by_group": groups, "quote_stats_total": quote_total,
               "errors": errs[:20], "error_count": len(errs)}
    Path(args.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False)[:2000], flush=True)


if __name__ == "__main__":
    main()
