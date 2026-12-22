"""mh_agent_loop_v2.py — prompt v2: quote-grounded gap check + claim/skeptic verification.

Same 300-question sample as approved (out/mh_b2_v2_sample_qids.json), same init (B0 rerank top5 child),
same search (bge-m3 hybrid RRF + bge-reranker-base 20->5), same max_rounds=2.
Changes ONLY the stopping prompt / verification:
  1) GAP_SYSTEM_V2: covered=true requires an exact quote + evidence[n]; code checks substring.
  2) after done: candidate answer -> CLAIM check (claims need supporting quotes, all question parts addressed).
  3) after claim passes: SKEPTIC check ("assume insufficient: what is missing?").
  4) any failed check may give one new query -> search -> loop (same max_rounds budget).

Run: python src/mh_agent_loop_v2.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import hybrid  # noqa: E402
import generate as G  # noqa: E402
from mh_bm25 import BM25Index  # noqa: E402
from mh_agent_loop import (load_jsonl, chat, coverage, fmt_evidence, GAP_USER,
                           ANSWER_SYSTEM, ANSWER_USER, ANSWER_MAX_TOKENS, GAP_MAX_TOKENS)  # noqa: E402

OUT = ROOT / "out"
FENCE = chr(96) * 3
CLAIM_MAX_TOKENS = 350
SKEPTIC_MAX_TOKENS = 200

GAP_SYSTEM_V2 = (
    "You are the evidence-gap checker of a retrieval QA system. You do NOT answer the question.\n"
    "1. Decompose the question into the 1-4 facts/parts that must be known to answer it fully. "
    "Include every constraint the question states: named entity, number/date, comparison side, causal link.\n"
    "2. For each part, covered=true ONLY IF you can point to the numbered evidence item [n] that states it AND "
    "provide at least one quotes[] string: an exact contiguous substring copied character-for-character from that item's text "
    "(10-80 characters; no ellipsis; no paraphrase). Put the item number in evidence[].\n"
    "   If no exact quote exists, set covered=false, evidence=[], quotes=[].\n"
    "3. If any part is covered=false: done=false and combine the missing parts into ONE short search query "
    "(<= 25 words) using names/terms likely to appear in news articles. Do not repeat the question verbatim.\n"
    "4. done=true ONLY IF every part is covered=true with evidence[] and an exact quote. If unsure, set covered=false.\n"
    "Reply with one JSON object only, no markdown fence, no explanation:\n"
    '{"parts":[{"ask":"...","covered":false,"evidence":[],"quotes":[]}],"missing":["..."],"done":false,"query":"..."}'
)

CLAIM_SYSTEM = (
    "You are a strict claim verifier for a retrieval QA answer. You do NOT write a new answer.\n"
    "Input: a question, numbered evidence, and a candidate answer.\n"
    "1. Break the candidate answer into its factual claims (1-4). For each claim, supported=true ONLY IF a literal contiguous quote "
    "from one evidence item directly supports it; copy the quote exactly (10-80 chars) into quote and put its [n] in evidence[].\n"
    "2. Also check that the answer addresses EVERY part of the question (every named entity, number/date, comparison side, causal link). "
    "If any required part is missing or unanswered, all_ok=false.\n"
    "3. If any claim is unsupported, or the answer is incomplete, or it says INSUFFICIENT: all_ok=false and give ONE new search "
    "query (<=25 words) for the missing fact in query; list what is missing in missing[].\n"
    "4. Otherwise all_ok=true, missing=[], query=\"\".\n"
    "A bare [n] citation without a supporting quote is NOT support. Reply with one JSON object only:\n"
    '{"claims":[{"text":"...","supported":true,"evidence":[1],"quote":"..."}],"all_ok":true,"missing":[],"query":""}'
)

CLAIM_USER = "Question: {question}\n\nEvidence (numbered [1]-[{n}]):\n{context}\n\nCandidate answer:\n{answer}\n"

SKEPTIC_SYSTEM = (
    "You are a skeptical reviewer for a retrieval QA system. You do NOT answer the question.\n"
    "A previous checker claimed the evidence is sufficient. Assume that is wrong: look for ONE missing required fact, "
    "a constraint from the question that the evidence does not support (named entity, number/date, comparison side, causal link).\n"
    "If a crucial fact is missing: sufficient=false, say what is missing in missing[], and give ONE new search query (<=25 words) in query.\n"
    "Only if nothing essential is missing: sufficient=true, missing=[], query=\"\".\n"
    "Reply JSON only: {\"sufficient\":true,\"missing\":[],\"query\":\"\"}"
)

SKEPTIC_USER = "Question: {question}\n\nCandidate answer: {answer}\n\nEvidence (numbered [1]-[{n}]):\n{context}\n"

_WS = re.compile(r"\s+")


def _norm(s: str) -> str:
    s = (s or "").replace("\u201c", '"').replace("\u201d", '"').replace("\u2019", "'").replace("\u2018", "'")
    return _WS.sub(" ", s).strip().lower()


def _jobj(text: str):
    s = (text or "").strip()
    if s.startswith(FENCE):
        s = s[3:].lstrip()
        if s.lower().startswith("json"):
            s = s[4:].lstrip()
    if s.endswith(FENCE):
        s = s[:-3].strip()
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return None
    for strict in (True, False):
        try:
            obj = json.loads(s[i:j + 1], strict=strict)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def validate_gap(obj: dict, ev: list[dict]):
    """Code-level check: every covered=true part needs a quote that really occurs in the evidence."""
    evn = [_norm(e.get("text", "")) for e in ev]
    stats = {"n_parts": 0, "n_covered_true": 0, "n_quote_valid": 0, "n_demoted": 0}
    parts = []
    for p in (obj.get("parts") or []):
        if not isinstance(p, dict):
            continue
        ask = str(p.get("ask") or "")[:300]
        covered = bool(p.get("covered"))
        ids = [int(x) for x in (p.get("evidence") or []) if str(x).isdigit() and 1 <= int(x) <= len(ev)]
        qs = p.get("quotes")
        if isinstance(qs, str):
            qs = [qs]
        if not isinstance(qs, list):
            qs = []
        valid_quotes = []
        used_ids = set()
        if covered:
            stats["n_covered_true"] += 1
            for q in qs:
                if not isinstance(q, str):
                    continue
                qn = _norm(q).strip('"').strip("'")
                if len(qn) < 3:
                    continue
                hit = None
                for i in (ids or list(range(1, len(ev) + 1))):
                    if qn in evn[i - 1]:
                        hit = i
                        break
                if hit is None:
                    for i in range(1, len(ev) + 1):
                        if qn in evn[i - 1]:
                            hit = i
                            break
                if hit is not None:
                    valid_quotes.append(q[:300])
                    used_ids.add(hit)
            if valid_quotes:
                stats["n_quote_valid"] += 1
                ids = sorted(used_ids)
                qs = valid_quotes
            else:
                covered = False
                ids = []
                qs = []
                stats["n_demoted"] += 1
        else:
            ids = []
            qs = []
        parts.append({"ask": ask, "covered": covered, "evidence": ids, "quotes": qs})
        stats["n_parts"] += 1
    if not parts:
        return None, stats
    done = all(p["covered"] for p in parts) and bool(obj.get("done", True))
    query = str(obj.get("query") or "").strip()[:300]
    missing = [str(x)[:300] for x in (obj.get("missing") or []) if str(x).strip()]
    return {"parts": parts, "missing": missing, "done": done, "query": query}, stats


def verify_claim(obj: dict, ev: list[dict]):
    evn = [_norm(e.get("text", "")) for e in ev]
    claims = []
    oks = []
    for c in (obj.get("claims") or []):
        if not isinstance(c, dict):
            continue
        text = str(c.get("text") or "")[:300]
        supported = bool(c.get("supported"))
        qs = c.get("quote") or c.get("quotes") or ""
        if isinstance(qs, list):
            qs = qs[0] if qs else ""
        qn = _norm(str(qs)).strip('"').strip("'")
        ids = [int(x) for x in (c.get("evidence") or []) if str(x).isdigit() and 1 <= int(x) <= len(ev)]
        hit = None
        if qn and len(qn) >= 3:
            for i in (ids or list(range(1, len(ev) + 1))):
                if qn in evn[i - 1]:
                    hit = i
                    break
            if hit is None:
                for i in range(1, len(ev) + 1):
                    if qn in evn[i - 1]:
                        hit = i
                        break
        ok = supported and hit is not None
        oks.append(ok)
        claims.append({"text": text, "supported": ok, "evidence": [hit] if hit else [], "quote": str(qs)[:200]})
    all_ok = bool(obj.get("all_ok")) and bool(claims) and all(oks)
    missing = [str(x)[:300] for x in (obj.get("missing") or []) if str(x).strip()]
    query = str(obj.get("query") or "").strip()[:300]
    return {"claims": claims, "all_ok": all_ok, "missing": missing, "query": query}


def _summ(recs: list[dict]) -> dict:
    n = len(recs)
    if not n:
        return {"n": 0}
    ic = sum(r["initial_coverage"] for r in recs) / n
    fc = sum(r["final_coverage"] for r in recs) / n
    ia = sum(r["initial_all_gold"] for r in recs) / n
    fa = sum(r["final_all_gold"] for r in recs) / n
    gained = sum(1 for r in recs if r["final_coverage"] > r["initial_coverage"])
    lost = sum(1 for r in recs if r["final_coverage"] < r["initial_coverage"])
    usage = {k: sum(r["usage"].get(k, 0) for r in recs) for k in
             ("gap_in", "gap_out", "ans_in", "ans_out", "claim_in", "claim_out", "skep_in", "skep_out")}
    return {
        "n": n,
        "initial_coverage": round(ic, 4), "final_coverage": round(fc, 4),
        "initial_all_gold": round(ia, 4), "final_all_gold": round(fa, 4),
        "gained": gained, "lost": lost,
        "avg_gap_calls": round(sum(r["n_gap_calls"] for r in recs) / n, 2),
        "avg_answer_calls": round(sum(r.get("n_answer_calls", 0) for r in recs) / n, 2),
        "avg_claim_calls": round(sum(r.get("n_claim_calls", 0) for r in recs) / n, 2),
        "avg_skeptic_calls": round(sum(r.get("n_skeptic_calls", 0) for r in recs) / n, 2),
        "avg_queries": round(sum(r["n_queries"] for r in recs) / n, 2),
        "avg_evidence_final": round(sum(r["n_evidence_final"] for r in recs) / n, 2),
        "stop_reasons": dict(Counter(r["stop_reason"] for r in recs)),
        "usage_total": usage,
        "avg_latency_ms": round(sum(r["latency_ms"] for r in recs) / n, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-rounds", type=int, default=2)
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--sample", default=str(OUT / "mh_b2_v2_sample_qids.json"))
    ap.add_argument("--out", default=str(OUT / "mh_b2_v2_sample.jsonl"))
    ap.add_argument("--summary", default=str(OUT / "mh_b2_v2_sample_summary.json"))
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    chunks = load_jsonl(OUT / "mh_chunks.jsonl")
    qs = json.loads((ROOT / "data" / "multihop" / "questions.json").read_text(encoding="utf-8"))
    for i, q in enumerate(qs):
        q["qid"] = f"q{i:04d}"
    samp = json.loads(Path(args.sample).read_text(encoding="utf-8"))
    early = set(samp["early_done_qids"]); ctrl = set(samp["control_done_qids"])
    keep = early | ctrl
    ans_qs = [q for q in qs if q.get("question_type") != "null_query" and q["qid"] in keep]
    assert len(ans_qs) == 300, len(ans_qs)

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

    def answer(question: str, ev: list[dict]):
        msgs = [{"role": "system", "content": ANSWER_SYSTEM},
                {"role": "user", "content": ANSWER_USER.format(context=fmt_evidence(ev), question=question)}]
        return chat(client, args.model, msgs, ANSWER_MAX_TOKENS)

    def add_usage(u, usage, pre):
        usage[pre + "_in"] = usage.get(pre + "_in", 0) + u["in"]
        usage[pre + "_out"] = usage.get(pre + "_out", 0) + u["out"]

    def works(q):
        facts = [e["fact"] for e in q.get("evidence_list") or []]
        qid = q["qid"]
        init_ids = [str(c) for c in top[qid][:5]]
        ev = [{"cid": c, "text": text_by_id[c], "title": sections.get(c, ""), "round": 0} for c in init_ids]
        init_cov = coverage(ev, facts)
        usage = {}
        n_gap = n_ans = n_claim = n_skep = 0
        qstats = {"n_parts": 0, "n_covered_true": 0, "n_quote_valid": 0, "n_demoted": 0}
        queries = []; trace = []; stop = "max_rounds"
        answer_text = ""
        t0 = time.perf_counter()

        for rnd in range(args.max_rounds + 1):
            hist = "; ".join(queries) if queries else "none"
            msgs = [{"role": "system", "content": GAP_SYSTEM_V2},
                    {"role": "user", "content": GAP_USER.format(question=q["query"], history=hist, n=len(ev), context=fmt_evidence(ev))}]
            raw, u, lat = chat(client, args.model, msgs, GAP_MAX_TOKENS, json_mode=True)
            n_gap += 1; add_usage(u, usage, "gap")
            obj = _jobj(raw)
            if obj is None:
                stop = "gap_parse_error"; break
            payload, st = validate_gap(obj, ev)
            for k in qstats:
                qstats[k] += st[k]
            if payload is None:
                stop = "gap_parse_error"; break
            tr = {"round": rnd, "n_ev": len(ev), "done": payload["done"], "raw_done": bool(obj.get("done")),
                  "missing": payload["missing"][:4], "query": payload["query"],
                  "n_parts": st["n_parts"], "n_covered": st["n_covered_true"],
                  "n_demoted": st["n_demoted"], "n_quote_valid": st["n_quote_valid"]}
            trace.append(tr)
            q_next = None
            if payload["done"]:
                try:
                    ans, ua, _ = answer(q["query"], ev)
                except Exception as exc:
                    stop = "answer_error"; answer_text = f"__ERROR__ {exc!r}"[:200]; break
                n_ans += 1; add_usage(ua, usage, "ans"); answer_text = ans
                cmsgs = [{"role": "system", "content": CLAIM_SYSTEM},
                         {"role": "user", "content": CLAIM_USER.format(question=q["query"], n=len(ev), context=fmt_evidence(ev), answer=ans)}]
                craw, cu, _ = chat(client, args.model, cmsgs, CLAIM_MAX_TOKENS, json_mode=True)
                n_claim += 1; add_usage(cu, usage, "claim")
                cobj = _jobj(craw)
                if cobj is None:
                    stop = "claim_parse_error"; break
                cv = verify_claim(cobj, ev)
                tr["claim_ok"] = cv["all_ok"]; tr["claim_n"] = len(cv["claims"])
                tr["claim_missing"] = cv["missing"][:3]; tr["claim_query"] = cv["query"]
                if cv["all_ok"]:
                    smsgs = [{"role": "system", "content": SKEPTIC_SYSTEM},
                             {"role": "user", "content": SKEPTIC_USER.format(question=q["query"], answer=ans, n=len(ev), context=fmt_evidence(ev))}]
                    sraw, su, _ = chat(client, args.model, smsgs, SKEPTIC_MAX_TOKENS, json_mode=True)
                    n_skep += 1; add_usage(su, usage, "skep")
                    sobj = _jobj(sraw)
                    if sobj is None:
                        stop = "skeptic_parse_error"; break
                    tr["skeptic_ok"] = bool(sobj.get("sufficient"))
                    tr["skeptic_query"] = str(sobj.get("query") or "")[:300]
                    if tr["skeptic_ok"]:
                        stop = "done_verified"; break
                    q_next = tr["skeptic_query"] or " ".join(str(x) for x in (sobj.get("missing") or []))[:300]
                else:
                    q_next = cv["query"] or " ".join(cv["missing"])[:300]
            else:
                q_next = payload["query"]

            if not q_next:
                stop = "no_query" if not payload["done"] else "verify_no_query"
                break
            if q_next in queries:
                stop = "repeat_query"
                break
            if rnd >= args.max_rounds:
                stop = "max_rounds"
                break
            queries.append(q_next)
            hit_ids = search(q_next, 5)
            seen = {e["cid"] for e in ev}
            added = [c for c in hit_ids if c not in seen]
            ev.extend({"cid": c, "text": text_by_id[c], "title": sections.get(c, ""), "round": rnd + 1} for c in added)
            trace[-1]["added"] = len(added)
            if not added:
                stop = "no_new_evidence"
                break

        final_cov = coverage(ev, facts)
        if stop != "done_verified":
            try:
                a2, ua2, _ = answer(q["query"], ev)
                n_ans += 1; add_usage(ua2, usage, "ans"); answer_text = a2
            except Exception as exc:
                answer_text = f"__ERROR__ {exc!r}"[:200]

        return {
            "qid": qid, "question_type": q["question_type"], "question": q["query"], "gold_answer": q["answer"],
            "initial_coverage": round(init_cov, 4), "final_coverage": round(final_cov, 4),
            "initial_all_gold": int(init_cov == 1.0), "final_all_gold": int(final_cov == 1.0),
            "init_mode": "child", "n_evidence_initial": len(init_ids), "n_evidence_final": len(ev),
            "n_gap_calls": n_gap, "n_queries": len(queries), "queries": queries, "trace": trace,
            "stop_reason": stop, "usage": usage, "latency_ms": int((time.perf_counter() - t0) * 1000),
            "answer": answer_text, "n_answer_calls": n_ans, "n_claim_calls": n_claim, "n_skeptic_calls": n_skep,
            "quote_stats": qstats,
        }

    print("questions", len(ans_qs), "workers", args.workers, "max_rounds", args.max_rounds, flush=True)
    recs = []; errs = []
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
    quote_total = {k: sum(r["quote_stats"].get(k, 0) for r in recs) for k in ("n_parts", "n_covered_true", "n_quote_valid", "n_demoted")}
    summary = {"n": len(recs), "max_rounds": args.max_rounds, "model": args.model,
               "overall": overall, "by_group": groups, "quote_stats_total": quote_total,
               "errors": errs[:20], "error_count": len(errs)}
    Path(args.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False)[:2000], flush=True)


if __name__ == "__main__":
    main()
