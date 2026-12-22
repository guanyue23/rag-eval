"""mh_agent_loop.py — B2: MultiHop-RAG 缺口驱动多轮检索（在 B1 父子块证据上）.

初始证据 = B1 同一份: B0 rerank top5 child → 所属 parent 去重 union.
循环: gap-check LLM 把问题拆成 1–4 个要点 → 逐条判 covered → 缺失要点合成 query
      → hybrid (bge-m3 + BM25 RRF) → bge-reranker-base 20→5 → parent 去重追加 → 再检.
停: done / no_query / repeat_query / no_new_evidence / max_rounds / gap_parse_error.
最后: 用全部 evidence 生成简短答案 (可选 --with-baseline-answers 也在初始证据上答一次).

用法: python src/mh_agent_loop.py --limit 20 --debug   # 冒烟
      python src/mh_agent_loop.py --workers 8         # 全量 2255
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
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

OUT = ROOT / "out"
FENCE = chr(96) * 3

GAP_SYSTEM = (
    "You are the evidence-gap checker of a retrieval QA system. You do NOT answer the question.\n"
    "1. Decompose the question into the 1-4 facts/parts that must be known to answer it fully.\n"
    "2. For each part, judge whether the CURRENT EVIDENCE below supports it from its literal text.\n"
    "   covered=true only if you can point to a numbered evidence item [n]; put those numbers in evidence[].\n"
    "   If not supported, covered=false and evidence=[].\n"
    "3. If any part is covered=false: done=false and combine the missing parts into ONE short search query\n"
    "   (<= 25 words) using names/terms likely to appear in news articles. Do not repeat the question verbatim.\n"
    "4. If every part is covered=true: done=true, query=\"\", missing=[].\n"
    "Reply with one JSON object only, no markdown fence, no explanation:\n"
    '{"parts":[{"ask":"...","covered":false,"evidence":[]}],"missing":["..."],"done":false,"query":"..."}'
)

GAP_USER = (
    "Question: {question}\n\n"
    "Previous search queries (do NOT repeat): {history}\n\n"
    "Current evidence (numbered [1]-[{n}]):\n{context}\n"
)

ANSWER_SYSTEM = (
    "Answer the question using ONLY the provided evidence.\n"
    "Rules: cite [n] for every factual sentence; use the evidence's numbers. "
    "If the evidence is insufficient to answer, output exactly: INSUFFICIENT.\n"
    "Answer concisely: one short phrase or at most two sentences; do not hedge."
)
ANSWER_USER = "Evidence:\n{context}\n\nQuestion: {question}\n\nWrite: The answer to the question is \"<short answer>\""

ANSWER_MAX_TOKENS = 120
GAP_MAX_TOKENS = 350


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def chat(client, model: str, messages: list[dict], max_tokens: int, json_mode: bool = False):
    kwargs = dict(model=model, messages=messages, temperature=0.0, max_tokens=max_tokens)
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    t0 = time.perf_counter()
    try:
        resp = client.chat.completions.create(**kwargs)
    except Exception:
        if json_mode:
            kwargs.pop("response_format", None)
            resp = client.chat.completions.create(**kwargs)
        else:
            raise
    lat = int((time.perf_counter() - t0) * 1000)
    text = (resp.choices[0].message.content or "").strip()
    u = resp.usage
    return text, {"in": int(getattr(u, "prompt_tokens", 0) or 0), "out": int(getattr(u, "completion_tokens", 0) or 0)}, lat


def parse_gap(text: str):
    s = text.strip()
    if s.startswith(FENCE):
        s = s[3:].lstrip()
        if s.startswith("json"):
            s = s[4:].lstrip()
    if s.endswith(FENCE):
        s = s[:-3].strip()
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        obj = json.loads(s[i:j+1])
    except Exception:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("parts"), list) or not obj["parts"]:
        return None
    parts = []
    for p in obj["parts"]:
        if isinstance(p, dict):
            parts.append({"ask": str(p.get("ask") or "")[:300],
                          "covered": bool(p.get("covered")),
                          "evidence": [int(x) for x in (p.get("evidence") or []) if str(x).isdigit()]})
    if any(not p["covered"] for p in parts):
        done = False
    else:
        done = bool(obj.get("done", True))
    query = str(obj.get("query") or "").strip()[:300]
    missing = [str(x)[:300] for x in (obj.get("missing") or []) if str(x).strip()]
    return {"parts": parts, "missing": missing, "done": done, "query": query}


def fmt_evidence(ev: list[dict]) -> str:
    return "\n\n".join(f'[{i}] ({e.get("title","")})\n{e["text"]}' for i, e in enumerate(ev, 1))


def coverage(ev: list[dict], facts: list[str]) -> float:
    ctx = "\n".join(e["text"] for e in ev)
    return sum(1 for f in facts if f in ctx) / len(facts) if facts else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--qids-file", default="", help="optional JSON list or newline-delimited qids; restrict the run to these questions in original order")
    ap.add_argument("--plan-only", action="store_true", help="validate the selected question set and exit before loading models or calling any API")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-rounds", type=int, default=2)
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--out", default=str(OUT / "mh_b2_full.jsonl"))
    ap.add_argument("--summary", default=str(OUT / "mh_b2_summary.json"))
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--with-baseline-answers", action="store_true")
    ap.add_argument("--init", choices=["parent", "child"], default="parent",
                    help="parent = B1-style initial evidence (default, original run); child = B0 top5 child chunks (B2 = B0 + agent)")
    args = ap.parse_args()

    chunks = load_jsonl(OUT / "mh_chunks.jsonl")
    parents = load_jsonl(OUT / "mh_parents.jsonl")
    qs = json.loads((ROOT / "data" / "multihop" / "questions.json").read_text(encoding="utf-8"))
    for i, q in enumerate(qs):
        q["qid"] = f"q{i:04d}"
    ans_qs = [q for q in qs if q.get("question_type") != "null_query"]
    if args.limit:
        ans_qs = ans_qs[:args.limit]
    if args.qids_file:
        raw = Path(args.qids_file).read_text(encoding="utf-8").strip()
        if raw.startswith("["):
            wanted = json.loads(raw)
        else:
            wanted = [line.strip() for line in raw.splitlines() if line.strip()]
        if not all(isinstance(x, str) for x in wanted) or len(wanted) != len(set(wanted)):
            raise SystemExit("qids file must contain unique string qids")
        known = {q["qid"] for q in ans_qs}
        unknown = sorted(set(wanted) - known)
        if unknown:
            raise SystemExit(f"qids file has {len(unknown)} unknown qids, e.g. {unknown[:5]}")
        wanted_set = set(wanted)
        ans_qs = [q for q in ans_qs if q["qid"] in wanted_set]
    if args.plan_only:
        from collections import Counter
        print(json.dumps({"n": len(ans_qs), "by_type": dict(Counter(q["question_type"] for q in ans_qs)), "first": ans_qs[0]["qid"] if ans_qs else None, "last": ans_qs[-1]["qid"] if ans_qs else None}, ensure_ascii=False))
        return
    top = json.loads((OUT / "mh_b0_predictions.json").read_text(encoding="utf-8"))["rerank"]

    emb = np.load(OUT / "mh_embeddings.npy")
    cids = [c["id"] for c in chunks]
    text_by_id = {c["id"]: c["text"] for c in chunks}
    parent_of = {c["id"]: c["parent_id"] for c in chunks}
    ptext = {p["id"]: p["text"] for p in parents}
    ptitle = {p["id"]: str(p.get("title") or "") for p in parents}
    sections = {c["id"]: str(c.get("title") or "") for c in chunks}
    bm = BM25Index(chunks)

    client = G.build_client()
    print("loading encoder + reranker ...", flush=True)
    import torch
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(str(Path(r"D:/DSH-data/workspace_history_chat/models/bge-m3")), device="cuda" if torch.cuda.is_available() else "cpu")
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

    def make_ev(pid: str, rnd: int):
        return {"pid": pid, "text": ptext[pid], "title": ptitle.get(pid, ""), "round": rnd}

    def answer(question: str, ev: list[dict]):
        ctx = fmt_evidence(ev)
        msgs = [{"role": "system", "content": ANSWER_SYSTEM},
                {"role": "user", "content": ANSWER_USER.format(context=ctx, question=question)}]
        text, u, lat = chat(client, args.model, msgs, ANSWER_MAX_TOKENS)
        return text, u, lat

    def works(q):
        facts = [e["fact"] for e in q.get("evidence_list") or []]
        qid = q["qid"]
        if args.init == "child":
            init_ids = [str(c) for c in top[qid][:5]]
            ev = [{"cid": c, "text": text_by_id[c], "title": sections.get(c, ""), "round": 0} for c in init_ids]
        else:
            init_ids = list(dict.fromkeys(parent_of[str(c)] for c in top[qid][:5]))
            ev = [make_ev(p, 0) for p in init_ids]
        init_cov = coverage(ev, facts)
        usage = {"gap_in": 0, "gap_out": 0, "ans_in": 0, "ans_out": 0}
        n_gap = 0; n_ans = 1; queries = []; trace = []
        stop = "max_rounds"
        t0 = time.perf_counter()
        for rnd in range(args.max_rounds + 1):
            hist = "; ".join(queries) if queries else "none"
            msgs = [{"role": "system", "content": GAP_SYSTEM},
                    {"role": "user", "content": GAP_USER.format(question=q["query"], history=hist, n=len(ev), context=fmt_evidence(ev))}]
            raw, u, lat = chat(client, args.model, msgs, GAP_MAX_TOKENS, json_mode=True)
            n_gap += 1; usage["gap_in"] += u["in"]; usage["gap_out"] += u["out"]
            payload = parse_gap(raw)
            if payload is None:
                stop = "gap_parse_error"; trace.append({"round": rnd, "raw": raw[:200]}); break
            trace.append({"round": rnd, "done": payload["done"], "missing": payload["missing"][:4], "query": payload["query"], "n_ev": len(ev)})
            if payload["done"]:
                stop = "done"; break
            if not payload["query"]:
                stop = "no_query"; break
            if payload["query"] in queries:
                stop = "repeat_query"; break
            if rnd >= args.max_rounds:
                stop = "max_rounds"; break
            queries.append(payload["query"])
            hit_ids = search(payload["query"], 5)
            if args.init == "child":
                newp = [c for c in dict.fromkeys(hit_ids)]
                seen = {e.get("cid") for e in ev}
                added = [c for c in newp if c not in seen]
                ev.extend({"cid": c, "text": text_by_id[c], "title": sections.get(c, ""), "round": rnd + 1} for c in added)
            else:
                newp = list(dict.fromkeys(parent_of[c] for c in hit_ids))
                added = [p for p in newp if p not in {e["pid"] for e in ev}]
                ev.extend(make_ev(p, rnd + 1) for p in added)
            trace[-1]["added"] = len(added)
            if not added:
                stop = "no_new_evidence"; break
        final_cov = coverage(ev, facts)
        ans = ""
        lat_a = 0
        try:
            ans, ua, lat_a = answer(q["query"], ev)
            usage["ans_in"] += ua["in"]; usage["ans_out"] += ua["out"]
        except Exception as exc:
            ans = f"__ERROR__ {exc!r}"[:200]
            lat_a = 0
        rec = {
            "qid": qid, "question_type": q["question_type"], "question": q["query"], "gold_answer": q["answer"],
            "initial_coverage": round(init_cov, 4), "final_coverage": round(final_cov, 4),
            "initial_all_gold": int(init_cov == 1.0), "final_all_gold": int(final_cov == 1.0),
            "init_mode": args.init, "n_evidence_initial": len(init_ids), "n_evidence_final": len(ev),
            "n_gap_calls": n_gap, "n_queries": len(queries), "queries": queries, "trace": trace,
            "stop_reason": stop, "usage": usage, "latency_ms": int((time.perf_counter()-t0)*1000),
            "answer": ans, "answer_latency_ms": lat_a,
        }
        if args.with_baseline_answers:
            try:
                b_ans, ub, _ = answer(q["query"], ev[:len(init_ids)])
                rec["baseline_answer"] = b_ans; rec["baseline_usage"] = ub
            except Exception:
                rec["baseline_answer"] = ""
        return rec

    print("questions", len(ans_qs), "workers", args.workers, flush=True)
    recs = []
    tstart = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(works, q): q for q in ans_qs}
        for f in as_completed(futs):
            recs.append(f.result())
            if args.debug and len(recs) <= 5:
                print(json.dumps(recs[-1], ensure_ascii=False)[:800], flush=True)
            if len(recs) % 100 == 0:
                print("done", len(recs), round(time.time()-tstart,1), "s", flush=True)
    recs.sort(key=lambda r: r["qid"])
    Path(args.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs), encoding="utf-8")
    print("saved", args.out, len(recs), flush=True)

    n = len(recs)
    ic = sum(r["initial_coverage"] for r in recs)/n; fc = sum(r["final_coverage"] for r in recs)/n
    ia = sum(r["initial_all_gold"] for r in recs)/n; fa = sum(r["final_all_gold"] for r in recs)/n
    gained = sum(1 for r in recs if r["final_coverage"] > r["initial_coverage"])
    lost = sum(1 for r in recs if r["final_coverage"] < r["initial_coverage"])
    from collections import Counter
    stops = Counter(r["stop_reason"] for r in recs)
    usage_tot = {k: sum(r["usage"].get(k,0) for r in recs) for k in ("gap_in","gap_out","ans_in","ans_out")}
    summary = {"n": n, "max_rounds": args.max_rounds, "model": args.model,
               "initial_coverage": round(ic,4), "final_coverage": round(fc,4),
               "initial_all_gold": round(ia,4), "final_all_gold": round(fa,4),
               "gained": gained, "lost": lost,
               "avg_gap_calls": round(sum(r["n_gap_calls"] for r in recs)/n, 2),
               "avg_queries": round(sum(r["n_queries"] for r in recs)/n, 2),
               "avg_evidence_final": round(sum(r["n_evidence_final"] for r in recs)/n, 2),
               "stop_reasons": dict(stops), "usage_total": usage_tot,
               "avg_latency_ms": round(sum(r["latency_ms"] for r in recs)/n,1)}
    Path(args.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
