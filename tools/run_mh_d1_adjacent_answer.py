"""D1: v2 final evidence + adjacent-chunk expansion, then ONE answer call per question.

Approved run (m01820): 300 questions from out/mh_b2_v2_sample.jsonl, answer-only,
deepseek-flash, thinking disabled (to match the earlier non-thinking answer call).
No gap/claim/skeptic calls. The evidence expansion is deterministic and copies the
earlier offline oracle in workspace main_adjexpand.py: for every v2 final evidence chunk,
add same-document chunks whose chunk_index differs by exactly 1, in document order.

Examples:
  python tools/run_mh_d1_adjacent_answer.py --plan-only
  python tools/run_mh_d1_adjacent_answer.py --workers 8
  python tools/run_mh_d1_adjacent_answer.py --resume --workers 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from mh_agent_loop import ANSWER_SYSTEM, ANSWER_USER, ANSWER_MAX_TOKENS, fmt_evidence, coverage  # noqa: E402
from eval_mh_accuracy import extract_answer, overlap_hit, add_accuracy  # noqa: E402

OUT = ROOT / "out"
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_OUT = OUT / "mh_b2_d1_adjacent_answer.jsonl"
DEFAULT_SUMMARY = OUT / "mh_b2_d1_adjacent_answer_summary.json"
DEFAULT_EXPANDED = OUT / "mh_b2_d1_expanded_evidence.jsonl"

# Official DeepSeek page read 2026-12-20; CNY per million tokens, idle vs peak.
RATE_IDLE = {"hit": 0.02, "miss": 1.0, "out": 4.0}
RATE_PEAK = {"hit": 0.04, "miss": 2.0, "out": 8.0}


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load_inputs(v2_path: Path, replay_path: Path, chunks_path: Path, questions_path: Path):
    v2 = load_jsonl(v2_path)
    replay = load_jsonl(replay_path)
    chunks = load_jsonl(chunks_path)
    qs = json.loads(questions_path.read_text(encoding="utf-8"))
    for i, q in enumerate(qs):
        q["qid"] = f"q{i:04d}"
    qmap = {q["qid"]: q for q in qs}
    v2map = {r["qid"]: r for r in v2}
    repmap = {r["qid"]: r for r in replay}
    assert len(v2) == len(v2map) == 300, (len(v2), len(v2map))
    assert len(replay) == len(repmap) == 300, (len(replay), len(repmap))
    assert set(v2map) == set(repmap) and set(v2map) <= set(qmap) and len(qmap) == 2556
    assert all(r.get("match") is True for r in replay)
    byid = {c["id"]: c for c in chunks}
    bydoc = defaultdict(list)
    for c in chunks:
        bydoc[c["doc_id"]].append(c)
    for d in bydoc.values():
        d.sort(key=lambda c: c["chunk_index"])
    return v2map, repmap, qmap, byid, bydoc


def expand_adjacent(ev: list[str], byid: dict, bydoc: dict) -> list[str]:
    out = list(dict.fromkeys(str(x) for x in ev))
    seen = set(out)
    base = list(out)  # iterate the snapshot; do not recursively expand newly added chunks
    for cid in base:
        c = byid[cid]
        for x in bydoc[c["doc_id"]]:
            if abs(int(x["chunk_index"]) - int(c["chunk_index"])) == 1 and x["id"] not in seen:
                seen.add(x["id"])
                out.append(x["id"])
    return out


def build_evidence(qids, v2map, repmap, qmap, byid, bydoc):
    rows = []
    for qid in qids:
        v2 = v2map[qid]
        ev0 = [str(x) for x in repmap[qid]["ev"]]
        ev1 = expand_adjacent(ev0, byid, bydoc)
        facts = [e["fact"] for e in qmap[qid].get("evidence_list") or []]
        assert facts, qid
        evrec0 = [{"cid": c, "title": byid[c].get("title") or "", "text": byid[c]["text"]} for c in ev0]
        evrec1 = [{"cid": c, "title": byid[c].get("title") or "", "text": byid[c]["text"]} for c in ev1]
        cov0 = coverage(evrec0, facts)
        cov1 = coverage(evrec1, facts)
        assert abs(cov0 - float(v2["final_coverage"])) <= 0.00011, (qid, cov0, v2["final_coverage"])
        assert cov1 + 1e-12 >= cov0
        rows.append({
            "qid": qid, "question_type": v2["question_type"], "group": "control" if qid in CONTROL else "early",
            "evidence_v2": ev0, "evidence_expanded": ev1,
            "n_evidence_v2": len(ev0), "n_evidence_expanded": len(ev1), "n_added": len(ev1) - len(ev0),
            "coverage_v2": round(cov0, 6), "coverage_expanded": round(cov1, 6),
            "all_gold_v2": int(abs(cov0 - 1.0) < 1e-12), "all_gold_expanded": int(abs(cov1 - 1.0) < 1e-12),
            "ctx_chars_v2": sum(len(x["text"]) for x in evrec0),
            "ctx_chars_expanded": sum(len(x["text"]) for x in evrec1),
        })
    return rows


def build_messages(qid, question, expanded_ids, byid):
    ev = [{"cid": c, "title": byid[c].get("title") or "", "text": byid[c]["text"]} for c in expanded_ids]
    return [
        {"role": "system", "content": ANSWER_SYSTEM},
        {"role": "user", "content": ANSWER_USER.format(context=fmt_evidence(ev), question=question)},
    ]


def usage_parts(u) -> tuple[dict, dict]:
    """Return raw usage dict and normalized billing fields."""
    if u is None:
        raw = {}
    elif hasattr(u, "model_dump"):
        raw = u.model_dump()
    elif hasattr(u, "dict"):
        raw = u.dict()
    elif isinstance(u, dict):
        raw = dict(u)
    else:
        raw = {}
    pin = int(raw.get("prompt_tokens") or 0)
    pout = int(raw.get("completion_tokens") or 0)
    hit = raw.get("prompt_cache_hit_tokens")
    miss = raw.get("prompt_cache_miss_tokens")
    details = raw.get("prompt_tokens_details") or {}
    if hit is None and isinstance(details, dict):
        hit = details.get("cached_tokens")
    if hit is None:
        hit = 0
    if miss is None:
        miss = max(0, pin - int(hit))
    cdet = raw.get("completion_tokens_details") or {}
    reason = int(cdet.get("reasoning_tokens") or 0) if isinstance(cdet, dict) else 0
    norm = {"ans_in": pin, "ans_out": pout, "cache_hit_in": int(hit), "cache_miss_in": int(miss),
            "reasoning_out": reason, "total_tokens": int(raw.get("total_tokens") or (pin + pout))}
    return raw, norm


def cost_of(usage_list, rates):
    hit = sum(int(x.get("cache_hit_in", 0)) for x in usage_list)
    miss = sum(int(x.get("cache_miss_in", 0)) for x in usage_list)
    out = sum(int(x.get("ans_out", 0)) for x in usage_list)
    return round(hit / 1e6 * rates["hit"] + miss / 1e6 * rates["miss"] + out / 1e6 * rates["out"], 6), {"hit": hit, "miss": miss, "out": out}


def local_token_estimate(rows, v2map, qmap, byid):
    """Optional tiktoken cl100k estimate; NOT a DeepSeek billing count."""
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
    except Exception as exc:
        return {"error": repr(exc)}
    total = 0
    per = []
    for r in rows:
        qid = r["qid"]
        msgs = build_messages(qid, v2map[qid]["question"], r["evidence_expanded"], byid)
        n = sum(len(enc.encode(m["content"])) for m in msgs) + 8
        total += n
        per.append(n)
    return {"tokenizer": "tiktoken cl100k_base (approx, not DeepSeek billing tokenizer)",
            "n_questions": len(rows), "est_input_tokens": total,
            "median": sorted(per)[len(per) // 2], "p95": sorted(per)[int(len(per) * .95)],
            "note": "message overhead is only approximated; use actual API usage for cost"}


def plan_summary(rows):
    n = len(rows)
    def meank(k): return sum(float(r[k]) for r in rows) / n
    out = {"n": n, "coverage_v2": round(meank("coverage_v2"), 6), "coverage_expanded": round(meank("coverage_expanded"), 6),
           "all_gold_v2": sum(r["all_gold_v2"] for r in rows), "all_gold_expanded": sum(r["all_gold_expanded"] for r in rows),
           "avg_evidence_v2": round(meank("n_evidence_v2"), 3), "avg_evidence_expanded": round(meank("n_evidence_expanded"), 3),
           "avg_added": round(meank("n_added"), 3), "avg_ctx_chars_v2": round(meank("ctx_chars_v2"), 1), "avg_ctx_chars_expanded": round(meank("ctx_chars_expanded"), 1),
           "better": sum(r["coverage_expanded"] > r["coverage_v2"] + 1e-9 for r in rows),
           "same": sum(abs(r["coverage_expanded"] - r["coverage_v2"]) <= 1e-9 for r in rows),
           "reached_coverage_1": sum(r["coverage_expanded"] == 1.0 for r in rows)}
    by_type = {}
    for typ in sorted({r["question_type"] for r in rows}):
        xs = [r for r in rows if r["question_type"] == typ]
        by_type[typ] = {"n": len(xs), "coverage_v2": round(sum(r["coverage_v2"] for r in xs) / len(xs), 4),
                        "coverage_expanded": round(sum(r["coverage_expanded"] for r in xs) / len(xs), 4),
                        "all_gold_v2": sum(r["all_gold_v2"] for r in xs), "all_gold_expanded": sum(r["all_gold_expanded"] for r in xs)}
    out["by_type"] = by_type
    by_group = {}
    for g in ("early", "control"):
        xs = [r for r in rows if r["group"] == g]
        by_group[g] = {"n": len(xs), "coverage_v2": round(sum(r["coverage_v2"] for r in xs) / len(xs), 4),
                       "coverage_expanded": round(sum(r["coverage_expanded"] for r in xs) / len(xs), 4),
                       "all_gold_v2": sum(r["all_gold_v2"] for r in xs), "all_gold_expanded": sum(r["all_gold_expanded"] for r in xs)}
    out["by_group"] = by_group
    return out


def answer_one(client, args, qid, question, ev_ids, byid, v2, row):
    msgs = build_messages(qid, question, ev_ids, byid)
    t0 = time.perf_counter()
    last_exc = None
    for attempt in range(1, 4):
        try:
            resp = client.chat.completions.create(
                model=args.model, messages=msgs, temperature=0.0, max_tokens=ANSWER_MAX_TOKENS,
                extra_body={"thinking": {"type": "disabled"}},
            )
            msg = resp.choices[0].message
            raw, norm = usage_parts(getattr(resp, "usage", None))
            ans = (msg.content or "").strip()
            reasoning = getattr(msg, "reasoning_content", None)
            return {"qid": qid, "question_type": v2["question_type"], "group": row["group"],
                    "question": question, "gold_answer": v2["gold_answer"], "answer": ans,
                    "v2_answer": v2.get("answer", ""),
                    "evidence_v2": ev_ids[:len(row["evidence_v2"])] if False else row["evidence_v2"],
                    "evidence_expanded": ev_ids,
                    "n_evidence_v2": len(row["evidence_v2"]), "n_evidence_expanded": len(ev_ids),
                    "coverage_v2": row["coverage_v2"], "coverage_expanded": row["coverage_expanded"],
                    "all_gold_v2": row["all_gold_v2"], "all_gold_expanded": row["all_gold_expanded"],
                    "usage": norm, "raw_usage": raw, "latency_ms": int((time.perf_counter() - t0) * 1000),
                    "finish_reason": getattr(resp.choices[0], "finish_reason", None),
                    "has_reasoning_content": bool(reasoning), "reasoning_chars": len(reasoning or ""),
                    "model": args.model, "attempts": attempt, "ok": True, "error": None}
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(1.5 * attempt)
    return {"qid": qid, "question_type": v2["question_type"], "group": row["group"], "question": question,
            "gold_answer": v2["gold_answer"], "answer": "", "model": args.model, "attempts": 3,
            "ok": False, "error": repr(last_exc), "latency_ms": int((time.perf_counter() - t0) * 1000)}


def accuracy_block(records, answer_key, gold_key="gold_answer"):
    n = len(records)
    strict = sum(overlap_hit(extract_answer(str(r.get(answer_key, ""))), str(r[gold_key]), False) for r in records)
    relaxed = sum(overlap_hit(extract_answer(str(r.get(answer_key, ""))), str(r[gold_key]), True) for r in records)
    return {"strict_hits": int(strict), "strict_accuracy": round(strict / n, 4),
            "relaxed_hits": int(relaxed), "relaxed_accuracy": round(relaxed / n, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", default=str(OUT / "mh_b2_v2_sample.jsonl"))
    ap.add_argument("--replay", default=str(OUT / "mh_b2_v2_sample_replay_evidence.jsonl"))
    ap.add_argument("--chunks", default=str(OUT / "mh_chunks.jsonl"))
    ap.add_argument("--questions", default=str(ROOT / "data" / "multihop" / "questions.json"))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--summary", default=str(DEFAULT_SUMMARY))
    ap.add_argument("--expanded-out", default=str(DEFAULT_EXPANDED))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-cost-cny", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0, help="debug only; normally 0 = all 300")
    args = ap.parse_args()

    t_start = time.time()
    v2map, repmap, qmap, byid, bydoc = load_inputs(Path(args.v2), Path(args.replay), Path(args.chunks), Path(args.questions))
    qids = sorted(v2map)
    if args.limit:
        qids = qids[:args.limit]
    global CONTROL
    CONTROL = set(json.loads((OUT / "mh_b2_v2_sample_qids.json").read_text(encoding="utf-8"))["control_done_qids"])
    rows = build_evidence(qids, v2map, repmap, qmap, byid, bydoc)
    ps = plan_summary(rows)
    plan = {"n": len(rows), "model": args.model, "answer_prompt": "ANSWER_SYSTEM/ANSWER_USER from mh_agent_loop.py",
            "thinking": "disabled via extra_body.thinking.type=disabled",
            "expansion": "v2 final evidence + same-document chunk_index +/-1 (non-recursive), deduped, document order",
            "input_sha256": {"v2": sha256_file(Path(args.v2)), "replay": sha256_file(Path(args.replay)),
                             "chunks": sha256_file(Path(args.chunks)), "questions": sha256_file(Path(args.questions))},
            "oracle": ps}
    plan["local_token_estimate"] = local_token_estimate(rows, v2map, qmap, byid) if args.plan_only else None
    Path(args.expanded_out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    plan_path = OUT / "mh_b2_d1_plan.json"
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(plan, ensure_ascii=False)[:5000], flush=True)
    if args.plan_only:
        return

    if args.model != DEFAULT_MODEL:
        # allow other models only with explicit flag; this run is the approved deepseek-flash config
        pass
    out_path = Path(args.out)
    done = {}
    if out_path.exists():
        if not args.resume:
            raise SystemExit(f"output exists; use --resume or a different --out: {out_path}")
        for r in load_jsonl(out_path):
            if r.get("model") != args.model:
                raise SystemExit(f"existing output model mismatch: {r.get('model')} != {args.model}")
            if r.get("ok"):
                done[r["qid"]] = r
        print("resume: already successful", len(done), "of", len(qids), flush=True)
    todo = [qid for qid in qids if qid not in done]
    if not todo:
        print("nothing to do", flush=True)
    else:
        import generate as G
        client = G.build_client()
        print("ready", len(todo), "calls; model", args.model, "workers", args.workers, flush=True)
        allrec = list(done.values())
        for i in range(0, len(todo), args.batch_size):
            batch = todo[i:i + args.batch_size]
            recs_now = []
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(answer_one, client, args, qid, v2map[qid]["question"], [x for x in next(r for r in rows if r["qid"] == qid)["evidence_expanded"]], byid, v2map[qid], next(r for r in rows if r["qid"] == qid)): qid for qid in batch}
                for f in as_completed(futs):
                    rec = f.result(); recs_now.append(rec); allrec.append(rec)
            with open(out_path, "a", encoding="utf-8") as fh:
                for rec in recs_now:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            u = [r.get("usage", {}) for r in recs_now if r.get("ok")]
            c_idle, uu = cost_of(u, RATE_IDLE)
            u_all = [r.get("usage", {}) for r in allrec if r.get("ok")]
            c_allmiss = round(sum(int(x.get("ans_in", 0)) for x in u_all) / 1e6 * 1.0 + sum(int(x.get("ans_out", 0)) for x in u_all) / 1e6 * 4.0, 6)
            print("done", len(allrec), "/", len(qids), "batch", len(recs_now), "ok", sum(r.get("ok", False) for r in recs_now),
                  "batch_cost_idle", c_idle, "cumulative_allmiss_upper", c_allmiss, "wall", round(time.time() - t_start, 1), flush=True)
            if c_allmiss >= args.max_cost_cny:
                print("BUDGET_GUARD_STOP cumulative all-miss upper cost", c_allmiss, ">= limit", args.max_cost_cny, flush=True)
                break
        # final sort + write (preserve failed records; do not dedupe blindly)
        with open(out_path, "w", encoding="utf-8") as fh:
            for r in sorted(allrec, key=lambda x: x["qid"]):
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    final = load_jsonl(out_path) if out_path.exists() else []
    okr = [r for r in final if r.get("ok")]
    bad = [r for r in final if not r.get("ok")]
    if not okr:
        print("NO SUCCESSFUL RECORDS", flush=True); return
    usages = [r.get("usage", {}) for r in okr]
    c_idle, uu = cost_of(usages, RATE_IDLE)
    c_peak, _ = cost_of(usages, RATE_PEAK)
    in_t = sum(int(x.get("ans_in", 0)) for x in usages); out_t = sum(int(x.get("ans_out", 0)) for x in usages)
    hit = sum(int(x.get("cache_hit_in", 0)) for x in usages); miss = sum(int(x.get("cache_miss_in", 0)) for x in usages)
    summary = {"experiment": "D1 adjacent-chunk expanded v2 evidence, answer-only", "model": args.model,
               "thinking": "disabled", "n_requested": len(qids), "n_records": len(final), "n_ok": len(okr), "n_failed": len(bad),
               "n_answer_calls": len(okr), "coverage_v2": ps["coverage_v2"], "coverage_expanded": ps["coverage_expanded"],
               "all_gold_v2": ps["all_gold_v2"], "all_gold_expanded": ps["all_gold_expanded"],
               "oracle_plan": ps, "usage_total": {"ans_in": in_t, "ans_out": out_t, "cache_hit_in": hit,
                                                     "cache_miss_in": miss, "reasoning_out": sum(int(x.get("reasoning_out", 0)) for x in usages)},
               "cost_cny_idle_estimate": c_idle, "cost_cny_peak_estimate": c_peak,
               "cost_cny_idle_allmiss_upper": round(in_t / 1e6 * 1.0 + out_t / 1e6 * 4.0, 6),
               "price_assumption": {"unit": "CNY per million tokens", "idle": RATE_IDLE, "peak": RATE_PEAK,
                                    "source": "https://api-docs.deepseek.com/zh-cn/quick_start/pricing/ (read 2026-12-20)"},
               "latency_ms_sum": sum(int(r.get("latency_ms", 0)) for r in okr),
               "wall_seconds": round(time.time() - t_start, 1),
               "finish_reasons": dict(Counter(str(r.get("finish_reason")) for r in okr)),
               "empty_answers": sum(not str(r.get("answer", "")).strip() for r in okr),
               "insufficient_answers": sum(extract_answer(str(r.get("answer", ""))).strip().upper() == "INSUFFICIENT" for r in okr),
               "attempts_total": sum(int(r.get("attempts", 0)) for r in okr),
               "errors": [{"qid": r.get("qid"), "error": r.get("error")} for r in bad][:20]}
    # Accuracy proxy: exactly the same overlap functions as tools/eval_mh_accuracy.py
    if len(okr) == len(qids):
        v2_as = [{"qid": r["qid"], "answer": v2map[r["qid"]].get("answer", ""), "gold_answer": r["gold_answer"]} for r in okr]
        d1_as = [{"qid": r["qid"], "answer": r.get("answer", ""), "gold_answer": r["gold_answer"]} for r in okr]
        v2_acc = accuracy_block(v2_as, "answer"); d1_acc = accuracy_block(d1_as, "answer")
        def hitflags(recs, key, relaxed):
            return [overlap_hit(extract_answer(str(r.get(key, ""))), str(r["gold_answer"]), relaxed) for r in recs]
        hs0 = hitflags(v2_as, "answer", False); hs1 = hitflags(d1_as, "answer", False)
        hr0 = hitflags(v2_as, "answer", True); hr1 = hitflags(d1_as, "answer", True)
        summary["accuracy_proxy"] = {"note": "word-overlap proxy, NOT semantic Judge; same functions as eval_mh_accuracy.py",
                                       "v2_answer": v2_acc, "d1_answer": d1_acc,
                                       "strict_changed_gain": sum((not a) and b for a, b in zip(hs0, hs1)),
                                       "strict_changed_loss": sum(a and (not b) for a, b in zip(hs0, hs1)),
                                       "relaxed_changed_gain": sum((not a) and b for a, b in zip(hr0, hr1)),
                                       "relaxed_changed_loss": sum(a and (not b) for a, b in zip(hr0, hr1)),
                                       "by_type": {}}
        or_ = []
        for typ in sorted({r["question_type"] for r in okr}):
            a = [r for r in okr if r["question_type"] == typ]
            ra = [r for r in v2_as if v2map[r["qid"]]["question_type"] == typ]
            summary["accuracy_proxy"]["by_type"][typ] = {"n": len(a), "v2": accuracy_block(ra, "answer"), "d1": accuracy_block(a, "answer"), "answer_changed": sum(r.get("answer", "") != (v2map[r["qid"]].get("answer") or "") for r in a)}
        summary["answer_changed_vs_v2"] = sum((r.get("answer", "") != (v2map[r["qid"]].get("answer") or "")) for r in okr)
        summary["gold_answer_literal_in_answer_v2"] = sum(str(v2map[r["qid"]].get("gold_answer", "")).lower() in str(v2map[r["qid"]].get("answer", "")).lower() for r in okr)
        summary["gold_answer_literal_in_answer_d1"] = sum(str(r["gold_answer"]).lower() in str(r.get("answer", "")).lower() for r in okr)
    else:
        summary["accuracy_proxy"] = None
        summary["note"] = "incomplete run; no full 300 accuracy comparison"
    summary["config"] = {"model": args.model, "thinking": "disabled", "workers": args.workers, "answer_max_tokens": ANSWER_MAX_TOKENS,
                         "temperature": 0.0, "prompt": "ANSWER_SYSTEM + ANSWER_USER from src/mh_agent_loop.py",
                         "input_hashes": plan["input_sha256"], "capacity_guard": "stop when all-miss idle upper cost >= max-cost-cny"}
    Path(args.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY", json.dumps(summary, ensure_ascii=False)[:6000], flush=True)
    print("wrote", args.summary, flush=True)


if __name__ == "__main__":
    main()
