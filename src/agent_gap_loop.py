"""agent_gap_loop.py — 缺口驱动的多轮检索（dev 81 A/B）

流程（每题）：
  第 0 轮证据 = 单轮基线 top5 子块展开的父节（与 eval_hetero_135_parent_child 完全同一份）。
  循环：
    1) 缺口检查器（LLM）把问题拆成必须回答的要点，逐条判断当前证据是否有 [n] 原文支持；
    2) 没被支持的要点合成一条检索 query → HeteroAgentTools.search_kb(query, top_k=5)；
    3) 新命中的父节（按 doc_id+section 去重）追加进同一份 EvidenceStore；
    4) 再检查；done=true / 没有 query / 没有新证据 / 到 max_rounds 就停。
  最后用与单轮基线相同的生成 prompt（把编号范围 [1]–[5] 换成 [1]–[n]）基于全部证据作答。

保留前次 lazy-expansion（out/agent_lazy_dev*.jsonl）的所有输出，本脚本只写
out/agent_gap_dev*.jsonl / out/agent_gap_dev_summary.json，不覆盖任何旧结果。

用法：
  python src/agent_gap_loop.py --qid ha11 --debug   # 单题看逐轮 trace（会真调 API）
  python src/agent_gap_loop.py --limit 3            # 冒烟
  python src/agent_gap_loop.py                      # dev 81 全量（默认 max-rounds 2）
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import generate as G  # noqa: E402
from agent_tools import EvidenceStore, HeteroAgentTools  # noqa: E402

OUT = ROOT / "out"
PCDATA = OUT / "eval_hetero_135_parent_child.json"
DATASET = OUT / "hetero_135_parent_dataset.jsonl"
DEFAULT_OUT = OUT / "agent_gap_dev.jsonl"
DEFAULT_SUMMARY = OUT / "agent_gap_dev_summary.json"
FENCE = chr(96) * 3

GAP_SYSTEM = (
    "你是检索型问答系统的证据缺口检查器。你的任务只做判断和出一个检索词，不写答案。\n"
    "1. 把用户问题拆成回答它能完全弄懂所必需的 1–4 个要点（每条一句短问句）。\n"
    "2. 逐条判断：只凭下面【当前证据】的原文，能不能直接回答这个要点？\n"
    "   - 能引用到支持它的原文（写 [n]）才算 covered=true，evidence 填那条证据的编号。\n"
    "   - 证据里没写、只是看起来相关、要靠记忆/常识补的，一律 covered=false，evidence=[]。\n"
    "3. 只要存在 covered=false：done=false，把这些缺失要点合并成一条检索 query。\n"
    "   query 要简短（≤60 字），使用文档里可能出现的原词或术语（中文/英文都可）；\n"
    "   只描述缺失的部分，不要重复已经被覆盖的内容。\n"
    "4. 全部要点 covered=true 时：done=true，query 为空字符串，missing 为空数组。\n"
    "只输出一个合法 JSON 对象（不要代码块、不要解释），格式：\n"
    '{"parts":[{"ask":"要点","covered":false,"evidence":[]}],"missing":["缺失要点"],"done":false,"query":"检索 query"}\n'
    "检查要点覆盖时请优先看问题的具体限定：问了几件事、问哪两个参数、哪些型号、什么前提下。\n"
)

GAP_USER = "问题：{question}\n\n当前证据（编号 [1]–[{n}]）：\n{context}"

ANSWER_MAX_TOKENS = 600


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def chat(client, model: str, messages: list[dict], max_tokens: int, json_mode: bool = False):
    """一次 chat.completions 调用，返回 (text, usage, latency_ms)。"""
    kwargs = dict(model=model, messages=messages, temperature=0.0, max_tokens=max_tokens)
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    t0 = time.perf_counter()
    try:
        resp = client.chat.completions.create(**kwargs)
    except Exception as exc:  # JSON mode 在某些网关下可能不支持：退回普通模式再试一次
        if json_mode:
            print("  [warn] JSON mode 调用失败，回退普通模式:", repr(exc)[:200])
            kwargs.pop("response_format", None)
            resp = client.chat.completions.create(**kwargs)
        else:
            raise
    latency_ms = int((time.perf_counter() - t0) * 1000)
    text = (resp.choices[0].message.content or "").strip()
    usage = resp.usage
    return text, {"in": int(getattr(usage, "prompt_tokens", 0) or 0),
                  "out": int(getattr(usage, "completion_tokens", 0) or 0)}, latency_ms


def parse_gap_payload(text: str) -> dict | None:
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
        obj = json.loads(s[i:j + 1])
    except Exception:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("parts"), list):
        return None
    parts = []
    for p in obj.get("parts", []):
        if isinstance(p, dict):
            parts.append({"ask": str(p.get("ask") or ""), "covered": bool(p.get("covered")),
                          "evidence": [int(x) for x in (p.get("evidence") or []) if str(x).isdigit()]})
    missing = [str(x) for x in (obj.get("missing") or []) if str(x).strip()]
    # 一致性：只要还有未覆盖 part，就绝不允许 done=true
    if any(not p["covered"] for p in parts):
        done = False
    else:
        done = bool(obj.get("done", True))
    query = str(obj.get("query") or "").strip()
    return {"parts": parts, "missing": missing, "done": done, "query": query}


def gap_check(client, model: str, question: str, context: str, n: int, max_tokens: int = 400):
    messages = [{"role": "system", "content": GAP_SYSTEM},
                {"role": "user", "content": GAP_USER.format(question=question, n=n, context=context)}]
    text, usage, lat = chat(client, model, messages, max_tokens, json_mode=True)
    payload = parse_gap_payload(text)
    return payload, usage, lat, text


def answer_with_evidence(client, model: str, question: str, context: str, n: int, max_tokens: int = ANSWER_MAX_TOKENS):
    """与单轮基线同一段生成 prompt，只把 [1]–[5] / 1–5 的编号上限改成 n。"""
    sys_prompt = G.SYSTEM_PROMPT.replace("[1]–[5]", f"[1]–[{n}]").replace("1–5", f"1–{n}")
    messages = [{"role": "system", "content": sys_prompt},
                {"role": "user", "content": G.USER_TEMPLATE.format(context=context, question=question)}]
    text, usage, lat = chat(client, model, messages, max_tokens, json_mode=False)
    return text, usage, lat


def initial_evidence(row: dict, pc_row: dict) -> EvidenceStore:
    ev = EvidenceStore()
    pss = pc_row["parent_sections"]
    ctxs = row["contexts"]
    if len(pss) != len(ctxs):
        raise ValueError(f"{row['qid']}: parent_sections/contexts 长度不一致")
    for ps, ctx in zip(pss, ctxs):
        ev.add({"doc_id": ps["doc_id"], "section": ps["section"], "chunk_ids": ps.get("chunk_ids", []),
                "char_count": ps.get("chars", len(ctx)), "text": ctx, "hit_chunk_ids": []})
    return ev


def evidence_ids(ev: EvidenceStore) -> set[str]:
    return {str(c) for it in ev.items for c in it.get("chunk_ids", [])}


def score_evidence(gold_chunks: list[str], ev: EvidenceStore) -> dict:
    ids = evidence_ids(ev)
    hits = sorted(set(gold_chunks) & ids)
    return {"coverage": round(len(hits) / max(1, len(gold_chunks)), 4),
            "all_gold": len(hits) == len(set(gold_chunks)), "gold_hit_ids": hits}


def run_one(client, tools, model: str, q: dict, pc_row: dict, max_rounds: int, max_new_chars: int, debug: bool = False) -> dict:
    ev = initial_evidence(q, pc_row)
    init_stats = score_evidence(q["gold_chunks"], ev)
    seen = {(it["doc_id"], it["section"]) for it in ev.items}
    trace = []
    usage_total = {"gap_in": 0, "gap_out": 0, "answer_in": 0, "answer_out": 0}
    lat_total = 0
    queries = []
    stop_reason = "max_rounds"
    n_gap_calls = 0

    for rnd in range(max_rounds + 1):
        payload, u, lat, raw = gap_check(client, model, q["question"], ev.format_context(), len(ev.items))
        n_gap_calls += 1
        usage_total["gap_in"] += u["in"]
        usage_total["gap_out"] += u["out"]
        lat_total += lat
        if payload is None:
            trace.append({"round": rnd, "error": "unparsed_gap_json", "raw": raw[:800], "latency_ms": lat,
                          "usage": u})
            stop_reason = "gap_parse_error"
            break
        missing = [p["ask"] for p in payload["parts"] if not p["covered"]]
        entry = {"round": rnd, "done": payload["done"], "parts": payload["parts"], "missing": missing,
                 "query": payload["query"], "latency_ms": lat, "usage": u}
        if payload["done"]:
            trace.append(entry)
            stop_reason = "done"
            break
        if not payload["query"]:
            trace.append(entry)
            stop_reason = "no_query"
            break
        if rnd == max_rounds:
            trace.append(entry)
            stop_reason = "max_rounds"
            break
        # 重新检索
        parents = tools.search_kb(payload["query"], top_k=5)
        added = []
        added_chars = 0
        for p in parents:
            key = (str(p["doc_id"]), str(p["section"]))
            if key in seen:
                continue
            if sum(int(x.get("char_count") or 0) for x in ev.items) + added_chars + int(p.get("char_count") or 0) > max_new_chars:
                continue
            seen.add(key)
            num = ev.add(p)
            added.append({"num": num, "doc_id": key[0], "section": key[1],
                          "chunks": len(p.get("chunk_ids", [])), "chars": int(p.get("char_count") or 0)})
            added_chars += int(p.get("char_count") or 0)
        entry["n_search_parents"] = len(parents)
        entry["added"] = added
        trace.append(entry)
        if added:
            queries.append(payload["query"])
        if not added:
            stop_reason = "no_new_evidence"
            break
        if debug:
            print(f"  round {rnd}: missing={missing} -> query={payload['query']!r}")
            for a in added:
                print(f"    +[{a['num']}] {a['doc_id']} / {a['section'][:90]} ({a['chars']} chars)")

    ctx = ev.format_context()
    try:
        ans, ua, lat_a = answer_with_evidence(client, model, q["question"], ctx, len(ev.items))
    except Exception as exc:
        ans, ua, lat_a = "", {"in": 0, "out": 0}, 0
        print("  [error] answer call", repr(exc)[:300])
    usage_total["answer_in"] = ua["in"]
    usage_total["answer_out"] = ua["out"]
    lat_total += lat_a
    citations, refused, no_citation = G.parse_answer(ans, len(ev.items))
    fin_stats = score_evidence(q["gold_chunks"], ev)

    rec = {
        "qid": q["qid"], "split": q.get("split"), "type": q.get("type"), "doc_type": q.get("doc_type"),
        "question": q["question"], "gold_chunks": q["gold_chunks"],
        "initial_coverage": init_stats["coverage"], "initial_all_gold": init_stats["all_gold"],
        "final_coverage": fin_stats["coverage"], "all_gold": fin_stats["all_gold"],
        "gold_hit_ids": fin_stats["gold_hit_ids"],
        "answer": ans, "citations": citations, "refused": refused, "no_citation": no_citation,
        "n_evidence_initial": len(pc_row["parent_sections"]), "n_evidence_final": len(ev.items),
        "n_gap_calls": n_gap_calls, "queries": queries, "stop_reason": stop_reason,
        "usage": usage_total, "latency_ms": lat_total, "answer_latency_ms": lat_a,
        "trace": trace,
    }
    return rec


def summarize(records: list[dict], pc_by_qid: dict) -> dict:
    n = len(records)
    if not n:
        return {"n": 0}
    def mean(xs):
        return round(sum(xs) / len(xs), 4) if xs else 0.0
    base_cov = mean([pc_by_qid[r["qid"]]["expanded_coverage"] for r in records])
    base_all = mean([1.0 if pc_by_qid[r["qid"]]["all_gold_expanded"] else 0.0 for r in records])
    return {
        "n": n,
        "baseline_coverage": base_cov, "final_coverage": mean([r["final_coverage"] for r in records]),
        "baseline_all_gold": base_all, "final_all_gold": mean([1.0 if r["all_gold"] else 0.0 for r in records]),
        "avg_n_gap_calls": mean([r["n_gap_calls"] for r in records]),
        "avg_queries": mean([len(r["queries"]) for r in records]),
        "n_changed": sum(1 for r in records if r["n_evidence_final"] > r["n_evidence_initial"]),
        "avg_evidence_initial": mean([r["n_evidence_initial"] for r in records]),
        "avg_evidence_final": mean([r["n_evidence_final"] for r in records]),
        "avg_usage": {k: round(sum(r["usage"][k] for r in records) / n, 1) for k in
                      ["gap_in", "gap_out", "answer_in", "answer_out"]},
        "avg_latency_ms": round(sum(r["latency_ms"] for r in records) / n, 1),
        "stop_reasons": {s: sum(1 for r in records if r["stop_reason"] == s) for s in
                         sorted({r["stop_reason"] for r in records})},
        "gained": [r["qid"] for r in records if r["all_gold"] and not r["initial_all_gold"]],
        "lost": [r["qid"] for r in records if (not r["all_gold"]) and r["initial_all_gold"]],
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--qid", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-rounds", type=int, default=2)
    ap.add_argument("--max-new-chars", type=int, default=40000,
                    help="加入新父节前的总字符预算（含原始 top5 证据）")
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--summary", default=str(DEFAULT_SUMMARY))
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    dataset = load_jsonl(DATASET)
    pc = json.loads(PCDATA.read_text(encoding="utf-8"))
    pc_by_qid = {r["qid"]: r for r in pc["results"]}
    dev = [r for r in dataset if r.get("split") == "dev"]
    if args.qid:
        dev = [r for r in dev if r["qid"] == args.qid]
    if args.limit is not None:
        dev = dev[:args.limit]
    if not dev:
        raise SystemExit("没有选中任何 dev 题")

    client = G.build_client()
    tools = HeteroAgentTools(device=args.device)
    print(f"loaded tools, {tools.load_seconds}s; n={len(dev)}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with out.open("w", encoding="utf-8") as fh:
        for i, q in enumerate(dev, 1):
            rec = run_one(client, tools, args.model, q, pc_by_qid[q["qid"]],
                          args.max_rounds, args.max_new_chars, args.debug)
            records.append(rec)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[{i}/{len(dev)}] {rec['qid']} cov {rec['initial_coverage']}->{rec['final_coverage']} "
                  f"allgold {rec['initial_all_gold']}->{rec['all_gold']} q={len(rec['queries'])} "
                  f"{rec['stop_reason']} tokens {rec['usage']['gap_in'] + rec['usage']['answer_in']} "
                  f"{rec['latency_ms']}ms", flush=True)

    summary = summarize(records, pc_by_qid)
    Path(args.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
