"""Agent v1 step 3: lazy expansion (先给 top5 子块，证据不足再申请父节全文).

实验问题：在质量不掉的前提下，把「每轮平均输入 token」降下来。
对照 = 单轮把 top5 子块展开的全部父节一次性给模型（out/hetero_135_parent_answers.jsonl）。

流程（每题）：
  第 1 轮：system(同 baseline 规则) + 问题 + 5 个子块全文(编号 [1]-[5])
           模型可选：直接回答，或调用 expand_section(nums=[...])
  若有工具调用：把对应 (doc_id, section) 的父节全文作为 [6]... 追加，再调一次模型（不再给 tools）
输出：out/agent_lazy_dev.jsonl（逐题，含 token 用量、轮数、展开小节、最终证据覆盖）

用法：
  python src/agent_lazy.py --split dev --limit 1 --qid ha01   # 冒烟
  python src/agent_lazy.py --split dev --workers 4            # dev 81
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import generate as G  # noqa: E402

DATASET = ROOT / "out" / "hetero_135_parent_dataset.jsonl"
CHUNKS = ROOT / "out" / "hetero_chunks.jsonl"
OUT = ROOT / "out" / "agent_lazy_dev.jsonl"
CITE_RE = re.compile(r"\[(\d+)\]")
MAX_TOKENS = 600
MAX_EXPAND_ACTIONS = 1  # 只允许申请一次

TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "expand_section",
        "description": (
            "把指定片段编号所属的完整小节（父节）全文加入上下文。"
            "只在当前 5 个片段不足以回答问题（证据缺失、过于零碎、上下文被截断）时调用；"
            "如果片段已经足够，不要调用，直接回答。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "nums": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 1, "maximum": 5},
                    "description": "要展开的片段编号，来自用户消息里的 [1]-[5]，可以传多个",
                }
            },
            "required": ["nums"],
        },
    },
}

EXTRA_RULE = (
    "\n9. 现在给你的只是 5 个检索片段，它们可能只是某个小节的一部分。先判断："
    "这 5 个片段是否足以完整、有依据地回答这个问题？\n"
    "- 如果不确定，或者你准备输出「资料中未提及」，不要直接拒答——先调用 expand_section，"
    "以 nums 传入最相关的片段编号（可传多个）。\n"
    "- 如果问题问「某个小节讲了什么」「有哪些」「有哪几种」这类需要完整要点的内容，"
    "而 5 个片段看起来只是该小节的一部分，也先展开。\n"
    "- 只有当你确信能完全依据这 5 个片段回答时，直接作答。\n"
    "10. 展开后会给出该片段所属的完整小节，再按前述规则作答。最多申请展开一次。"
)


def load_key() -> str:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    return os.getenv("DEEPSEEK_API_KEY", "").strip()


def load_chunks() -> tuple[dict[str, dict], dict[tuple[str, str], list[dict]]]:
    by_id: dict[str, dict] = {}
    groups: dict[tuple[str, str], list[dict]] = {}
    for line in CHUNKS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        c = json.loads(line)
        by_id[str(c["id"])] = c
        key = (str(c["doc_id"]), str(c["section"]))
        groups.setdefault(key, []).append(c)
    for g in groups.values():
        g.sort(key=lambda x: int(x.get("chunk_index") or 0))
    return by_id, groups


def build_round1(row: dict, by_id: dict[str, dict]) -> tuple[str, str, list[str]]:
    """返回 (system, user, 5 个子块 id)。"""
    top5 = [str(x) for x in row["top5"]][:5]
    blocks = []
    for i, cid in enumerate(top5, 1):
        c = by_id[cid]
        blocks.append(f"[{i}] （{c['section']}）\n{c['text']}")
    n = len(blocks)
    sysp = G.SYSTEM_PROMPT.replace("[1]–[5]", f"[1]–[{n}]").replace("1–5", f"1–{n}").replace("1-5", f"1-{n}")
    sysp += EXTRA_RULE
    user = "资料（检索片段）：\n" + "\n\n".join(blocks) + f"\n\n问题：{row['question']}"
    return sysp, user, top5


def _tool_payloads(resp_msg) -> list[dict]:
    out = []
    for tc in (getattr(resp_msg, "tool_calls", None) or []):
        try:
            args = json.loads(tc.function.arguments or "{}")
        except Exception:
            args = {"_bad_json": getattr(tc.function, "arguments", "")}
        out.append({"id": tc.id, "name": tc.function.name, "arguments": args})
    return out


def _as_assistant_msg(msg) -> dict:
    """把 SDK message 转成可回填的普通 dict（仅保留 text + tool_calls）。"""
    return {
        "role": "assistant",
        "content": msg.content or "",
        "tool_calls": [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in (getattr(msg, "tool_calls", None) or [])
        ],
    }


def run_one(client, row: dict, by_id: dict[str, dict], groups: dict[tuple[str, str], list[dict]], model: str) -> dict:
    qid = row["qid"]
    t_all = time.perf_counter()
    sysp, user, top5 = build_round1(row, by_id)
    messages = [{"role": "system", "content": sysp}, {"role": "user", "content": user}]

    usages: list[dict] = []
    expanded: list[dict] = []
    expanded_nums: list[int] = []
    rounds = 0
    final = ""
    error = None
    seen_sections: set[tuple[str, str]] = set()

    try:
        # ---- 第 1 轮：只看 5 个子块，可回答 or 申请展开 ----
        resp = client.chat.completions.create(
            model=model, messages=messages, tools=[TOOL_SPEC],
            temperature=0.0, max_tokens=MAX_TOKENS,
        )
        rounds += 1
        usages.append({"in": getattr(resp.usage, "prompt_tokens", 0), "out": getattr(resp.usage, "completion_tokens", 0)})
        msg = resp.choices[0].message
        calls = _tool_payloads(msg)

        if calls:
            # 记录 assistant 的工具调用 → 回填 tool 结果
            messages.append(_as_assistant_msg(msg))
            got_parents = 0
            for tc in calls:
                args = tc.get("arguments") or {}
                nums = args.get("nums") if isinstance(args, dict) else None
                if tc["name"] != "expand_section" or not isinstance(nums, list):
                    messages.append({"role": "tool", "tool_call_id": tc["id"],
                                     "content": "错误：只能调用 expand_section，参数 nums 必须是 1–5 的整数数组。"})
                    continue
                parts = []
                for raw_n in nums[:5]:
                    try:
                        n = int(raw_n)
                    except Exception:
                        continue
                    if not 1 <= n <= len(top5) or n in expanded_nums:
                        continue
                    c = by_id[top5[n - 1]]
                    key = (str(c["doc_id"]), str(c["section"]))
                    kids = groups.get(key, [c])
                    ptext = "\n\n".join(str(k.get("text") or "") for k in kids)
                    if key in seen_sections:
                        continue
                    seen_sections.add(key)
                    expanded_nums.append(n)
                    expanded.append({
                        "num": n, "doc_id": key[0], "section": key[1],
                        "chunk_ids": [str(k["id"]) for k in kids], "char_count": len(ptext),
                    })
                    got_parents += 1
                    parts.append(f"[{len(top5) + len(expanded)}] （{key[1]}）\n{ptext}")
                if parts:
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": "\n\n".join(parts)})
                else:
                    messages.append({"role": "tool", "tool_call_id": tc["id"],
                                     "content": "没有可展开的片段（编号无效或已展开过）。请根据已有资料直接回答。"})
            if not expanded:
                final = (msg.content or "").strip()
            else:
                # ---- 第 2 轮：给展开后的完整小节，不再允许工具 ----
                messages.append({"role": "user", "content": "以上是展开后的完整小节。请直接回答上面的问题，不要再调用工具。"})
                resp2 = client.chat.completions.create(model=model, messages=messages, temperature=0.0, max_tokens=MAX_TOKENS)
                rounds += 1
                usages.append({"in": getattr(resp2.usage, "prompt_tokens", 0), "out": getattr(resp2.usage, "completion_tokens", 0)})
                final = (resp2.choices[0].message.content or "").strip()
        else:
            final = (msg.content or "").strip()
    except Exception as e:  # noqa
        error = f"{type(e).__name__}: {e}"

    total_in = sum(u["in"] for u in usages)
    total_out = sum(u["out"] for u in usages)
    cites = sorted({int(x) for x in CITE_RE.findall(final) if 1 <= int(x) <= len(top5) + len(expanded)})
    # final evidence = 5 initial child chunks + expanded parent chunks
    evidence_chunks = set(top5)
    for ex in expanded:
        evidence_chunks.update(ex["chunk_ids"])
    gold = set(str(x) for x in row.get("gold_chunks") or [])
    hit = len(gold & evidence_chunks)
    return {
        "qid": qid, "split": row.get("split"), "doc_type": row.get("doc_type"), "type": row.get("type"),
        "question": row.get("question"), "answer": final or None, "error": error,
        "rounds": rounds, "expanded_nums": expanded_nums, "expanded": expanded,
        "citations": cites, "refused": G.REFUSAL_TEXT in final if final else False,
        "no_citation": (not cites) and (G.REFUSAL_TEXT not in (final or "")),
        "total_in": total_in, "total_out": total_out, "usages": usages,
        "initial_chars": sum(len(by_id[i]["text"]) for i in top5),
        "final_context_chars": sum(len(by_id[i]["text"]) for i in top5) + sum(e["char_count"] for e in expanded),
        "gold_total": len(gold), "gold_hit": hit, "coverage": (hit / len(gold)) if gold else None,
        "all_gold": (hit == len(gold)) if gold else None,
        "latency_ms": int((time.perf_counter() - t_all) * 1000),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--qid", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    rows = [json.loads(l) for l in DATASET.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.split != "all":
        rows = [r for r in rows if r.get("split") == args.split]
    if args.qid:
        rows = [r for r in rows if r["qid"] == args.qid]
    if args.limit:
        rows = rows[: args.limit]

    by_id, groups = load_chunks()
    out = Path(args.out)
    if args.dry_run:
        r = rows[0]
        sysp, user, top5 = build_round1(r, by_id)
        print("qid", r["qid"], "top5", top5)
        print("SYSTEM len", len(sysp), "USER len", len(user), "child chars", sum(len(by_id[i]["text"]) for i in top5))
        print(user[:800]); print("..."); print(sysp[-500:])
        return

    done = set()
    if out.exists():
        for l in out.read_text(encoding="utf-8").splitlines():
            if l.strip():
                try: done.add(json.loads(l)["qid"])
                except Exception: pass
    todo = [r for r in rows if r["qid"] not in done]
    print(f"todo {len(todo)} / {len(rows)} (already {len(done)})", flush=True)

    from openai import OpenAI
    client = OpenAI(api_key=load_key(), base_url=G.API_BASE_URL, timeout=300)
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_one, client, r, by_id, groups, args.model): r for r in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            with lock:
                with out.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(todo)}] {rec['qid']} rounds={rec['rounds']} expand={rec['expanded_nums']} "
                  f"in={rec['total_in']} out={rec['total_out']} cov={rec['coverage']} err={rec.get('error')}", flush=True)


if __name__ == "__main__":
    main()
