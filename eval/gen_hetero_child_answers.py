"""直接给 top5 子块（不展开父节）的生成侧对照。

读取 out/hetero_135_parent_dataset.jsonl 的 top5（子块 id 与顺序）
读取 out/hetero_chunks.jsonl 取被命中子块的 360 字正文
输出 out/hetero_135_child_answers.jsonl

用法（minimind 环境）：
  python eval/gen_hetero_child_answers.py --limit 3
  python eval/gen_hetero_child_answers.py
"""
from __future__ import annotations
import argparse, json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import generate as G  # noqa: E402

DATA = ROOT / "out" / "hetero_135_parent_dataset.jsonl"
CHUNKS = ROOT / "out" / "hetero_chunks.jsonl"
OUT = ROOT / "out" / "hetero_135_child_answers.jsonl"
CITE_RE = re.compile(r"\[(\d+)\]")


def load_key():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    return os.getenv("DEEPSEEK_API_KEY", "").strip()


def load_chunks():
    out = {}
    for l in CHUNKS.read_text(encoding="utf-8").splitlines():
        if l.strip():
            c = json.loads(l)
            out[str(c["id"])] = c
    return out


def make_prompts(row, chunks):
    blocks = []
    cnt = 0
    for cid in row["top5"]:
        c = chunks[str(cid)]
        cnt += 1
        blocks.append(f"[{cnt}] （{c.get('section') or ''}）\n{c.get('text') or ''}")
    n = cnt
    context = "\n\n".join(blocks)
    sysp = G.SYSTEM_PROMPT.replace("[1]–[5]", f"[1]–[{n}]").replace("1–5", f"1–{n}")
    user = G.USER_TEMPLATE.format(context=context, question=row["question"])
    return sysp, user, context


def run_one(client, row, chunks, model, max_tokens):
    sysp, user, context = make_prompts(row, chunks)
    last = None
    for attempt in range(3):
        try:
            t0 = time.perf_counter()
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": sysp}, {"role": "user", "content": user}],
                temperature=0.0, max_tokens=max_tokens,
            )
            dt = int((time.perf_counter() - t0) * 1000)
            ans = (resp.choices[0].message.content or "").strip()
            cites = sorted({int(x) for x in CITE_RE.findall(ans) if 1 <= int(x) <= len(row["top5"])})
            top = {str(x) for x in row["top5"]}
            gold = [str(x) for x in row["gold_chunks"]]
            hit = [x for x in gold if x in top]
            return {
                "qid": row["qid"], "split": row["split"], "doc_type": row["doc_type"], "type": row["type"],
                "question": row["question"], "answer": ans,
                "citations": cites,
                "cited_sections": [chunks[str(row["top5"][c - 1])].get("section", "") for c in cites],
                "refused": G.REFUSAL_TEXT in ans,
                "no_citation": (not cites) and (G.REFUSAL_TEXT not in ans),
                "top5": row["top5"], "gold_chunks": row["gold_chunks"],
                "gold_coverage": round(len(hit) / max(1, len(gold)), 4),
                "all_gold": len(hit) == len(gold),
                "context_chars": len(context),
                "latency_ms": dt,
                "usage": {"in": int(getattr(resp.usage, "prompt_tokens", 0) or 0),
                          "out": int(getattr(resp.usage, "completion_tokens", 0) or 0)},
                "answer_chars": len(ans),
            }
        except Exception as e:  # noqa
            last = f"{type(e).__name__}: {e}"
            time.sleep(3 * (attempt + 1))
    return {"qid": row["qid"], "split": row["split"], "doc_type": row["doc_type"], "type": row["type"],
            "question": row["question"], "answer": None, "error": last}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--dev-only", action="store_true")
    args = ap.parse_args(argv)

    chunks = load_chunks()
    rows = [json.loads(l) for l in DATA.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.dev_only:
        rows = [r for r in rows if r.get("split") == "dev"]
    if args.limit:
        rows = rows[: args.limit]
    out_path = Path(args.out)
    done = set()
    if out_path.exists():
        for l in out_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                try: done.add(json.loads(l)["qid"])
                except Exception: pass
    rows = [r for r in rows if r["qid"] not in done]
    print(f"to do {len(rows)} (already {len(done)})", flush=True)
    if not rows:
        return

    from openai import OpenAI
    client = OpenAI(api_key=load_key(), base_url=G.API_BASE_URL, timeout=300)
    lock = threading.Lock(); t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_one, client, r, chunks, args.model, args.max_tokens): r for r in rows}
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            with lock:
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(rows)}] {rec['qid']} cit={rec.get('citations')} usage={rec.get('usage')} lat={rec.get('latency_ms')}", flush=True)
    print("done", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
