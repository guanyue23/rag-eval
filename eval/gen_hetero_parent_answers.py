"""异构 135 题的生成侧：top5 子块 -> 父节上下文 -> DeepSeek 作答。

读取: out/hetero_135_parent_dataset.jsonl
输出: out/hetero_135_parent_answers.jsonl (逐题一行)
用法: .venv\Scripts\python.exe eval\gen_hetero_parent_answers.py --limit 3   # 冒烟
       .venv\Scripts\python.exe eval\gen_hetero_parent_answers.py            # 全量
"""
from __future__ import annotations
import argparse, json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import generate as G  # noqa: E402

DATA = ROOT / "out" / "hetero_135_parent_dataset.jsonl"
OUT = ROOT / "out" / "hetero_135_parent_answers.jsonl"
CITE_RE = re.compile(r"\[(\d+)\]")


def load_key():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    return os.getenv("DEEPSEEK_API_KEY", "").strip()


def make_prompts(row):
    blocks = []
    for i, (ps, ctx) in enumerate(zip(row["parent_sections"], row["contexts"]), 1):
        blocks.append(f"[{i}] （{ps['section']}）\n{ctx}")
    context = "\n\n".join(blocks)
    n = len(blocks)
    sysp = G.SYSTEM_PROMPT.replace("[1]–[5]", f"[1]–[{n}]").replace("1–5", f"1–{n}").replace("1-5", f"1-{n}")
    user = G.USER_TEMPLATE.format(context=context, question=row["question"])
    return sysp, user


def run_one(client, row, model, max_tokens):
    sysp, user = make_prompts(row)
    last = None
    for attempt in range(3):
        try:
            t0 = time.perf_counter()
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": sysp}, {"role": "user", "content": user}],
                temperature=0.0,
                max_tokens=max_tokens,
            )
            dt = int((time.perf_counter() - t0) * 1000)
            ans = (resp.choices[0].message.content or "").strip()
            cites = sorted({int(x) for x in CITE_RE.findall(ans) if 1 <= int(x) <= row["n_parents"]})
            rec = {
                "qid": row["qid"], "split": row["split"], "doc_type": row["doc_type"], "type": row["type"],
                "question": row["question"], "answer": ans,
                "citations": cites,
                "cited_sections": [row["parent_sections"][c - 1]["section"] for c in cites],
                "refused": G.REFUSAL_TEXT in ans,
                "no_citation": (not cites) and (G.REFUSAL_TEXT not in ans),
                "n_parents": row["n_parents"], "context_chars": row["context_chars"],
                "parent_sections": [p["section"] for p in row["parent_sections"]],
                "latency_ms": dt,
                "usage": {"in": getattr(resp.usage, "prompt_tokens", None), "out": getattr(resp.usage, "completion_tokens", None)},
                "answer_chars": len(ans),
            }
            return rec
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
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    rows = [json.loads(l) for l in DATA.read_text(encoding="utf-8").splitlines() if l.strip()]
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
    if args.dry_run:
        r = rows[0]; sysp, user = make_prompts(r)
        print("SYSTEM len", len(sysp), "user len", len(user)); print(sysp[:600]); print(user[:500]); print("..."); return

    from openai import OpenAI
    client = OpenAI(api_key=load_key(), base_url=G.API_BASE_URL, timeout=300)
    lock = threading.Lock(); t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_one, client, r, args.model, args.max_tokens): r for r in rows}
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            with lock:
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(rows)}] {rec['qid']} {rec['type']} {len(rec.get('answer') or '')}ch cited={rec.get('citations')} lat={rec.get('latency_ms')} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
