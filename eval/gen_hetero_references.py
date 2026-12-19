"""从 gold chunks 生成异构 135 题的参考答案(reference)，供 RAGAS 的 context_precision/context_recall 使用。

注意：reference 是 silver 标注（LLM 依据 gold 片段写成），不是人工标注。
输出: out/hetero_135_references.jsonl
用法: .venv\Scripts\python.exe eval\gen_hetero_references.py --limit 3
"""
from __future__ import annotations
import argparse, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "out" / "hetero_chunks.jsonl"
QS = ROOT / "eval" / "questions_hetero_135.jsonl"
OUT = ROOT / "out" / "hetero_135_references.jsonl"

SYS = ("你在为一份 RAG 评测集写参考答案(reference)。只依据给定的 gold 片段（原文摘录）。"
       "要求：1) 只使用 gold 片段里的信息，不引入外部知识；2) 中文，直接给答案，≤120 字；"
       "3) 不要写“根据资料”“根据原文”，不要写引用编号；4) 如果问题含错误前提，先明确纠正再回答；"
       "5) 如果 gold 片段不足以回答，就直说资料不足以回答，不能猜。只输出答案本身。")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    chunks = {json.loads(l)["id"]: json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines() if l.strip()}
    qs = [json.loads(l) for l in QS.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        qs = qs[: args.limit]
    done = set()
    if Path(args.out).exists():
        done = {json.loads(l)["qid"] for l in Path(args.out).read_text(encoding="utf-8").splitlines() if l.strip()}
    qs = [q for q in qs if q["qid"] not in done]
    print("to do", len(qs), "already", len(done), flush=True)

    def build(q):
        texts = [chunks[cid]["text"].strip() for cid in q["gold_chunks"]]
        return "问题：" + q["question"] + "\n\nGold 片段：\n" + "\n\n".join(texts)

    if args.dry_run:
        print(SYS); print(build(qs[0])[:1500]); return

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    from openai import OpenAI
    client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY", ""), base_url="https://api.deepseek.com", timeout=300)

    def one(q):
        last = None
        for a in range(3):
            try:
                r = client.chat.completions.create(model=args.model, temperature=0.0, max_tokens=300,
                    messages=[{"role": "system", "content": SYS}, {"role": "user", "content": build(q)}])
                txt = (r.choices[0].message.content or "").strip()
                return {"qid": q["qid"], "type": q["type"], "split": q.get("split"), "doc_type": q.get("doc_type"),
                        "reference": txt, "chars": len(txt),
                        "usage": {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}}
            except Exception as e:
                last = repr(e); time.sleep(3 * (a + 1))
        return {"qid": q["qid"], "reference": None, "error": last}

    lock = threading.Lock(); t0 = time.time(); out_path = Path(args.out)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(one, q): q for q in qs}
        for i, f in enumerate(as_completed(futs), 1):
            rec = f.result()
            with lock:
                with out_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(qs)}] {rec['qid']} {rec.get('chars')}ch {rec.get('reference','')[:80]!r} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
