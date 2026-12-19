"""用 top5 子块 -> 父节 的上下文构建生成/评测数据集（异构 135）。

输入: out/eval_hetero_135_parent_child.json  (top5 子块、parent_sections)
       out/hetero_chunks.jsonl               (chunk 文本)
       eval/questions_hetero_135.jsonl       (split 等字段)
输出: out/hetero_135_parent_dataset.jsonl   (每题: 问题、父节上下文、contexts)
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PC = ROOT / "out" / "eval_hetero_135_parent_child.json"
CHUNKS = ROOT / "out" / "hetero_chunks.jsonl"
QUESTIONS = ROOT / "eval" / "questions_hetero_135.jsonl"
OUT = ROOT / "out" / "hetero_135_parent_dataset.jsonl"

def main():
    pc = json.loads(PC.read_text(encoding="utf-8"))
    chunks = {json.loads(l)["id"]: json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines() if l.strip()}
    qs = {json.loads(l)["qid"]: json.loads(l) for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if l.strip()}
    rows = []
    for r in pc["results"]:
        q = qs[r["qid"]]
        contexts = []  # 每个父节一个条目（按 parent_sections 顺序 = 第一次被 top5 命中的顺序）
        for ps in r["parent_sections"]:
            texts = [chunks[cid]["text"].strip() for cid in ps["chunk_ids"]]
            contexts.append("\n\n".join(texts))
        rows.append({
            "qid": r["qid"], "split": q.get("split"), "type": r["type"], "doc_type": r["doc_type"],
            "question": r["question"], "gold_chunks": r["gold_chunks"], "top5": r["top5"],
            "parent_sections": [{"doc_id": p["doc_id"], "section": p["section"], "chars": p["chars"], "chunks": p["chunks"]} for p in r["parent_sections"]],
            "contexts": contexts, "n_parents": len(contexts), "context_chars": sum(len(c) for c in contexts),
        })
    OUT.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")
    print("wrote", OUT, "n=", len(rows))
    import statistics as st
    cs = sorted(x["context_chars"] for x in rows)
    print("context chars: min", cs[0], "median", st.median(cs), "avg", round(sum(cs)/len(cs)), "max", cs[-1])
    print("n_parents: avg", round(sum(x["n_parents"] for x in rows)/len(rows),2), "max", max(x["n_parents"] for x in rows))
    print("sample parent:", rows[0]["parent_sections"][:2])
    print("sample context head:", rows[0]["contexts"][0][:200].replace("\n"," | "))

if __name__ == "__main__":
    main()
