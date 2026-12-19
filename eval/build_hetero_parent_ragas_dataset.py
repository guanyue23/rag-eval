"""合并: hetero 135 的 top5 父节生成答案 + gold 参考答案 -> RAGAS 输入数据集。

输入: out/hetero_135_parent_dataset.jsonl
      out/hetero_135_parent_answers.jsonl
      out/hetero_135_references.jsonl
输出: eval/ragas_dataset_hetero_parent.jsonl
用法: .venv\Scripts\python.exe eval\build_hetero_parent_ragas_dataset.py
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval" / "ragas_dataset_hetero_parent.jsonl"

def rd(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]

def main():
    ds = rd(ROOT / "out" / "hetero_135_parent_dataset.jsonl")
    ans = {r["qid"]: r for r in rd(ROOT / "out" / "hetero_135_parent_answers.jsonl")}
    ref = {r["qid"]: r for r in rd(ROOT / "out" / "hetero_135_references.jsonl")}
    rows = []
    for d in ds:
        a = ans[d["qid"]]; rf = ref[d["qid"]]
        rows.append({
            "qid": d["qid"], "split": d["split"], "type": d["type"], "doc_type": d["doc_type"],
            "user_input": d["question"], "response": a.get("answer") or "",
            "retrieved_contexts": d["contexts"], "reference": rf.get("reference") or "",
            "citations": a.get("citations"), "n_parents": d["n_parents"], "context_chars": d["context_chars"],
        })
    OUT.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")
    print("wrote", OUT, len(rows))
    missing = [d["qid"] for d in ds if d["qid"] not in ans or not ans[d["qid"]].get("answer")]
    print("missing answers", missing)

if __name__ == "__main__":
    main()
