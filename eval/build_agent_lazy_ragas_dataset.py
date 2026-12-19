"""把 agent_lazy.py 的 dev 结果拼成 RAGAS 输入（user_input/response/retrieved_contexts/reference）。

context 的口径 = 模型最终看到的证据块：初始 top5 子块 + 展开的父节块（去重，按出现顺序）。
用法: python eval/build_agent_lazy_ragas_dataset.py
输出: eval/ragas_dataset_agent_lazy_dev.jsonl
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENT = ROOT / "out" / "agent_lazy_dev.jsonl"
DS = ROOT / "out" / "hetero_135_parent_dataset.jsonl"
CHUNKS = ROOT / "out" / "hetero_chunks.jsonl"
REFS = ROOT / "out" / "hetero_135_references.jsonl"
OUT = ROOT / "eval" / "ragas_dataset_agent_lazy_dev.jsonl"

agent = {json.loads(l)["qid"]: json.loads(l) for l in AGENT.read_text(encoding="utf-8").splitlines() if l.strip()}
rows = [json.loads(l) for l in DS.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l).get("split") == "dev"]
chunks = {str(json.loads(l)["id"]): json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines() if l.strip()}
refs = {json.loads(l)["qid"]: json.loads(l) for l in REFS.read_text(encoding="utf-8").splitlines() if l.strip()}

out = []
for r in rows:
    a = agent[r["qid"]]
    ids = [str(x) for x in r["top5"]]
    for e in a.get("expanded") or []:
        for cid in e["chunk_ids"]:
            if cid not in ids:
                ids.append(cid)
    ctx = [str(chunks[i].get("text") or "") for i in ids]
    out.append({
        "qid": r["qid"], "split": r.get("split"), "type": r.get("type"), "doc_type": r.get("doc_type"),
        "user_input": r["question"], "response": a.get("answer") or "",
        "retrieved_contexts": ctx,
        "reference": (refs.get(r["qid"]) or {}).get("reference", ""),
        "citations": a.get("citations") or [], "expanded_nums": a.get("expanded_nums") or [],
        "rounds": a.get("rounds"), "total_in": a.get("total_in"), "total_out": a.get("total_out"),
    })
OUT.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
print("wrote", OUT, len(out), "rows; avg contexts", round(sum(len(x["retrieved_contexts"]) for x in out) / len(out), 2))
