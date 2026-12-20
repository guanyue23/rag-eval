"""mh_eval_b1.py — B1 父子块：检索到的 top child 扩大成 parent (约 1800 字) 后再看覆盖.

不改变排名: 用的是 B0 的 predictions (vector/bm25/hybrid/rerank 的 top10 child)。
B1 的“返回单位”改为 child 所属的 parent:
  - 按 child 名次顺序, 取前 k 个 child 的 parent 去重后的 union
  - 看 union 文本中能覆盖多少 evidence facts
  - 记 expanded Hit@1/3/5, Coverage@5, AllGold@5, avg context chars
并与 B0 的 child-level 结果对照(同题、同排名)。

输出: out/mh_b1_results.json
用法: python src/mh_eval_b1.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"


def load_jsonl(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    chunks = load_jsonl(OUT / "mh_chunks.jsonl")
    parents = load_jsonl(OUT / "mh_parents.jsonl")
    qs = json.loads((ROOT / "data" / "multihop" / "questions.json").read_text(encoding="utf-8"))
    for i, q in enumerate(qs):
        q["qid"] = f"q{i:04d}"
    top = json.loads((OUT / "mh_b0_predictions.json").read_text(encoding="utf-8"))
    b0 = json.loads((OUT / "mh_b0_results.json").read_text(encoding="utf-8"))

    text_by_id = {c["id"]: c["text"] for c in chunks}
    parent_of = {c["id"]: c["parent_id"] for c in chunks}
    ptext = {p["id"]: p["text"] for p in parents}

    ans = [q for q in qs if q.get("question_type") != "null_query"]
    out = {"meta": {"n_answerable": len(ans), "n_chunks": len(chunks), "n_parents": len(parents)},
           "configs": {}}

    for cfg in ("vector", "bm25", "hybrid", "rerank"):
        h1 = h3 = h5 = 0
        mrr5 = 0.0
        cov5 = 0.0; allg5 = 0; ctx = 0
        for q in ans:
            ids = top[cfg][q["qid"]][:5]
            facts = [e["fact"] for e in q["evidence_list"]]

            # expanded ranking: first child rank whose PARENT text contains a fact
            hr = None
            for i, cid in enumerate(ids, 1):
                if any(f in ptext[parent_of[cid]] for f in facts):
                    hr = i; break
            if hr == 1: h1 += 1
            if hr is not None and hr <= 3: h3 += 1
            if hr is not None and hr <= 5: h5 += 1
            if hr: mrr5 += 1.0 / hr

            pids = list(dict.fromkeys(parent_of[c] for c in ids))
            ctxt = "\n".join(ptext[p] for p in pids)
            cov = sum(1 for f in facts if f in ctxt) / len(facts)
            cov5 += cov; allg5 += int(cov == 1.0); ctx += len(ctxt)

        n = len(ans)
        out["configs"][cfg] = {
            "expanded_hit@1": round(h1/n, 4), "expanded_hit@3": round(h3/n, 4),
            "expanded_hit@5": round(h5/n, 4), "expanded_mrr@5": round(mrr5/n, 4),
            "expanded_coverage@5": round(cov5/n, 4), "expanded_all_gold@5": round(allg5/n, 4),
            "avg_context_chars@5": round(ctx/n, 1),
            "b0_child": b0["configs"][cfg]["overall"],
        }

    # 对最好的配置再做逐题型对照
    best = max(("vector", "bm25", "hybrid", "rerank"), key=lambda c: b0["configs"][c]["overall"]["hit@5"])
    out["best_config"] = best
    out["note"] = "expanded_* 用 top-k child 的 parent 去重 union 计算; 与 B0 child-level 同排名"
    (OUT / "mh_b1_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    for cfg in ("vector", "bm25", "hybrid", "rerank"):
        v = out["configs"][cfg]
        b = v["b0_child"]
        print(f"{cfg:7s} B0 Hit@1/3/5={b['hit@1']:.4f}/{b['hit@3']:.4f}/{b['hit@5']:.4f} cov5={b['coverage@5']:.4f} allg5={b['all_gold@5']:.4f} chars={b['avg_context_chars@5']:.0f}")
        print(f"        B1 exp Hit@1/3/5={v['expanded_hit@1']:.4f}/{v['expanded_hit@3']:.4f}/{v['expanded_hit@5']:.4f} cov5={v['expanded_coverage@5']:.4f} allg5={v['expanded_all_gold@5']:.4f} chars={v['avg_context_chars@5']:.0f}")
    print("saved", OUT / "mh_b1_results.json")


if __name__ == "__main__":
    main()
