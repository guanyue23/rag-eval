"""异构 135 题：把 top5 子块展开为所属父节，并报告“父节级”证据命中。

用法：
    python src/eval_hetero_parent_child.py
    python src/eval_hetero_parent_child.py --source out/eval_hetero_135_bge-m3.json --config hybrid_rerank

读：out/hetero_chunks.jsonl、out/eval_hetero_135_bge-m3.json 的 results.<config>
写：out/eval_hetero_135_parent_child.json

注意：chunk 级 Hit@k / MRR 是原检索结果，不变；新增的 section 级只回答
“top5 子块的父节里有没有 gold”，不能叫作 Hit@5。
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from parent_child import expand_to_parents, expanded_ids, index_parents, parent_key  # noqa: E402

OUT = ROOT / "out"
CHUNKS = OUT / "hetero_chunks.jsonl"
SOURCE = OUT / "eval_hetero_135_bge-m3.json"
OUT_PATH = OUT / "eval_hetero_135_parent_child.json"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    hr = [r["chunk_hit_rank"] for r in rows]
    hit = lambda k: round(sum(1 for x in hr if x is not None and x <= k) / n, 4)
    mrr = round(sum(1.0 / x for x in hr if x is not None) / n, 4)
    shr = [r.get("section_hit_rank") for r in rows]
    sh = lambda k: round(sum(1 for x in shr if x is not None and x <= k) / n, 4)
    chars = [r["context_chars"] for r in rows]
    return {
        "n": n,
        "chunk_hit@1": hit(1),
        "chunk_hit@3": hit(3),
        "chunk_hit@5": hit(5),
        "chunk_mrr@5": mrr,
        "section_hit@1": sh(1),
        "section_hit@3": sh(3),
        "section_hit@5": sh(5),
        "expanded_coverage@5": round(sum(r["expanded_coverage"] for r in rows) / n, 4),
        "all_gold_expanded@5": round(sum(1 for r in rows if r["all_gold_expanded"]) / n, 4),
        "avg_parent_sections": round(sum(r["parent_sections_count"] for r in rows) / n, 2),
        "avg_expanded_chunks": round(sum(r["expanded_chunks"] for r in rows) / n, 1),
        "avg_context_chars": round(sum(chars) / n, 0),
        "median_context_chars": round(statistics.median(chars), 0),
        "max_context_chars": max(chars),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(SOURCE))
    ap.add_argument("--config", default="hybrid_rerank")
    ap.add_argument("--out", default=str(OUT_PATH))
    args = ap.parse_args(argv)

    chunks = load_jsonl(CHUNKS)
    by_id = {str(c["id"]): c for c in chunks}
    parent_index = index_parents(chunks)
    payload = json.loads(Path(args.source).read_text(encoding="utf-8"))
    source_rows = payload["results"][args.config]

    rows = []
    for src in source_rows:
        top5 = [str(x) for x in src["top5"]]
        top_chunks = [by_id[x] for x in top5]
        parents = expand_to_parents(top_chunks, parent_index)
        exp = expanded_ids(parents)
        gold = {str(x) for x in src["gold_chunks"]}
        hit_n = len(gold & exp)
        acc: set[str] = set()
        section_hit_rank = None
        for i, cid in enumerate(top5):
            for k in parent_index[parent_key(by_id[cid])]:
                acc.add(str(k["id"]))
            if acc & gold:
                section_hit_rank = i + 1
                break
        rows.append({
            "qid": src["qid"],
            "doc_type": src["doc_type"],
            "type": src["type"],
            "question": src["question"],
            "gold_chunks": sorted(gold),
            "top5": top5,
            "chunk_hit_rank": src.get("hit_rank"),
            "section_hit_rank": section_hit_rank,
            "parent_sections": [
                {"doc_id": p["doc_id"], "section": p["section"],
                 "chunks": len(p["chunk_ids"]), "chars": p["char_count"],
                 "chunk_ids": p["chunk_ids"]}
                for p in parents
            ],
            "parent_sections_count": len(parents),
            "expanded_chunks": len(exp),
            "expanded_hit_count": hit_n,
            "section_hit": hit_n > 0,
            "expanded_coverage": round(hit_n / len(gold), 4) if gold else 0.0,
            "all_gold_expanded": gold <= exp,
            "context_chars": sum(p["char_count"] for p in parents),
        })

    out = {
        "meta": {
            "n": len(rows),
            "source": str(Path(args.source).name),
            "config": args.config,
            "method": "small-to-big: top5 child chunks -> (doc_id, section) parent sections, dedup",
            "note": "section_hit@5 是父节级证据覆盖率，不是 chunk 级 Hit@5",
        },
        "overall": summarize(rows),
        "by_doc_type": {dt: summarize([r for r in rows if r["doc_type"] == dt]) for dt in ("api", "faq", "report")},
        "by_type": {t: summarize([r for r in rows if r["type"] == t]) for t in sorted({r["type"] for r in rows})},
        "results": rows,
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["overall"], ensure_ascii=False, indent=2))
    print("\nby doc_type:")
    for dt, s in out["by_doc_type"].items():
        print(f"  {dt:6s} chunkHit@1 {s['chunk_hit@1']:.4f} chunkHit@5 {s['chunk_hit@5']:.4f} sectionHit@1 {s['section_hit@1']:.4f} sectionHit@5 {s['section_hit@5']:.4f}")
    print("saved", args.out)


if __name__ == "__main__":
    main()
