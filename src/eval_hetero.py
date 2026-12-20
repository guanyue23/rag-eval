# eval_hetero.py — 异构语料（api / faq / report）三路检索基线评测
#
# 读：out/hetero_chunks.jsonl、out/hetero_embeddings.npy、out/hetero_chunk_ids.json、
#     eval/questions_hetero_30.jsonl
# 写：out/eval_hetero.json（整体 + 按 doc_type 分组 + 每题 top5）
#
# 用法：python src/eval_hetero.py [--questions ...] [--out ...]
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import bm25  # noqa: E402
import embed  # noqa: E402
import hybrid  # noqa: E402

OUT_DIR = ROOT / "out"
HETERO_CHUNKS = OUT_DIR / "hetero_chunks.jsonl"
HETERO_EMBEDDINGS = OUT_DIR / "hetero_embeddings.npy"
HETERO_IDS = OUT_DIR / "hetero_chunk_ids.json"
HETERO_QUESTIONS = ROOT / "eval" / "questions_hetero_30.jsonl"
OUT_PATH = OUT_DIR / "eval_hetero.json"
TOP_K = 5


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _hit_rank(top_ids: list[str], gold: set[str]) -> int | None:
    for rank, cid in enumerate(top_ids, 1):
        if cid in gold:
            return rank
    return None


def _summarize(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    hit = lambda k: round(sum(1 for r in rows if r["hit_rank"] is not None and r["hit_rank"] <= k) / n, 4)
    mrr = round(sum(1.0 / r["hit_rank"] for r in rows if r["hit_rank"] is not None) / n, 4)
    cov = round(sum(r["coverage"] for r in rows) / n, 4)
    allg = round(sum(1 for r in rows if r["all_gold"]) / n, 4)
    return {"n": n, "hit@1": hit(1), "hit@3": hit(3), "hit@5": hit(5), "mrr@5": mrr, "coverage@5": cov, "all_gold@5": allg}


def _rows_from_top5(questions: list[dict], top5_by_q: dict[str, list[str]]) -> list[dict]:
    rows = []
    for q in questions:
        gold = set(q["gold_chunks"])
        top = top5_by_q[q["qid"]][:TOP_K]
        hr = _hit_rank(top, gold)
        hit_set = gold & set(top)
        rows.append({
            "qid": q["qid"], "doc_type": q["doc_type"], "question": q["question"],
            "gold_chunks": q["gold_chunks"], "top5": top, "hit_rank": hr,
            "coverage": round(len(hit_set) / len(gold), 4), "all_gold": len(hit_set) == len(gold),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, default=HETERO_QUESTIONS)
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    args = ap.parse_args()

    questions = load_jsonl(args.questions)
    chunks = bm25.load_chunks(HETERO_CHUNKS)
    chunk_ids = [str(x) for x in json.loads(HETERO_IDS.read_text(encoding="utf-8"))]
    embeddings = np.load(HETERO_EMBEDDINGS, allow_pickle=False)
    if embeddings.shape[0] != len(chunks) or len(chunk_ids) != len(chunks):
        raise SystemExit(f"长度不一致: chunks={len(chunks)} ids={len(chunk_ids)} emb={embeddings.shape}")
    chunk_sections = {str(c["id"]): str(c.get("section") or "") for c in chunks}

    print(f"题 {len(questions)} | 块 {len(chunks)} | emb {embeddings.shape}", flush=True)
    bm25_index = bm25.BM25Index(chunks)
    qvecs = embed.encode_texts([q["question"] for q in questions], is_query=True)
    # 向量分与 embedding 矩阵点积（矩阵已 L2 归一化）
    scores = qvecs @ embeddings.T

    top5 = {"vector": {}, "bm25": {}, "hybrid": {}}
    for i, q in enumerate(questions):
        qid = q["qid"]
        order = np.argsort(-scores[i], kind="stable")[:TOP_K]
        top5["vector"][qid] = [chunk_ids[int(j)] for j in order]
        bm = bm25_index.search(q["question"], 10)
        top5["bm25"][qid] = [x[0] for x in bm[:TOP_K]]
        cand = hybrid.build_candidates(q["question"], qvecs[i], embeddings, chunk_ids, chunk_sections, bm25_index, fusion="rrf")
        top5["hybrid"][qid] = [str(c["id"]) for c in cand[:TOP_K]]

    all_rows: dict[str, list[dict]] = {}
    payload: dict = {"meta": {"n": len(questions), "top_k": TOP_K, "corpus": f"hetero {len(chunk_ids)} chunks"}, "overall": {}, "by_doc_type": {}, "results": {}}
    for mode in ("vector", "bm25", "hybrid"):
        rows = _rows_from_top5(questions, top5[mode])
        all_rows[mode] = rows
        payload["overall"][mode] = _summarize(rows)
        payload["results"][mode] = rows
        for dt in ("api", "faq", "report"):
            sub = [r for r in rows if r["doc_type"] == dt]
            payload["by_doc_type"].setdefault(dt, {})[mode] = _summarize(sub)

    print("\n整体:")
    for mode in ("vector", "bm25", "hybrid"):
        print(f"  {mode:7s} {payload['overall'][mode]}")
    print("\n按 doc_type:")
    for dt in ("api", "faq", "report"):
        for mode in ("vector", "bm25", "hybrid"):
            print(f"  {dt:7s} {mode:7s} {payload['by_doc_type'][dt][mode]}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", args.out)


if __name__ == "__main__":
    main()
