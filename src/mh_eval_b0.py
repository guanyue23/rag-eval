"""mh_eval_b0.py — MultiHop-RAG B0 单轮检索基线 (4 配置)

配置:
  vector    bge-m3 余弦 top10
  bm25      英文 BM25 (mh_bm25.BM25Index)
  hybrid    vector + BM25 -> RRF(k=60) top10
  rerank    hybrid 候选 top20 -> bge-reranker-base -> top10

评价:
  - 2255 道可答题 (inference/comparison/temporal) 参加 retrieval 指标; 301 null_query 单独列。
  - 命中定义: 该题的 evidence fact 原样子串出现在某条 retrieved chunk.text 里 (6084 facts 全部可落在单个 chunk 内)。
  - 自己口径: Hit@1/3/5/10, MRR@5, MRR@10, Coverage@5 (top5 覆盖的 facts 比例), AllGold@5。
  - 官方式: Hits@4, Hits@10, MAP@10, MRR@10 (按官方 retrieval_evaluate.py 的算法, 去空格换行后子串匹配)。

用法: python src/mh_eval_b0.py [--limit N]
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
CHUNKS = OUT / "mh_chunks.jsonl"
QUESTIONS = ROOT / "data" / "multihop" / "questions.json"
EMB = OUT / "mh_embeddings.npy"
QVEC = OUT / "mh_qvecs.npy"
RESULT = OUT / "mh_b0_results.json"
PRED = OUT / "mh_b0_predictions.json"

import hybrid
from mh_bm25 import BM25Index


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def official_metrics(top_texts: list[str], gold: list[str]):
    """照官方 retrieval_evaluate.py 的 calculate_metrics 实现。"""
    gold = [g.replace(" ", "").replace("\n", "") for g in gold]
    retrieved = [t.replace(" ", "").replace("\n", "") for t in top_texts[:10]]
    hits10 = hits4 = False
    ap_sum = 0.0
    first = None
    found = []
    for rank, r in enumerate(retrieved, start=1):
        if any(g in r for g in gold):
            if rank <= 10:
                hits10 = True
                if first is None:
                    first = rank
                if rank <= 4:
                    hits4 = True
                cnt = 0
                for g in gold:
                    if g in r and g not in found:
                        cnt += 1
                        found.append(g)
                ap_sum += cnt / rank
    return int(hits4), int(hits10), ap_sum / min(len(gold), 10), (1.0 / first if first else 0.0)


def eval_config(qs, top_map, text_by_id, name):
    ans = [q for q in qs if q.get("question_type") != "null_query"]
    h1 = h3 = h5 = h10 = 0
    mrr5 = mrr10 = 0.0
    cov5 = 0.0
    allg5 = 0
    o4 = o10 = omap = omrr = 0.0
    ctx_chars = 0
    hit_ranks = []
    for q in ans:
        qid = q["qid"]
        ids = top_map[qid]
        texts = [text_by_id[i] for i in ids]
        facts = [e["fact"] for e in q.get("evidence_list") or []]
        hr = None
        for rank, t in enumerate(texts[:10], 1):
            if any(f in t for f in facts):
                hr = rank
                break
        hit_ranks.append(hr)
        if hr is not None:
            h10 += 1
            if hr <= 5: h5 += 1
            if hr <= 3: h3 += 1
            if hr == 1: h1 += 1
            mrr10 += 1.0 / hr
            if hr <= 5: mrr5 += 1.0 / hr
        t5 = "\n".join(texts[:5])
        covered = sum(1 for f in facts if f in t5)
        cov5 += covered / len(facts)
        allg5 += int(covered == len(facts))
        ctx_chars += sum(len(t) for t in texts[:5])
        a, b, c, d = official_metrics(texts, facts)
        o4 += a; o10 += b; omap += c; omrr += d
    n = len(ans)
    overall = {
        "n": n, "hit@1": round(h1/n, 4), "hit@3": round(h3/n, 4), "hit@5": round(h5/n, 4),
        "hit@10": round(h10/n, 4), "mrr@5": round(mrr5/n, 4), "mrr@10": round(mrr10/n, 4),
        "coverage@5": round(cov5/n, 4), "all_gold@5": round(allg5/n, 4),
        "official_hits@4": round(o4/n, 4), "official_hits@10": round(o10/n, 4),
        "official_map@10": round(omap/n, 4), "official_mrr@10": round(omrr/n, 4),
        "avg_context_chars@5": round(ctx_chars/n, 1),
    }
    by_type = {}
    for qt in ("inference_query", "comparison_query", "temporal_query"):
        sub = [q for q in ans if q.get("question_type") == qt]
        nn = len(sub)
        hh1 = sum(1 for q, hr in zip(ans, hit_ranks) if q.get("question_type") == qt and hr == 1)
        hh5 = sum(1 for q, hr in zip(ans, hit_ranks) if q.get("question_type") == qt and hr is not None and hr <= 5)
        mm = sum((1.0/hr if hr else 0.0) for q, hr in zip(ans, hit_ranks) if q.get("question_type") == qt)
        cc = 0.0
        for q in sub:
            texts = [text_by_id[i] for i in top_map[q["qid"]][:5]]
            t5 = "\n".join(texts)
            facts = [e["fact"] for e in q["evidence_list"]]
            cc += sum(1 for f in facts if f in t5) / len(facts)
        by_type[qt] = {"n": nn, "hit@1": round(hh1/nn, 4), "hit@5": round(hh5/nn, 4),
                       "mrr@10": round(mm/nn, 4), "coverage@5": round(cc/nn, 4)}
    return {"overall": overall, "by_type": by_type}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    chunks = load_jsonl(CHUNKS)
    qs = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    for i, q in enumerate(qs):
        q["qid"] = f"q{i:04d}"
    if args.limit:
        qs = qs[:args.limit]

    emb = np.load(EMB, mmap_mode="r")
    qv = np.load(QVEC)
    assert emb.shape[0] == len(chunks) and qv.shape[0] == len(json.loads(QUESTIONS.read_text(encoding="utf-8"))), (emb.shape, qv.shape, len(chunks))
    ids = [c["id"] for c in chunks]
    text_by_id = {c["id"]: c["text"] for c in chunks}
    sections = {c["id"]: str(c.get("title") or "") for c in chunks}

    t0 = time.time()
    bm = BM25Index(chunks)
    print("BM25 built", round(time.time()-t0, 1), "s", flush=True)

    top = {k: {} for k in ("vector", "bm25", "hybrid", "rerank")}
    t = time.time()
    for i, q in enumerate(qs):
        s = np.asarray(emb @ qv[i])
        ordv = np.argsort(-s, kind="stable")[:10]
        top["vector"][q["qid"]] = [ids[int(j)] for j in ordv]
        r = bm.search(q["query"], top_k=10)
        top["bm25"][q["qid"]] = [x[0] for x in r]
    print("vector+bm25 done", round(time.time()-t, 1), "s", flush=True)

    t = time.time()
    cands_by_q = {}
    for i, q in enumerate(qs):
        cands = hybrid.build_candidates(q["query"], qv[i], emb, ids, sections, bm, fusion="rrf")
        cands_by_q[q["qid"]] = cands
        top["hybrid"][q["qid"]] = [str(c["id"]) for c in cands[:10]]
    print("hybrid done", round(time.time()-t, 1), "s", flush=True)

    t = time.time()
    device = "cuda"
    rr = hybrid.load_reranker(hybrid.RERANK_MODEL_DIR, device=device)
    for i, q in enumerate(qs):
        out = hybrid.rerank_candidates(q["query"], cands_by_q[q["qid"]], text_by_id, rr,
                                       top_in=20, top_out=10)
        top["rerank"][q["qid"]] = [str(c["id"]) for c in out[:10]]
        if (i+1) % 200 == 0:
            print("rerank", i+1, round(time.time()-t, 1), "s", flush=True)
    print("rerank done", round(time.time()-t, 1), "s", flush=True)

    result = {"meta": {"n_questions": len(qs), "n_chunks": len(chunks),
                        "n_null": sum(1 for q in qs if q.get("question_type") == "null_query"),
                        "limit": args.limit},
              "configs": {}}
    for k in ("vector", "bm25", "hybrid", "rerank"):
        t = time.time()
        result["configs"][k] = eval_config(qs, top[k], text_by_id, k)
        result["configs"][k]["eval_seconds"] = round(time.time()-t, 1)
        print(k, json.dumps(result["configs"][k]["overall"]), flush=True)

    PRED.write_text(json.dumps(top), encoding="utf-8")
    RESULT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", RESULT, PRED, flush=True)


if __name__ == "__main__":
    main()
