"""Local-only smoke test for CrossCorpusRuntime: loads real indexes/models, makes NO LLM API call."""
from __future__ import annotations
import sys, time, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_service.cross_retrieval import CrossCorpusRuntime  # noqa: E402


def main():
    t0 = time.time()
    rt = CrossCorpusRuntime()
    print("LOADED %.1fs device=%s model=%s" % (time.time() - t0, rt.device, rt.model))
    print("CATALOG", json.dumps(rt.catalog(), ensure_ascii=False))
    assert rt.book_embeddings.shape == (len(rt.book_chunks), 1024), rt.book_embeddings.shape
    assert rt.encoder.max_seq_length == 512
    assert not hasattr(rt, "book_embedder")  # bge-small query model is no longer loaded here
    print("BOOK INDEX bge-m3 %s" % (rt.book_embeddings.shape,))
    # d66 was the sole Hit@1 gain in the frozen 90q B-config A/B (old hit_rank=None -> 2).
    # This also guards against accidentally reintroducing bge-small/QUERY_PREFIX for book.
    d66_q = "让参数自己往前滚、越滚越快的那个法子叫啥？"
    d66 = rt.search("book", d66_q, 5)
    d66_ids = [x["raw_id"] for x in d66]
    assert d66_ids == ["c0425", "c0416", "c0254", "c0405", "c0492"], d66_ids
    print("BOOK M3 CHECK d66 top5", d66_ids)
    qs = {
        "book": "感知机的局限：为什么单层感知机不能表示异或门？",
        "hetero": "What does LoRA stand for and how does low-rank adaptation work?",
        "news": "What did the report say about the company's revenue?",
    }
    for coll, q in qs.items():
        t = time.time()
        hits = rt.search(coll, q, 5)
        print("\n[%s] %.1fs n=%d query=%r" % (coll, time.time() - t, len(hits), q))
        assert hits, coll + " returned no hits"
        d = hits.diagnostics
        assert d.get("schema_version") == 1 and d["collection"] == coll, d.keys()
        assert [x["raw_id"] for x in d["selected"]] == [x["raw_id"] for x in hits]
        assert d["n_selected"] == len(hits) and d["n_reranked"] == len(d["reranked"])
        assert len(d["pre_rerank"]) == d["n_pre_rerank"] and d["n_pre_rerank"] >= len(d["reranked"])
        assert all(x.get("rerank_score") is not None for x in d["reranked"])
        for h in hits:
            assert h["cid"].startswith(coll + ":")
            assert h["text"].strip()
            print("  ", h["cid"], "score=", h.get("score"), "section=", str(h.get("section"))[:40],
                  "text=", h["text"][:90].replace("\n", " "))
    print("\nCROSS RETRIEVAL LOCAL SMOKE PASSED (no LLM API call)")


if __name__ == "__main__":
    main()
