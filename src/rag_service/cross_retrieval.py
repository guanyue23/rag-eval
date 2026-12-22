"""Cross-corpus retrieval runtime (book / hetero / news) for the research agent.

 This module only exposes deterministic local retrieval + a reused DeepSeek chat wrapper. It
 does NOT run an evaluation on import. All three collections now use the shared bge-m3
 encoder for queries; the book index is out/book_embeddings_bge-m3.npy (the accepted
 90-question A/B switch). Legacy ask.py and the frozen 90-question evaluator still read the
 old bge-small out/embeddings.npy. All model calls are serialized because the PyTorch
 encoders are not safe to call concurrently.

New cross-corpus evidence ids are "<collection>:<raw id>", e.g. "book:c0001".
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out"

COLLECTION_NAMES = ("book", "hetero", "news")

COLLECTION_DESCRIPTIONS = {
    "book": (
        "《深度学习入门：基于Python的理论与实现》中文教材，698 个块。"
        "讲 Python/NumPy 基础、感知机、神经网络、反向传播、训练技巧、CNN 等。"
    ),
    "hetero": (
        "异构技术文档 6288 块 / 178 份（API 文档、FAQ、report），以英文为主。"
        "内容覆盖 PyTorch 常见问题、HuggingFace Transformers、PEFT/LoRA、量化、"
        "vLLM PagedAttention/前缀缓存等工程主题，也含少量中文问题。"
    ),
    "news": (
        "MultiHop-RAG 英文新闻 8198 块 / 609 篇文章（带标题和日期），"
        "内容多为时事、科技、商业；往往需要多个来源的片段才能回答。"
    ),
}


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _find_key(d: dict, *names: str, default: str = "") -> str:
    for n in names:
        v = d.get(n)
        if v is not None and str(v).strip():
            return str(v)
    return default


class SearchResults(list):
    """The usual list of final evidence hits, plus a diagnostics attribute.

    It compares and serializes like the old plain list. Callers that only need the
    final top-k hits (and test fakes returning a plain list) keep working unchanged.
    """

    def __init__(self, items=(), diagnostics: dict | None = None) -> None:
        super().__init__(items)
        self.diagnostics = diagnostics or {}


def _round_score(value: Any, places: int = 6) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), places)
    except (TypeError, ValueError):
        return None


def _make_diagnostics(collection: str, route: str, top_k: int,
                      cands: list[dict], reranked: list[dict], selected: list[dict]) -> dict:
    """Compact stage trace for one retrieval call; contains ids/scores, not chunk text."""
    pre: list[dict] = []
    for i, c in enumerate(cands, 1):
        pre.append({
            "pool_rank": i, "raw_id": str(c.get("id") or ""),
            "rrf": _round_score(c.get("rrf"), 9),
            "vector_rank": c.get("vector_rank"), "bm25_rank": c.get("bm25_rank"),
            "vector_score": _round_score(c.get("vector_score")),
            "bm25_score": _round_score(c.get("bm25_score")),
            "n_paths": c.get("n_paths"),
        })
    after: list[dict] = []
    for i, c in enumerate(reranked, 1):
        after.append({
            "rerank_rank": i, "raw_id": str(c.get("id") or ""),
            "pre_rank": c.get("pre_rank"),
            "rerank_score": _round_score(c.get("rerank_score")),
        })
    final: list[dict] = []
    for i, c in enumerate(selected, 1):
        final.append({
            "rank": i, "raw_id": str(c.get("id") or ""),
            "rerank_score": _round_score(c.get("rerank_score")),
        })
    return {
        "schema_version": 1, "collection": collection, "route": route, "top_k": top_k,
        "n_pre_rerank": len(pre), "n_reranked": len(after), "n_selected": len(final),
        "pre_rerank": pre, "reranked": after, "selected": final,
    }


class CrossCorpusRuntime:
    """Load each collection with the same local retrieval config as its own eval.

    book: query with the shared bge-m3 encoder (1024-d, NO QUERY_PREFIX), route
          numbered queries to BM25, hybrid RRF, rerank top20 -> 20, section dedup -> top5.
          This is the accepted 90q bge-m3 A/B config (B_rerank_dedup). Legacy ask.py still uses
          the old bge-small index; do not swap its embeddings without re-running its checks.
    hetero: bge-m3 query, hybrid RRF (bm25.BM25Index), bge-reranker-base top20 -> top_k.
          Mirrors the frozen eval_hetero_135_bge-m3.json hybrid_rerank config.
    news: reuse MultiHopRuntime.search verbatim (bge-m3 + mh_bm25 + rerank top20 -> top_k).
    """

    def __init__(
        self,
        device: str | None = None,
        m3_dir: str | Path | None = None,
        reranker_dir: str | Path | None = None,
        model: str | None = None,
        client: Any | None = None,
        out_dir: str | Path | None = None,
        mh_runtime: Any | None = None,
    ) -> None:
        import numpy as np
        import bm25
        import hybrid

        out = Path(out_dir) if out_dir else OUT
        self.out_dir = out

        # MultiHopRuntime already loads bge-m3 and the reranker we will share.
        if mh_runtime is None:
            from rag_service.runtime import MultiHopRuntime

            mh_runtime = MultiHopRuntime(
                device=device, m3_dir=m3_dir, reranker_dir=reranker_dir,
                model=model, client=client, out_dir=out,
            )
        self.mh = mh_runtime
        self.device = getattr(mh_runtime, "device", "cpu")
        self.model = getattr(mh_runtime, "model", "deepseek-chat")
        self.client = client if client is not None else getattr(mh_runtime, "client", None)
        self.encoder = mh_runtime.encoder
        self.reranker = mh_runtime.reranker
        self._lock = threading.RLock()

        # ---- book textbook ----------------------------------------------------------------
        (
            self.book_chunks,
            self.book_ids,
            self.book_embeddings,
            self.book_sections,
        ) = hybrid.load_index_data()
        # The cross-corpus agent uses bge-m3 for book too (same 698 chunks, new 1024-d
        # vectors). Keep the old 512-d out/embeddings.npy for the legacy book pipeline.
        book_m3_path = out / "book_embeddings_bge-m3.npy"
        if not book_m3_path.is_file():
            raise RuntimeError(
                f"book bge-m3 index not found: {book_m3_path}; run tools/book_bge_m3_embeddings.py"
            )
        self.book_embeddings = np.load(book_m3_path, allow_pickle=False).astype(np.float32, copy=False)
        if self.book_embeddings.shape != (len(self.book_chunks), 1024):
            raise RuntimeError(
                "book bge-m3 index mismatch: "
                f"chunks={len(self.book_chunks)} emb={self.book_embeddings.shape} (expected 1024-d)"
            )
        self.book_text_by_id = {str(c["id"]): str(c.get("text") or "") for c in self.book_chunks}
        self.book_by_id = {str(c["id"]): c for c in self.book_chunks}
        self.book_bm25 = bm25.BM25Index(self.book_chunks)

        # ---- heterogeneous technical documents -------------------------------------------
        self.hetero_chunks = _load_jsonl(out / "hetero_chunks.jsonl")
        self.hetero_ids = [str(x) for x in json.loads((out / "hetero_chunk_ids.json").read_text(encoding="utf-8"))]
        self.hetero_embeddings = np.load(out / "hetero_embeddings_bge-m3.npy", allow_pickle=False)
        if self.hetero_embeddings.shape[0] != len(self.hetero_chunks) or len(self.hetero_ids) != len(self.hetero_chunks):
            raise RuntimeError(
                "hetero index mismatch: "
                f"chunks={len(self.hetero_chunks)} ids={len(self.hetero_ids)} emb={self.hetero_embeddings.shape}"
            )
        self.hetero_by_id = {str(c["id"]): c for c in self.hetero_chunks}
        self.hetero_text_by_id = {str(c["id"]): str(c.get("text") or "") for c in self.hetero_chunks}
        self.hetero_sections = {str(c["id"]): str(c.get("section") or "") for c in self.hetero_chunks}
        self.hetero_bm25 = bm25.BM25Index(self.hetero_chunks)
        self.news_by_id = {str(c.get("id")): c for c in getattr(mh_runtime, "chunks", [])}

        self.loaded = True

    # ------------------------------------------------------------------ retrieval
    def search(self, collection: str, query: str, top_k: int = 5) -> list[dict]:
        """Return evidence with qualified ids and a `.diagnostics` stage trace.

        The list contents are unchanged. diagnostics holds candidate ids/scores before
        rerank, after rerank and after the final selection (dedup for book).
        """
        if collection not in COLLECTION_NAMES:
            raise ValueError(f"unknown collection {collection!r}; expected one of {COLLECTION_NAMES}")
        q = str(query).strip()
        if not q:
            raise ValueError("search query must not be blank")
        k = max(1, min(int(top_k), 20))
        with self._lock:
            if collection == "book":
                raw, diag = self._search_book(q, k)
            elif collection == "hetero":
                raw, diag = self._search_hetero(q, k)
            else:
                raw, diag = self._search_news(q, k)
        return SearchResults(raw, diagnostics=diag)

    def _book_evidence(self, cid: str, rank: int, score: float | None = None) -> dict:
        c = self.book_by_id[cid]
        return {
            "cid": f"book:{cid}", "collection": "book", "raw_id": cid,
            "title": "《深度学习入门》", "section": str(c.get("section") or ""),
            "text": str(c.get("text") or ""), "score": score, "rank": rank,
        }

    def _search_book(self, q: str, k: int) -> tuple[list[dict], dict]:
        import hybrid

        # bge-m3 raw query: no bge-small Chinese QUERY_PREFIX, same as hetero/news.
        qv = self.encoder.encode(
            [q], batch_size=1, normalize_embeddings=True, show_progress_bar=False,
            convert_to_numpy=True,
        )[0].astype("float32")
        cands, route = hybrid.route_candidates(
            q, qv, self.book_embeddings, self.book_ids, self.book_sections,
            self.book_bm25, fusion="rrf", route=True,
        )
        rr = hybrid.rerank_candidates(
            q, cands, self.book_text_by_id, self.reranker, top_in=20, top_out=20,
        )
        picked = hybrid.dedup_candidates(rr, k=k)
        diag = _make_diagnostics("book", route, k, cands, rr, picked)
        evidence = [self._book_evidence(str(c["id"]), i, c.get("rerank_score"))
                    for i, c in enumerate(picked, 1)]
        return evidence, diag

    def _hetero_evidence(self, cid: str, rank: int, score: float | None = None) -> dict:
        c = self.hetero_by_id[cid]
        return {
            "cid": f"hetero:{cid}", "collection": "hetero", "raw_id": cid,
            "title": str(c.get("title") or ""), "section": str(c.get("section") or ""),
            "text": str(c.get("text") or ""), "score": score, "rank": rank,
        }

    def _search_hetero(self, q: str, k: int) -> tuple[list[dict], dict]:
        import hybrid

        qv = self.encoder.encode(
            [q], batch_size=1, normalize_embeddings=True, show_progress_bar=False,
            convert_to_numpy=True,
        )[0].astype("float32")
        cands = hybrid.build_candidates(
            q, qv, self.hetero_embeddings, self.hetero_ids,
            self.hetero_sections, self.hetero_bm25, fusion="rrf",
        )
        rr = hybrid.rerank_candidates(
            q, cands, self.hetero_text_by_id, self.reranker, top_in=20, top_out=20,
        )
        selected = rr[:k]
        diag = _make_diagnostics("hetero", "hybrid", k, cands, rr, selected)
        evidence = [self._hetero_evidence(str(c["id"]), i, c.get("rerank_score"))
                    for i, c in enumerate(selected, 1)]
        return evidence, diag

    def _search_news(self, q: str, k: int) -> tuple[list[dict], dict]:
        ids, diag = self.mh.search_with_diagnostics(q, k)
        out: list[dict] = []
        for i, cid in enumerate(ids, 1):
            c = self.news_by_id.get(str(cid), {})
            out.append({
                "cid": f"news:{cid}", "collection": "news", "raw_id": str(cid),
                "title": str(c.get("title") or ""), "section": "",
                "text": str(self.mh.text_by_id.get(str(cid), "")),
                "score": None, "rank": i,
            })
        return out, diag

    # ------------------------------------------------------------------ metadata / chat
    def catalog(self) -> list[dict]:
        return [
            {"name": "book", "size": len(self.book_chunks), "description": COLLECTION_DESCRIPTIONS["book"]},
            {"name": "hetero", "size": len(self.hetero_chunks), "description": COLLECTION_DESCRIPTIONS["hetero"]},
            {"name": "news", "size": len(getattr(self.mh, "chunks", getattr(self.mh, "text_by_id", {}))),
             "description": COLLECTION_DESCRIPTIONS["news"]},
        ]

    def ask(self, messages: list[dict], max_tokens: int, json_mode: bool = False):
        return self.mh.ask(messages, max_tokens, json_mode)


def build_default_runtime() -> CrossCorpusRuntime:
    return CrossCorpusRuntime()
