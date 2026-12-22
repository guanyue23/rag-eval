"""Real runtime for the FastAPI demo: MultiHop child index + bge-m3/BM25/reranker + DeepSeek.\n
\n
This reuses the frozen v2 retrieval configuration (hybrid RRF -> top20 rerank -> top5)\n
and the same chat() wrapper. No evaluation is run by importing this module."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Protocol

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out"
DEFAULT_M3_DIR = Path(os.environ.get("RAG_EVAL_BGE_M3_DIR", r"D:/DSH-data/workspace_history_chat/models/bge-m3"))


class RuntimeLike(Protocol):
    """What the graph/service needs from a runtime; tests inject a scripted fake."""

    text_by_id: dict[str, str]
    sections: dict[str, str]

    def search(self, query: str, top_n: int = 5) -> list[str]: ...
    def ask(self, messages: list[dict], max_tokens: int, json_mode: bool = False) -> tuple[str, dict]: ...


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


class MultiHopRuntime:
    """Load the MultiHop child index once, then answer/search with the original v2 config."""

    def __init__(
        self,
        device: str | None = None,
        m3_dir: str | Path | None = None,
        reranker_dir: str | Path | None = None,
        model: str | None = None,
        client: Any | None = None,
        out_dir: str | Path | None = None,
    ) -> None:
        import numpy as np
        import hybrid
        from mh_bm25 import BM25Index

        out = Path(out_dir) if out_dir else Path(os.environ.get("RAG_SERVICE_OUT_DIR", str(OUT)))
        self.out_dir = out
        self.chunks = _load_jsonl(out / "mh_chunks.jsonl")
        self.cids = [str(c["id"]) for c in self.chunks]
        self.text_by_id = {str(c["id"]): str(c.get("text") or "") for c in self.chunks}
        # The v2 graph was evaluated with c.get("title") as the evidence header.
        self.sections = {str(c["id"]): str(c.get("title") or "") for c in self.chunks}
        self.embeddings = np.load(out / "mh_embeddings.npy", allow_pickle=False)
        if self.embeddings.shape[0] != len(self.chunks):
            raise RuntimeError(
                f"MultiHop index mismatch: chunks={len(self.chunks)}, embeddings={self.embeddings.shape[0]}"
            )
        self.bm25 = BM25Index(self.chunks)

        chosen_device = device or os.environ.get("RAG_SERVICE_DEVICE", "auto")
        if chosen_device == "auto":
            import torch
            chosen_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = chosen_device

        m3 = Path(m3_dir) if m3_dir else Path(os.environ.get("RAG_EVAL_BGE_M3_DIR", str(DEFAULT_M3_DIR)))
        rr = Path(reranker_dir) if reranker_dir else Path(
            os.environ.get("RAG_SERVICE_RERANKER_DIR", str(hybrid.RERANK_MODEL_DIR))
        )
        if not m3.exists():
            raise RuntimeError(f"bge-m3 model directory not found: {m3}; set RAG_EVAL_BGE_M3_DIR")
        if not rr.exists():
            raise RuntimeError(f"reranker model directory not found: {rr}; set RAG_SERVICE_RERANKER_DIR")

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer

        self.encoder = SentenceTransformer(str(m3), device=self.device)
        self.encoder.max_seq_length = 512
        self.reranker = hybrid.load_reranker(rr, device=self.device)
        self.model = model or os.environ.get("RAG_SERVICE_MODEL", "deepseek-chat")
        self.client = client
        self._search_lock = threading.Lock()
        self._client_lock = threading.Lock()
        self.loaded = True

    def search(self, query: str, top_n: int = 5) -> list[str]:
        """Return child chunk ids, mirroring mh_agent_loop_v2_langgraph.main.search."""
        ids, _diag = self.search_with_diagnostics(query, top_n)
        return ids

    def search_with_diagnostics(self, query: str, top_n: int = 5) -> tuple[list[str], dict]:
        """Return ids plus the pre-rerank / reranked / selected ids for this query.

        This is the same search computation as search(); search() returns only the ids.
        The diagnostics are plain JSON-serializable dicts and are not sent to the model.
        """
        import hybrid

        q = str(query).strip()
        if not q:
            raise ValueError("search query must not be blank")
        k = max(1, min(int(top_n), 20))
        with self._search_lock:  # torch encoders are not safe to call concurrently
            qv = self.encoder.encode(
                [q], batch_size=1, normalize_embeddings=True,
                show_progress_bar=False, convert_to_numpy=True,
            )[0].astype("float32")
            cands = hybrid.build_candidates(
                q, qv, self.embeddings, self.cids, self.sections, self.bm25, fusion="rrf"
            )
            # Capture all reranked rows (same sort as before) and then keep k. The top-k
            # order is identical to calling rerank_candidates(..., top_out=k).
            out = hybrid.rerank_candidates(
                q, cands, self.text_by_id, self.reranker, top_in=20, top_out=20
            )
        selected = out[:k]
        pre = []
        for i, c in enumerate(cands, 1):
            pre.append({
                "pool_rank": i, "raw_id": str(c["id"]),
                "rrf": round(float(c.get("rrf", 0.0)), 9),
                "vector_rank": c.get("vector_rank"), "bm25_rank": c.get("bm25_rank"),
                "n_paths": c.get("n_paths"),
            })
        reranked = []
        for i, c in enumerate(out, 1):
            reranked.append({
                "rerank_rank": i, "raw_id": str(c["id"]),
                "pre_rank": c.get("pre_rank"),
                "rerank_score": round(float(c["rerank_score"]), 6),
            })
        diag = {
            "schema_version": 1, "collection": "news", "route": "hybrid",
            "top_k": k, "n_pre_rerank": len(pre), "n_reranked": len(reranked),
            "n_selected": len(selected), "pre_rerank": pre, "reranked": reranked,
            "selected": [{"rank": i, "raw_id": str(c["id"])} for i, c in enumerate(selected, 1)],
        }
        return [str(c["id"]) for c in selected], diag

    def _get_client(self):
        if self.client is None:
            with self._client_lock:
                if self.client is None:
                    import generate
                    try:
                        self.client = generate.build_client()
                    except SystemExit as exc:  # build_client raises SystemExit for a missing key
                        raise RuntimeError(str(exc)) from exc
        return self.client

    def ask(self, messages: list[dict], max_tokens: int, json_mode: bool = False):
        from mh_agent_loop import chat

        text, usage, _latency = chat(self._get_client(), self.model, messages, max_tokens, json_mode)
        return text, usage


def build_default_runtime() -> MultiHopRuntime:
    """Lazy runtime factory used by create_app(); no model/API work at import time."""
    return MultiHopRuntime()
