"""Agent v1 step 2：异构 135 题的检索工具层（search_kb / read_section）。

与单轮 baseline 完全同一条链：
  bge-m3 dense + BM25 → RRF(k=60) → bge-reranker-base(20→5)
  → top5 child → expand_to_parents（按 (doc_id, section) 去重，按 chunk_index 排序）→ 父节全文

对外只暴露两个工具：
  HeteroAgentTools.search_kb(query) -> list[dict]    # 返回 top5 子块展开后的父节（可能少于 5 个）
  HeteroAgentTools.read_section(doc_id, section) -> dict | None
  EvidenceStore                                       # 证据编号表，[n] 与最终引用对齐

数据：
  out/hetero_chunks.jsonl                     6719 块
  out/hetero_embeddings_bge-m3.npy            6719×1024
  out/hetero_chunk_ids.json
  models/bge-reranker-base（项目内）
  bge-m3 模型目录：默认 D:/DSH-data/workspace_history_chat/models/bge-m3，
                  可用环境变量 RAG_EVAL_BGE_M3_DIR 覆盖。

用法：
  python src/agent_tools.py --qid ha01 --debug     # 用 ha01 的题面跑一次 search_kb 并对照冻结结果
  python src/agent_tools.py --check-all            # 用冻结的 135 条 query 向量逐题对账 parent_sections
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import bm25  # noqa: E402
import hybrid  # noqa: E402
from parent_child import expand_to_parents, index_parents, parent_key  # noqa: E402

OUT = ROOT / "out"
HETERO_CHUNKS = OUT / "hetero_chunks.jsonl"
M3_EMBEDDINGS = OUT / "hetero_embeddings_bge-m3.npy"
M3_IDS = OUT / "hetero_chunk_ids.json"
M3_QVECS = OUT / "hetero_qvecs_bge-m3.npy"
QUESTIONS = ROOT / "eval" / "questions_hetero_135.jsonl"
BASELINE = OUT / "eval_hetero_135_parent_child.json"
DEFAULT_M3_DIR = Path(os.environ.get("RAG_EVAL_BGE_M3_DIR", r"D:/DSH-data/workspace_history_chat/models/bge-m3"))
TOP_K = 5
RERANK_TOP_IN = 20


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class HeteroAgentTools:
    """加载一次，复用多次；每次 search 与单轮 baseline 的检索/展开链路一致。"""

    def __init__(self, device: str = "cuda", m3_dir: str | Path | None = None):
        t0 = time.time()
        self.device = device
        self.chunks = _load_jsonl(HETERO_CHUNKS)
        self.by_id = {str(c["id"]): c for c in self.chunks}
        self.chunk_ids = [str(x) for x in json.loads(M3_IDS.read_text(encoding="utf-8"))]
        self.embeddings = np.load(M3_EMBEDDINGS, allow_pickle=False)
        if self.embeddings.shape[0] != len(self.chunks) or len(self.chunk_ids) != len(self.chunks):
            raise SystemExit("异构索引长度不一致：chunks / ids / embeddings 对不上")
        self.chunk_sections = {str(c["id"]): str(c.get("section") or "") for c in self.chunks}
        self.text_by_id = {str(c["id"]): str(c.get("text") or "") for c in self.chunks}
        self.parent_index = index_parents(self.chunks)
        self.bm25_index = bm25.BM25Index(self.chunks)
        self.reranker = hybrid.load_reranker(hybrid.RERANK_MODEL_DIR, device=device)
        self.m3 = self._load_m3(Path(m3_dir) if m3_dir else DEFAULT_M3_DIR, device)
        self.load_seconds = round(time.time() - t0, 1)

    @staticmethod
    def _load_m3(model_dir: Path, device: str):
        if not model_dir.exists():
            raise SystemExit(f"找不到 bge-m3 目录：{model_dir}（设环境变量 RAG_EVAL_BGE_M3_DIR）")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(str(model_dir), device=device)
        model.max_seq_length = 512  # 与当时的评测一致
        return model

    def encode_query(self, query: str) -> np.ndarray:
        """单条查询编码（bge-m3，不加 BGE 的 query 前缀，与当时的评测一致）。"""
        v = self.m3.encode([query], batch_size=1, normalize_embeddings=True,
                           show_progress_bar=False, convert_to_numpy=True)
        return np.asarray(v, dtype=np.float32)[0]

    def search_kb(self, query: str, top_k: int = TOP_K, query_vector: np.ndarray | None = None) -> list[dict]:
        """search_kb：返回 top5 子块展开后的父节（去重，按子块首次出现的顺序）。

        每条：doc_id / section / chunk_ids / char_count / text / hit_chunk_ids。
        query_vector 仅用于 --check-all 的对账；正常调用不要传。
        """
        qvec = self.encode_query(query) if query_vector is None else np.asarray(query_vector, dtype=np.float32)
        cands = hybrid.build_candidates(
            query, qvec, self.embeddings, self.chunk_ids,
            self.chunk_sections, self.bm25_index, fusion="rrf",
        )
        reranked = hybrid.rerank_candidates(
            query, cands, self.text_by_id, self.reranker,
            top_in=RERANK_TOP_IN, top_out=top_k,
        )
        top_chunks = [self.by_id[str(c["id"])] for c in reranked]
        parents = expand_to_parents(top_chunks, self.parent_index)
        for p in parents:
            key = (p["doc_id"], p["section"])
            p["hit_chunk_ids"] = [str(c["id"]) for c in top_chunks if parent_key(c) == key]
        return parents

    def read_section(self, doc_id: str, section: str) -> dict | None:
        """read_section：按 (doc_id, section) 返回该节全部 chunk 拼成的全文（不过滤、不截断）。"""
        kids = self.parent_index.get((str(doc_id), str(section)))
        if not kids:
            return None
        p = expand_to_parents([kids[0]], self.parent_index)[0]
        p["hit_chunk_ids"] = []
        return p


class EvidenceStore:
    """证据编号表：同一个 (doc_id, section) 只占一个编号，编号从 1 起。"""

    def __init__(self) -> None:
        self.items: list[dict] = []
        self._by_key: dict[tuple[str, str], int] = {}

    def add(self, parent: dict) -> int:
        key = (str(parent["doc_id"]), str(parent["section"]))
        if key in self._by_key:
            return self._by_key[key]
        num = len(self.items) + 1
        item = dict(parent)
        item["num"] = num
        self.items.append(item)
        self._by_key[key] = num
        return num

    def add_many(self, parents: list[dict]) -> list[int]:
        return [self.add(p) for p in parents]

    def get(self, num: int) -> dict | None:
        return self.items[num - 1] if 1 <= num <= len(self.items) else None

    def format_context(self) -> str:
        return "\n\n".join(
            f"[{it['num']}] （{it['section']}）\n{it['text']}" for it in self.items
        )


def _baseline_rows() -> dict[str, dict]:
    payload = json.loads(BASELINE.read_text(encoding="utf-8"))
    return {r["qid"]: r for r in payload["results"]}


def _same_as_baseline(parents: list[dict], row: dict) -> bool:
    expected = row["parent_sections"]
    if len(parents) != len(expected):
        return False
    for a, b in zip(parents, expected):
        if str(a["doc_id"]) != str(b["doc_id"]) or str(a["section"]) != str(b["section"]):
            return False
        if list(a["chunk_ids"]) != list(b["chunk_ids"]):
            return False
        if int(a["char_count"]) != int(b["chars"]):
            return False
    return True


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Agent v1 检索工具自测")
    ap.add_argument("--qid", default=None, help="拿某道题的题面跑一次 search_kb，并对照冻结结果")
    ap.add_argument("--check-all", action="store_true", help="用冻结 qvec 对 135 道题逐题对账")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--m3-dir", default=None)
    args = ap.parse_args(argv)

    t = HeteroAgentTools(device=args.device, m3_dir=args.m3_dir)
    print(f"loaded: {len(t.chunks)} chunks | parents {len(t.parent_index)} | {t.load_seconds}s")

    questions = _load_jsonl(QUESTIONS)
    base = _baseline_rows()

    if args.check_all:
        qvecs = np.load(M3_QVECS, allow_pickle=False)
        if qvecs.shape[0] != len(questions):
            raise SystemExit("qvecs 长度与题集不一致")
        bad = []
        for q, qv in zip(questions, qvecs):
            parents = t.search_kb(q["question"], query_vector=qv)
            if not _same_as_baseline(parents, base[q["qid"]]):
                bad.append(q["qid"])
        print(f"check_all: {len(questions) - len(bad)}/{len(questions)} 与冻结 baseline 的 parent_sections 完全一致; mismatch={bad[:20]}")
        return

    if args.qid:
        row = base[args.qid]
        q = next(x for x in questions if x["qid"] == args.qid)
        parents = t.search_kb(q["question"])
        print("qid", args.qid, "| n_parents", len(parents), "| equal_baseline", _same_as_baseline(parents, row))
        for i, p in enumerate(parents, 1):
            print(f"  [{i}] {p['doc_id']} / {p['section']} | chunks={len(p['chunk_ids'])} chars={p['char_count']} hit={p['hit_chunk_ids']}")
        if parents:
            print("\nfirst parent text head:\n", parents[0]["text"][:300].replace("\n", " "))

    # read_section 自测：ha01 的第一个父节
    row = base.get(args.qid or "ha01")
    if row["parent_sections"]:
        p0 = row["parent_sections"][0]
        got = t.read_section(p0["doc_id"], p0["section"])
        print("read_section:", (got or {}).get("doc_id"), (got or {}).get("section"), (got or {}).get("char_count"), "expected", p0["chars"])
    print("missing read_section:", t.read_section("no_such_doc", "no_such_section"))


if __name__ == "__main__":
    main()
