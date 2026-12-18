# hybrid.py —— 阶段 2：向量 + BM25 融合检索
#
# 用法：
#   python src/hybrid.py                          # 默认 rrf，20 题
#   python src/hybrid.py --fusion count           # 消融：共识优先
#   python src/hybrid.py --questions eval/questions_v2.jsonl --out out/eval_hybrid_rrf_v2.json
#
# 读取：
#   out/chunks.jsonl、out/chunk_ids.json、out/embeddings.npy
#   eval/questions_v6.jsonl、out/eval_bm25.json
# 输出：
#   out/eval_hybrid_rrf.json（默认）、out/eval_hybrid_count.json（消融）
#
# 排序键由 --fusion 决定：
#   rrf   （默认）标准 RRF：融合分第一优先，后三键只在融合分相等时破并列；
#                  原始分不参与排序（余弦 ∈[-1,1] 与 BM25 无上限不同量纲）。
#   count 消融用旧版“共识优先”：n_paths > min_rank > max_raw > id。
#
# 与最初 RRF 方案的共同点：BM25 只保留 score > 0 的候选；每路只取 top10。
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import bm25  # noqa: E402  （必须在 sys.path 调整之后导入）
import decompose  # noqa: E402
import rewrite  # noqa: E402
import router  # noqa: E402
import embed  # noqa: E402

OUT_DIR = ROOT / "out"
CHUNKS_PATH = OUT_DIR / "chunks.jsonl"
EMBEDDINGS_PATH = OUT_DIR / "embeddings.npy"
CHUNK_IDS_PATH = OUT_DIR / "chunk_ids.json"
QUESTIONS_PATH = ROOT / "eval" / "questions_v6.jsonl"
BM25_RESULT_PATH = OUT_DIR / "eval_bm25.json"
DEFAULT_OUTPUT = {
    "rrf": OUT_DIR / "eval_hybrid_rrf.json",
    "count": OUT_DIR / "eval_hybrid_count.json",
}

# 每路只取 top10，而不是上一版的 top20。理由：
#   - BM25 的长尾里有大量 0 分文档（q11 第 5~20 名全是 0），
#     这些块没有词项命中，却会被 rank 类融合当成“弱相关”；
#   - 向量 top20 的后半段也明显变泛（相似度掉到 0.46 左右）；
#   - top10 已覆盖 top5 的两倍，足够给两路交叉留空间，同时把噪声挡在
#     候选池外。每路再多取，收益很小，反而放大长尾。
TOP_K_CANDIDATES = 10
TOP_K_EVAL = 5
RRF_K = 60

# 精排（rerank）：只对 hybrid 路由重排——编号类走 BM25 单路，第一名本来就是对的，
# 重排纯属浪费；融合后的前 20 条送进交叉编码器，只留前 5 条给评测。
RERANK_TOP_IN = 20
RERANK_TOP_OUT = 5
RERANK_MODEL_DIR = ROOT / "models" / "bge-reranker-base"


def _display(path: Path) -> str:
    """优先显示相对项目根目录的路径。"""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def load_index_data() -> tuple[list[dict], list[str], np.ndarray, dict[str, str]]:
    """读取 chunks/ids/embeddings，并校验三者长度和 id 一致。"""
    chunks = bm25.load_chunks(CHUNKS_PATH)

    if not CHUNK_IDS_PATH.is_file():
        raise SystemExit(f"找不到 {_display(CHUNK_IDS_PATH)}，请先运行 python src/embed.py --build")
    try:
        ids_raw = json.loads(CHUNK_IDS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"读取 {_display(CHUNK_IDS_PATH)} 失败：{exc}") from exc

    if not isinstance(ids_raw, list) or not all(isinstance(x, (str, int)) for x in ids_raw):
        raise SystemExit(f"{_display(CHUNK_IDS_PATH)} 应该是字符串数组")
    chunk_ids = [str(x) for x in ids_raw]

    if not EMBEDDINGS_PATH.is_file():
        raise SystemExit(f"找不到 {_display(EMBEDDINGS_PATH)}，请先运行 python src/embed.py --build")
    try:
        embeddings = np.load(EMBEDDINGS_PATH, allow_pickle=False)
    except Exception as exc:
        raise SystemExit(f"读取 {_display(EMBEDDINGS_PATH)} 失败：{exc}") from exc

    assert len(chunk_ids) == len(chunks) == embeddings.shape[0], (
        "索引不一致："
        f"chunk_ids={len(chunk_ids)}，chunks={len(chunks)}，embeddings={embeddings.shape[0]}"
    )
    if embeddings.ndim != 2:
        raise SystemExit(f"{_display(EMBEDDINGS_PATH)} 应该是二维数组，实际 {embeddings.shape}")
    if len(set(chunk_ids)) != len(chunk_ids):
        raise SystemExit(f"{_display(CHUNK_IDS_PATH)} 中有重复 id")

    chunk_by_id = {str(c["id"]): c for c in chunks}
    missing = [cid for cid in chunk_ids if cid not in chunk_by_id]
    if missing:
        preview = "、".join(missing[:5])
        raise SystemExit(f"chunk_ids 中有 {len(missing)} 个 id 在 chunks.jsonl 里找不到：{preview}")

    chunk_sections = {
        cid: bm25.normalize_section(chunk_by_id[cid].get("section")) for cid in chunk_ids
    }
    return chunks, chunk_ids, embeddings.astype(np.float32, copy=False), chunk_sections


def load_bm25_payload(path: Path = BM25_RESULT_PATH) -> dict:
    """读取 BM25 基线，用于逐题 diff。"""
    if not path.is_file():
        raise SystemExit(f"找不到 {_display(path)}，请先运行 python src/bm25.py")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"读取 {_display(path)} 失败：{exc}") from exc
    if not isinstance(payload, dict) or "summary" not in payload or "results" not in payload:
        raise SystemExit(f"{_display(path)} 结构异常，缺少 summary/results")
    return payload


def build_candidates(
    question: str,
    query_vector: np.ndarray,
    embeddings: np.ndarray,
    chunk_ids: list[str],
    chunk_sections: dict[str, str],
    bm25_index: bm25.BM25Index,
    fusion: str = "rrf",
    bm25_query: str | None = None,
) -> list[dict]:
    """分别取向量/BM25 候选，按 fusion 指定的排序键返回排好序的候选列表。"""
    scores = embeddings @ query_vector
    if not np.isfinite(scores).all():
        raise SystemExit("向量相似度出现 NaN/Inf，请检查 embeddings.npy 或编码结果")

    # 向量路：稳定排序，同分时保持 chunk_ids 原顺序。
    order = np.argsort(-scores, kind="stable")[:TOP_K_CANDIDATES]
    vector_hits: dict[str, dict] = {}
    for rank, raw_idx in enumerate(order, 1):
        chunk_id = chunk_ids[int(raw_idx)]
        vector_hits[chunk_id] = {
            "rank": rank,
            "score": float(scores[int(raw_idx)]),
        }

    # BM25 路：score <= 0 的块直接丢弃。0 分表示 query token 一个都没命中，
    # 给它名次会制造“两路都出现”的假共识（q11 的 0 分尾部就是这样）。
    # 先 search 出 top10 再过滤，等价于“过滤后取前 10 个正分候选”。
    bm25_hits: dict[str, dict] = {}
    for rank, (chunk_id, section, raw_score) in enumerate(
        bm25_index.search(bm25_query or question, TOP_K_CANDIDATES), 1
    ):
        if raw_score <= 0:
            continue
        bm25_hits[str(chunk_id)] = {
            "rank": rank,
            "score": float(raw_score),
            "section": section,
        }

    candidates: list[dict] = []
    for chunk_id in set(vector_hits) | set(bm25_hits):
        vec = vector_hits.get(chunk_id)
        bm = bm25_hits.get(chunk_id)
        ranks = [hit["rank"] for hit in (vec, bm) if hit is not None]
        raw_scores = [hit["score"] for hit in (vec, bm) if hit is not None]
        n_paths = int(vec is not None) + int(bm is not None)
        candidate = {
            "id": chunk_id,
            "section": chunk_sections.get(chunk_id, ""),
            "vector_rank": vec["rank"] if vec else None,
            "bm25_rank": bm["rank"] if bm else None,
            "vector_score": vec["score"] if vec else None,
            "bm25_score": bm["score"] if bm else None,
            "n_paths": n_paths,
            "min_rank": min(ranks),
            "max_raw": max(raw_scores),
            "rrf": sum(1.0 / (RRF_K + rank) for rank in ranks),
        }
        candidates.append(candidate)

    # 排序键：
    #   rrf   —— 标准 RRF。融合分第一优先；后三键只在融合分完全相等时破并列。
    #            原始分不参与排序：余弦 ∈[-1,1] 与 BM25 无上限不是同一量纲，
    #            直接比大小等于给 BM25 无穷权重（q08 就是靠这个偏置才“修好”的）。
    #   count —— 消融用旧版“共识优先”：多路命中 > 最好名次 > 最高原始分 > id。
    if fusion == "rrf":
        candidates.sort(
            key=lambda c: (
                -round(c["rrf"], 9),
                -c["n_paths"],
                c["min_rank"],
                c["id"],
            )
        )
    elif fusion == "count":
        candidates.sort(
            key=lambda c: (-c["n_paths"], c["min_rank"], -c["max_raw"], c["id"])
        )
    else:
        raise SystemExit(f"未知 fusion 模式：{fusion}")
    return candidates


# ---- 路由：编号类查询走 BM25 单路 ----
# 编号（6.2.3、第 9 章）是纯符号，向量对“符号”没有语义信息，
# 它的 rank1 只是噪声；RRF 等权把噪声当有效投票，把 gold 挤下去。
# 这里按题面判断：命中编号就走 BM25 单路，其余仍走 hybrid。
NUMBER_QUERY_RE = re.compile(r"\d+\.\d+")
CHAPTER_QUERY_RE = re.compile(r"第\s*\d+\s*章")


def is_number_query(question: str) -> bool:
    """题面里出现小节编号（6.2.3）或章节号（第 9 章）就返回 True。"""
    text = str(question or "")
    return bool(NUMBER_QUERY_RE.search(text) or CHAPTER_QUERY_RE.search(text))


def build_bm25_candidates(
    question: str,
    chunk_sections: dict[str, str],
    bm25_index: bm25.BM25Index,
) -> list[dict]:
    """BM25 单路候选，保持 BM25 名次顺序。"""
    candidates: list[dict] = []
    for rank, (chunk_id, section, raw_score) in enumerate(
        bm25_index.search(question, TOP_K_CANDIDATES), 1
    ):
        if raw_score <= 0:
            continue
        cid = str(chunk_id)
        candidates.append(
            {
                "id": cid,
                "section": chunk_sections.get(cid, section),
                "vector_rank": None,
                "bm25_rank": rank,
                "vector_score": None,
                "bm25_score": float(raw_score),
                "n_paths": 1,
                "min_rank": rank,
                "max_raw": float(raw_score),
                "rrf": 1.0 / (RRF_K + rank),
            }
        )
    return candidates


def route_candidates(
    question: str,
    query_vector: np.ndarray,
    embeddings: np.ndarray,
    chunk_ids: list[str],
    chunk_sections: dict[str, str],
    bm25_index: bm25.BM25Index,
    fusion: str,
    route: bool,
) -> tuple[list[dict], str]:
    """按题面决定走 BM25 单路还是 hybrid，返回候选和实际路由名。"""
    if route and is_number_query(question):
        return build_bm25_candidates(question, chunk_sections, bm25_index), "bm25"
    candidates = build_candidates(
        question,
        query_vector,
        embeddings,
        chunk_ids,
        chunk_sections,
        bm25_index,
        fusion=fusion,
    )
    return candidates, "hybrid"


def load_reranker(model_dir: Path, device: str = "cpu"):
    """离线加载交叉编码器；模型已在本地时禁止任何联网 HEAD。"""
    if not model_dir.is_dir():
        raise SystemExit(
            f"找不到精排模型目录：{_display(model_dir)}\n"
            "先下载：hf download BAAI/bge-reranker-base --local-dir models/bge-reranker-base"
        )
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from sentence_transformers import CrossEncoder

    try:
        return CrossEncoder(str(model_dir), max_length=512, device=device)
    except Exception as exc:  # noqa: BLE001 - 只对外暴露一句人话
        raise SystemExit(f"加载 CrossEncoder 失败：{exc}") from exc


SUBCHUNK_MAX_CHARS = 120


def split_subchunks(text: str, max_chars: int = SUBCHUNK_MAX_CHARS) -> list[str]:
    """把候选块切成句子级子块（<=max_chars），供更细粒度的精排打分。"""
    t = (text or "").replace("\r", "\n").strip()
    if not t:
        return []
    parts = [part.strip() for part in re.split(r"(?<=[。！？!?；;\n])", t) if part.strip()]
    out: list[str] = []
    buf = ""
    for part in parts:
        if len(buf) + len(part) <= max_chars:
            buf += part
            continue
        if buf:
            out.append(buf)
        while len(part) > max_chars:
            out.append(part[:max_chars])
            part = part[max_chars:]
        buf = part
    if buf:
        out.append(buf)
    return out

def rerank_candidates(
    question: str,
    candidates: list[dict],
    chunk_text_by_id: dict[str, str],
    model,
    top_in: int = RERANK_TOP_IN,
    top_out: int = RERANK_TOP_OUT,
    subchunk: bool = False,
) -> list[dict]:
    """用交叉编码器重排前 top_in 条，返回新的前 top_out 条。

    粗排（向量/BM25）是 query 和 chunk 各自编码、最后算一个分数（双塔），
    两者在编码时互相看不见；交叉编码器把 query 和 chunk 拼成一条序列
    过一遍 Transformer，能看见词级交互，所以判得更准，代价是必须逐对前向。
    因此它只适合在候选池已经收敛到 20 条之后使用。
    """
    head = candidates[:top_in]
    if not head:
        return []
    if subchunk:
        # 子块精排：把每个候选块切成句子级子块分别打分，块分取子块最高分
        sub_pairs: list[tuple[str, str]] = []
        owners: list[int] = []
        for idx, c in enumerate(head):
            for sub in split_subchunks(chunk_text_by_id.get(c["id"], "")):
                sub_pairs.append((question, sub))
                owners.append(idx)
        sub_scores = model.predict(sub_pairs, show_progress_bar=False) if sub_pairs else []
        best: dict[int, float] = {}
        for owner, score in zip(owners, sub_scores):
            val = float(score)
            if owner not in best or val > best[owner]:
                best[owner] = val
        scores = [best.get(i, float("-inf")) for i in range(len(head))]
    else:
        pairs = [(question, chunk_text_by_id.get(c["id"], "")) for c in head]
        scores = model.predict(pairs, show_progress_bar=False)

    rescored: list[dict] = []
    for pre_rank, (candidate, score) in enumerate(zip(head, scores), 1):
        item = dict(candidate)
        item["pre_rank"] = pre_rank
        item["rerank_score"] = float(score)
        rescored.append(item)
    # 同分时保留粗排顺序（pre_rank 升序），保证结果可复现。
    rescored.sort(key=lambda c: (-c["rerank_score"], c["pre_rank"]))
    return rescored[:top_out]


# ---- 选择层：节去重 / 子查询分解 ----
# 病根：一句话问"有什么区别"时，交叉编码器会奖励"两个词同框"的综述段
# （Adam 段同时提到 Momentum 与 AdaGrad、四种方法对比图、本章小结），
# 而单侧的定义段只命中一个词，分数被压低。两类补救：
#   1) 节去重：同一小节只保一条，把名额让给别的小节（治"同节重复吃名额"）；
#   2) 分解：把对比题拆成两条定义型子查询分别检索（治"综述段压过定义段"）。
def dedup_candidates(candidates: list[dict], k: int = RERANK_TOP_OUT) -> list[dict]:
    """按顺序取 k 个不同小节的块，同一小节只保第一条。"""
    picked: list[dict] = []
    seen: set[str] = set()
    for candidate in candidates:
        section = str(candidate.get("section") or "")
        if section in seen:
            continue
        picked.append(candidate)
        seen.add(section)
        if len(picked) >= k:
            break
    return picked


def parent_child_select(
    candidates: list[dict],
    k: int = TOP_K_EVAL,
    per_section: int = 2,
) -> list[dict]:
    """父子块选择：父=小节，子=块。

    候选已按分数降序。先按父节名次排序（该节最高分块的名次），
    再依次展开每个父节的子块：每个父节最多取 per_section 块，凑满 k 条。
    与 dedup_candidates 的区别：dedup 每节只给 1 个名额，这里允许
    同一节贡献多块，但父节之间仍按最好子块排先后。
    """
    groups: dict[str, list[dict]] = {}
    order: list[str] = []
    for candidate in candidates:
        section = str(candidate.get("section") or "")
        if section not in groups:
            groups[section] = []
            order.append(section)
        if len(groups[section]) < per_section:
            groups[section].append(candidate)
    picked: list[dict] = []
    for section in order:
        for candidate in groups[section]:
            picked.append(candidate)
            if len(picked) >= k:
                return picked
    return picked


def merge_pools(pools: list[list[dict]]) -> list[dict]:
    """把若干子查询的候选池按 id 去重合并，保持首次出现顺序。"""
    merged: list[dict] = []
    seen: set[str] = set()
    for pool in pools:
        for candidate in pool:
            cid = str(candidate["id"])
            if cid in seen:
                continue
            seen.add(cid)
            merged.append(dict(candidate))
    return merged


def fuse_ranked(pools: list[list[dict]], k: int = RRF_K) -> list[dict]:
    """对多个“已排好序的候选池”做 RRF 融合（合并名次，而不是简单拼接）。

    与 merge_pools 的区别：merge_pools 只去重、保持首次出现顺序（供 decomp 用）；
    这里按“在每个池里的名次”累加 1/(k+rank)，重新排序，用于双路检索融合。
    """
    scores: dict[str, float] = {}
    best: dict[str, dict] = {}
    first_rank: dict[str, int] = {}
    for pool in pools:
        for rank, candidate in enumerate(pool, 1):
            cid = str(candidate["id"])
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            first_rank[cid] = min(first_rank.get(cid, rank), rank)
            if cid not in best:
                best[cid] = dict(candidate)
    order = sorted(scores, key=lambda cid: (-round(scores[cid], 9), first_rank[cid], cid))
    merged = []
    for cid in order:
        item = best[cid]
        item["rrf"] = scores[cid]
        merged.append(item)
    return merged


def decomp_select(
    question: str,
    subs: list[str],
    merged: list[dict],
    chunk_text_by_id: dict[str, str],
    model,
    dedup_sections: bool,
    k: int = RERANK_TOP_OUT,
) -> list[dict]:
    """每条子查询各保 1 条最相关块，剩余名额按"各子查询里的最高分"填满。"""
    pairs: list[tuple[str, str]] = []
    index: list[tuple[int, str]] = []
    for si, sub in enumerate(subs):
        for candidate in merged:
            pairs.append((sub, chunk_text_by_id.get(str(candidate["id"]), "")))
            index.append((si, str(candidate["id"])))
    scores = model.predict(pairs, show_progress_bar=False) if pairs else []
    by_id_sub: dict[tuple[int, str], float] = {
        key: float(score) for key, score in zip(index, scores)
    }
    best_by_id: dict[str, float] = {}
    for (_si, cid), score in by_id_sub.items():
        best_by_id[cid] = max(best_by_id.get(cid, -1e9), score)

    picked: list[dict] = []
    chosen: set[str] = set()
    for si, _sub in enumerate(subs):
        ranked = sorted(
            (c for c in merged if str(c["id"]) not in chosen),
            key=lambda c: -by_id_sub.get((si, str(c["id"])), -1e9),
        )
        for candidate in ranked:
            section = str(candidate.get("section") or "")
            if dedup_sections and section in {p["section"] for p in picked}:
                continue
            item = dict(candidate)
            item["rerank_score"] = by_id_sub[(si, str(candidate["id"]))]
            item["from_sub"] = si
            picked.append(item)
            chosen.add(str(candidate["id"]))
            break

    rest = sorted(
        (c for c in merged if str(c["id"]) not in chosen),
        key=lambda c: -best_by_id.get(str(c["id"]), -1e9),
    )
    for candidate in rest:
        if len(picked) >= k:
            break
        section = str(candidate.get("section") or "")
        if dedup_sections and section in {p["section"] for p in picked}:
            continue
        item = dict(candidate)
        item["rerank_score"] = best_by_id.get(str(candidate["id"]), 0.0)
        item["from_sub"] = -1
        picked.append(item)
    return picked[:k]


def evaluate(
    chunks: list[dict],
    chunk_ids: list[str],
    embeddings: np.ndarray,
    chunk_sections: dict[str, str],
    questions: list[dict],
    query_vectors: np.ndarray,
    bm25_index: bm25.BM25Index,
    fusion: str = "rrf",
    route: bool = False,
    rerank_model=None,
    rerank_in: int = RERANK_TOP_IN,
    dedup: bool = False,
    parent_child: bool = False,
    pc_per_section: int = 2,
    decomp: bool = False,
    search_texts: list[str] | None = None,
    dual_texts: list[str] | None = None,
    dual_terms: list[str] | None = None,
    subchunk: bool = False,
    actions: list[str] | None = None,
) -> tuple[dict, dict[str, list[dict]]]:
    """对全部问题检索并计算指标，返回 payload 和每题候选。"""
    n = len(questions)
    if query_vectors.ndim != 2 or query_vectors.shape[0] != n:
        raise SystemExit(f"query 向量形状异常：{query_vectors.shape}，期望 {n} 行")
    if query_vectors.shape[1] != embeddings.shape[1]:
        raise SystemExit(
            f"query 维度 {query_vectors.shape[1]} 与索引维度 {embeddings.shape[1]} 不一致"
        )

    results: list[dict] = []
    candidates_by_qid: dict[str, list[dict]] = {}
    chunk_text_by_id = {str(c["id"]): str(c.get("text") or "") for c in chunks}

    for i, question in enumerate(questions):
        qid = question["qid"]
        gold_set = {bm25.normalize_section(g) for g in question["gold_sections"]}
        q_text = search_texts[i] if search_texts else question["question"]
        action = actions[i] if actions else None
        if action == "single_bm25":
            candidates = build_bm25_candidates(q_text, chunk_sections, bm25_index)
            route_used = "bm25"
        else:
            candidates, route_used = route_candidates(
                q_text,
                query_vectors[i],
                embeddings,
                chunk_ids,
                chunk_sections,
                bm25_index,
                fusion,
                route,
            )
        reranked = False
        selection = "route"
        if dual_texts is not None and route_used == "hybrid" and (action is None or action == "dual"):
            # 第二路：改写句走向量、关键词走 BM25；两路各自 RRF 后再融合
            d_text = dual_texts[i] or q_text
            d_terms = dual_terms[i] if dual_terms else ""
            d_vector = embed.encode_texts([d_text], is_query=True)[0]
            pool2 = build_candidates(
                d_text,
                d_vector,
                embeddings,
                chunk_ids,
                chunk_sections,
                bm25_index,
                fusion=fusion,
                bm25_query=d_terms or d_text,
            )
            candidates = fuse_ranked([candidates, pool2])
            selection = "dual"
        subs_used: list[str] = []
        if rerank_model is not None and route_used == "hybrid":
            # dedup/decomp 需要更多候选做选择，所以精排先留 20 条，选择完再截 5。
            candidates = rerank_candidates(
                q_text,
                candidates,
                chunk_text_by_id,
                rerank_model,
                rerank_in,
                top_out=rerank_in if (dedup or parent_child or decomp) else RERANK_TOP_OUT,
                subchunk=subchunk,
            )
            reranked = True
            selection = "rerank"

        if decomp and reranked:
            subs_used = decompose.build_subqueries(question["question"])
            if subs_used:
                sub_vectors = embed.encode_texts(subs_used, is_query=True)
                pools = [
                    build_candidates(
                        sub,
                        vector,
                        embeddings,
                        chunk_ids,
                        chunk_sections,
                        bm25_index,
                        fusion=fusion,
                    )
                    for sub, vector in zip(subs_used, sub_vectors)
                ]
                picked = decomp_select(
                    question["question"],
                    subs_used,
                    merge_pools(pools),
                    chunk_text_by_id,
                    rerank_model,
                    dedup_sections=dedup,
                )
                if picked:
                    candidates = picked
                    selection = "decomp+dedup" if dedup else "decomp"

        if dedup and selection == "rerank":
            candidates = dedup_candidates(candidates, TOP_K_EVAL)
            selection = "dedup"

        if parent_child and route_used == "hybrid" and selection in ("route", "dual", "rerank"):
            candidates = parent_child_select(candidates, TOP_K_EVAL, pc_per_section)
            selection = "parent_child"

        candidates_by_qid[qid] = candidates

        hit_rank = None
        top5: list[dict] = []
        for rank, candidate in enumerate(candidates[:TOP_K_EVAL], 1):
            top5.append(
                {
                    "rank": rank,
                    "id": candidate["id"],
                    "section": candidate["section"],
                    # pre_rank：进精排之前的名次（1..rerank_in）；没走精排时为 None
                    "pre_rank": candidate.get("pre_rank"),
                    # rerank_score：交叉编码器给 (query, chunk) 的打分；没走精排时为 None
                    "rerank_score": (
                        round(float(candidate["rerank_score"]), 6)
                        if candidate.get("rerank_score") is not None
                        else None
                    ),
                    # hybrid 的 rrf 是排序键，必然单调不增；
                    # BM25 单路用原始 BM25 分；count 模式只作对照。
                    "score": round(
                        candidate["rerank_score"]
                        if candidate.get("rerank_score") is not None
                        else candidate["bm25_score"]
                        if route_used == "bm25"
                        else candidate["rrf"],
                        6,
                    ),
                }
            )
            if hit_rank is None and candidate["section"] in gold_set:
                hit_rank = rank

        if fusion == "rrf" and route_used == "hybrid" and not reranked and not parent_child:
            scores = [item["score"] for item in top5]
            if any(a < b for a, b in zip(scores, scores[1:])):
                raise AssertionError(f"{qid} 的 top5 score 不单调（rrf 模式）：{scores}")

        results.append(
            {
                "qid": qid,
                "type": question["type"],
                "question": question["question"],
                "search_text": q_text if search_texts else None,
                "gold_sections": question["gold_sections"],
                "route": route_used,
                "router_action": action,
                "reranked": reranked,
                "selection": selection,
                "subs": subs_used,
                "hit_rank": hit_rank,
                "top5": top5,
            }
        )

    summary = bm25._metrics(results)
    by_type: dict[str, dict] = {}
    for question in questions:
        qtype = question["type"]
        if qtype not in by_type:
            by_type[qtype] = bm25._metrics([r for r in results if r["type"] == qtype])
    summary["by_type"] = by_type

    assert summary["hit@1"] <= summary["hit@3"] <= summary["hit@5"]
    return {"summary": summary, "results": results}, candidates_by_qid


def print_summary(summary: dict) -> None:
    """打印 overall 和 by_type 指标（Hit/MRR 之外带 Coverage 与 AllGold）。"""
    head = (
        f"  {'group':<10} {'n':>3} {'Hit@1':>7} {'Hit@3':>7} {'Hit@5':>7} "
        f"{'MRR@5':>7} {'Cov@5':>7} {'All@5':>7}"
    )
    print("summary")
    print(head)

    def line(name: str, m: dict) -> str:
        return (
            f"  {name:<10} {m['n']:>3} "
            f"{m['hit@1']:>7.4f} {m['hit@3']:>7.4f} {m['hit@5']:>7.4f} "
            f"{m['mrr@5']:>7.4f} {m.get('coverage@5', 0.0):>7.4f} "
            f"{m.get('all_gold@5', 0.0):>7.4f}"
        )

    print(line("overall", summary))
    for qtype, m in summary["by_type"].items():
        print(line(qtype, m))


def _rank_text(value: int | None) -> str:
    return "-" if value is None else str(value)


def _delta_label(bm_rank: int | None, hy_rank: int | None) -> str:
    if bm_rank is None and hy_rank is None:
        return "none"
    if bm_rank is None:
        return "new"
    if hy_rank is None:
        return "lost"
    if hy_rank < bm_rank:
        return "better"
    if hy_rank > bm_rank:
        return "worse"
    return "same"


def _top1_text(row: dict) -> str:
    if not row["top5"]:
        return "-"
    item = row["top5"][0]
    return f"{item['section'] or '—'}/{item['id']}/{item['score']:.4f}"


def print_diff(
    payload: dict,
    bm25_payload: dict,
    candidates_by_qid: dict[str, list[dict]],
) -> None:
    """打印每一题相对 BM25 的 hit_rank 和 top1 变化。"""
    bm25_by_qid = {row["qid"]: row for row in bm25_payload["results"]}

    print("\n逐题 diff（BM25 -> hybrid）")
    print("qid  type       bm25  hybrid  delta   bm25_top1 -> hybrid_top1")
    for row in payload["results"]:
        qid = row["qid"]
        bm = bm25_by_qid.get(qid)
        bm_rank = bm["hit_rank"] if bm else None
        hy_rank = row["hit_rank"]
        bm_top1 = _top1_text(bm) if bm else "-"
        hy_top1 = _top1_text(row)
        print(
            f"{qid:<4} {row['type']:<9} {_rank_text(bm_rank):>4}  "
            f"{_rank_text(hy_rank):>6}  {_delta_label(bm_rank, hy_rank):<6}  "
            f"{bm_top1} -> {hy_top1}"
        )

    # 变错题（BM25 命中，hybrid 变差或丢失）逐题给一句解释。
    regressions: list[dict] = []
    for row in payload["results"]:
        bm = bm25_by_qid.get(row["qid"])
        bm_rank = bm["hit_rank"] if bm else None
        if bm_rank is not None and (row["hit_rank"] is None or row["hit_rank"] > bm_rank):
            regressions.append(row)

    if not regressions:
        print("\n变错题：无")
        return

    print("\n变错题解释：")
    for row in regressions:
        qid = row["qid"]
        candidates = candidates_by_qid[qid]
        gold_set = {bm25.normalize_section(g) for g in row["gold_sections"]}
        gold = next((c for c in candidates if c["section"] in gold_set), None)
        if gold is None:
            print(
                f"  {qid}: gold={','.join(row['gold_sections'])} 未进候选池"
                "（向量未进 top10，或 BM25 非正/未进 top10），hybrid 无法命中。"
            )
            continue

        gold_rank = next(
            idx for idx, c in enumerate(candidates, 1) if c["id"] == gold["id"]
        )
        gold_bm_rank = bm25_by_qid[qid]["hit_rank"]
        print(
            f"  {qid}: gold={','.join(row['gold_sections'])} 在 hybrid 第 {gold_rank}，"
            f"BM25 第 {_rank_text(gold_bm_rank)}；"
            f"候选 v={_rank_text(gold['vector_rank'])}/b={_rank_text(gold['bm25_rank'])}，"
            f"n_paths={gold['n_paths']}，min_rank={gold['min_rank']}，"
            f"max_raw={gold['max_raw']:.4f}，rrf={gold['rrf']:.4f}。"
        )


def _group_by(candidates: list[dict], key_func) -> list[list[tuple[int, dict]]]:
    groups: dict[object, list[tuple[int, dict]]] = {}
    for rank, candidate in enumerate(candidates, 1):
        groups.setdefault(key_func(candidate), []).append((rank, candidate))
    return [group for group in groups.values() if len(group) > 1]


def print_ties(
    payload: dict, candidates_by_qid: dict[str, list[dict]], fusion: str
) -> None:
    """打印排序键完全并列的 qid（最后才由 id 破并列）。

    rrf 模式下并列就是融合分相等（1/61 这类值会重复出现），必须列出；
    count 模式下并列是 (n_paths, min_rank, max_raw) 全相等。
    """
    if fusion == "rrf":
        print("\n所有并列 qid（按 round(rrf, 9) 判断；id 只做最终破并列）：")
        key_func = lambda c: round(c["rrf"], 9)  # noqa: E731
    else:
        print("\n所有并列 qid（按 -n_paths, min_rank, -max_raw 判断；id 只做最终破并列）：")
        key_func = lambda c: (c["n_paths"], c["min_rank"], c["max_raw"])  # noqa: E731
    found = False

    for row in payload["results"]:
        qid = row["qid"]
        candidates = candidates_by_qid[qid]
        sort_ties = _group_by(candidates, key_func)
        if not sort_ties:
            continue

        found = True
        for group in sort_ties:
            ranks = "/".join(str(rank) for rank, _ in group)
            ids = ", ".join(candidate["id"] for _, candidate in group)
            first = group[0][1]
            if fusion == "rrf":
                detail = f"rrf={first['rrf']:.9f}"
            else:
                detail = (
                    f"n_paths={first['n_paths']}, min_rank={first['min_rank']}, "
                    f"max_raw={first['max_raw']:.6f}"
                )
            print(f"  {qid} 排序键并列: ranks={ranks} ids={ids} ({detail})")

    if not found:
        print("  无")


def print_top5(qid: str, payload: dict, candidates_by_qid: dict[str, list[dict]]) -> None:
    """打印指定题的 top5，并展开排序键的每个分量。"""
    row = next((r for r in payload["results"] if r["qid"] == qid), None)
    if row is None:
        print(f"\n{qid}：题目不存在")
        return

    candidates = candidates_by_qid[qid]
    print(f"\n{qid} top5：{row['question']}")
    print(
        "rank | id | section | n_paths | v_rank | b_rank | "
        "v_score | b_score | max_raw | rrf"
    )
    for rank, candidate in enumerate(candidates[:TOP_K_EVAL], 1):
        v_score = "-" if candidate["vector_score"] is None else f"{candidate['vector_score']:.4f}"
        b_score = "-" if candidate["bm25_score"] is None else f"{candidate['bm25_score']:.4f}"
        print(
            f"{rank} | {candidate['id']} | {candidate['section'] or '—'} | "
            f"{candidate['n_paths']} | {_rank_text(candidate['vector_rank'])} | "
            f"{_rank_text(candidate['bm25_rank'])} | {v_score} | {b_score} | "
            f"{candidate['max_raw']:.4f} | {candidate['rrf']:.4f}"
        )


def print_acceptance(summary: dict, bm25_summary: dict) -> None:
    """打印阶段 2 约定的验收项。"""
    by_type = summary["by_type"]
    type_counts = {qtype: by_type.get(qtype, {}).get("n", 0) for qtype in ("term", "semantic", "number", "compare")}
    checks = [
        ("n=20", summary["n"] == 20, f"n={summary['n']}"),
        ("四类各 5", all(count == 5 for count in type_counts.values()), str(type_counts)),
        ("overall Hit@5 >= 0.95", summary["hit@5"] >= 0.95, f"{summary['hit@5']:.4f}"),
        (
            "overall Hit@5 >= BM25",
            summary["hit@5"] >= bm25_summary["hit@5"],
            f"{summary['hit@5']:.4f} >= {bm25_summary['hit@5']:.4f}",
        ),
        (
            "number Hit@1 == 1.0",
            by_type.get("number", {}).get("hit@1", 0.0) == 1.0,
            f"{by_type.get('number', {}).get('hit@1', 0.0):.4f}",
        ),
        (
            "compare MRR@5 >= 0.87",
            by_type.get("compare", {}).get("mrr@5", 0.0) >= 0.87,
            f"{by_type.get('compare', {}).get('mrr@5', 0.0):.4f}",
        ),
    ]

    if summary["n"] != 20:
        print(f"\n验收：本次 n={summary['n']}（非 20 题集），20 题验收项跳过。")
        return

    print("\n验收：")
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  ({detail})")
    if not all(ok for _, ok, _ in checks):
        print("验收未通过：按约定停止，未调参。")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="向量 + BM25 融合检索")
    parser.add_argument(
        "--fusion",
        choices=("rrf", "count"),
        default="rrf",
        help="融合排序键：rrf=标准 RRF（默认），count=旧版共识优先（消融）",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=QUESTIONS_PATH,
        help=f"评测集路径，默认 {_display(QUESTIONS_PATH)}",
    )
    parser.add_argument(
        "--route",
        action="store_true",
        help="编号类查询（6.2.3、第 9 章）改走 BM25 单路，其余仍走 hybrid",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="输出路径，默认 out/eval_hybrid_<fusion>.json（--route 时为 eval_hybrid_route.json）",
    )
    parser.add_argument(
        "--router",
        action="store_true",
        help="LLM 三动作动态路由：single_bm25 / dual / original（需 DEEPSEEK_API_KEY，有缓存）",
    )
    parser.add_argument(
        "--router-model",
        default=None,
        help="路由器用的模型（默认 router.DEFAULT_MODEL，即 deepseek-chat）",
    )
    parser.add_argument(
        "--router-cache",
        type=Path,
        default=None,
        help="路由缓存路径，默认 out/router_cache.json",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help=f"对 hybrid 路由的前 {RERANK_TOP_IN} 条候选做精排，只留前 {RERANK_TOP_OUT} 条",
    )
    parser.add_argument(
        "--rerank-model",
        type=Path,
        default=RERANK_MODEL_DIR,
        help=f"精排模型目录，默认 {_display(RERANK_MODEL_DIR)}",
    )
    parser.add_argument(
        "--rerank-device",
        default="cpu",
        choices=("cpu", "cuda"),
        help="精排设备，默认 cpu（不抢显存，方便和别的任务共存）",
    )
    parser.add_argument(
        "--rerank-in",
        type=int,
        default=RERANK_TOP_IN,
        help=f"送进精排的候选数，默认 {RERANK_TOP_IN}",
    )
    parser.add_argument(
        "--dedup",
        action="store_true",
        help="节去重：精排后同一小节只保一条，直到凑满 5 条不同小节",
    )
    parser.add_argument(
        "--parent-child",
        action="store_true",
        help="父子块（父=小节、子=块）：按父节名次展开，每节最多取 --pc-per-section 块，凑满 5 条；与 --dedup 互斥",
    )
    parser.add_argument(
        "--pc-per-section",
        type=int,
        default=2,
        help="父子块选择时每个小节最多取几个块，默认 2",
    )
    parser.add_argument(
        "--subchunk",
        action="store_true",
        help="子块精排：把候选块切成句子级子块分别打分，块分取子块最高分（更细粒度）",
    )
    parser.add_argument(
        "--decomp",
        action="store_true",
        help="子查询分解：comparison 类拆成两条定义型子查询分别检索后合并",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K_CANDIDATES,
        help=f"每路粗排取多少条候选（默认 {TOP_K_CANDIDATES}），做池子大小对比时调大",
    )
    parser.add_argument(
        "--rewrite",
        action="store_true",
        help="检索前用 LLM 把口语化问题改写成术语，改写只用于检索，评测仍按原题号判分",
    )
    parser.add_argument(
        "--rewrite-model",
        default=None,
        help="改写用的模型（默认取 rewrite.DEFAULT_MODEL，即 deepseek-chat）",
    )
    parser.add_argument(
        "--dual",
        action="store_true",
        help="双路检索：原句一路 + (改写句向量, 关键词BM25) 一路，两路 RRF 后再融合",
    )
    parser.add_argument(
        "--dual-no-terms",
        action="store_true",
        help="双路对照：改写句那路不进术语，只用改写句本身做向量+BM25",
    )
    parser.add_argument(
        "--rewrite-gate",
        action="store_true",
        help="分流：只改判定为口语的问题，其余原样检索（实测不分流净收益为负）",
    )
    parser.add_argument(
        "--rewrite-gate-mode",
        choices=("keywords", "semantic"),
        default="keywords",
        help="分流判据：keywords=口语线索词表（旧），semantic=句向量语义路由（新）",
    )
    parser.add_argument(
        "--rewrite-style",
        choices=("keywords", "append", "dual"),
        default="keywords",
        help="改写风格：keywords=整句改写成关键词串（默认），append=保留原句并追加术语",
    )
    parser.add_argument(
        "--rewrite-cache",
        type=Path,
        default=None,
        help="改写缓存路径，默认 out/rewrite_cache.json（同一问题不重复请求）",
    )
    return parser.parse_args()


def main() -> None:
    global TOP_K_CANDIDATES
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    args = parse_args()
    if args.dedup and args.parent_child:
        raise SystemExit("--dedup 与 --parent-child 互斥，二选一")
    TOP_K_CANDIDATES = args.top_k
    chunks, chunk_ids, embeddings, chunk_sections = load_index_data()
    questions = bm25.load_questions(args.questions)
    if args.router and args.dual:
        raise SystemExit("--router 与 --dual 互斥：dual 由路由器按题决定，不能所有题强制双路")
    actions: list[str] | None = None
    if args.router:
        questions = router.apply_router(
            questions,
            model=args.router_model or router.DEFAULT_MODEL,
            cache_path=args.router_cache or router.CACHE_PATH,
        )
        actions = [q["router_action"] for q in questions]
    if args.rewrite or args.dual or args.router:  # 改写只影响检索文本，不动 question 本身，旧 json 仍可比
        questions = rewrite.apply_rewrite(
            questions,
            model=args.rewrite_model or rewrite.DEFAULT_MODEL,
            cache_path=args.rewrite_cache
            or (
                rewrite.CACHE_PATH.with_name("rewrite_cache_dual.json")
                if (args.dual or args.router)
                else rewrite.CACHE_PATH.with_name("rewrite_cache_append.json")
                if args.rewrite_style == "append"
                else rewrite.CACHE_PATH
            ),
            style="dual" if (args.dual or args.router) else args.rewrite_style,
            gate=(args.rewrite_gate_mode if args.rewrite_gate else False),
        )
    bm25_payload = load_bm25_payload()
    bm25_index = bm25.BM25Index(chunks)
    if args.out is not None:
        output_path = args.out
    else:
        suffix = ""
        if args.rewrite:
            suffix += "_rewrite"
        if args.dual:
            suffix += "_dual"
        if args.router:
            suffix += "_router"
        if args.dual_no_terms:
            suffix += "_noterms"
        if args.dedup:
            suffix += "_dedup"
        if args.parent_child:
            suffix += f"_pc{args.pc_per_section}"
        if args.decomp:
            suffix += "_decomp"
        if args.subchunk:
            suffix += "_sub"
        if args.rerank:
            base = "eval_hybrid_route_rerank" if args.route else "eval_hybrid_rrf_rerank"
            output_path = OUT_DIR / f"{base}{suffix}.json"
        elif args.route:
            output_path = OUT_DIR / f"eval_hybrid_route{suffix}.json"
        elif suffix:
            output_path = OUT_DIR / f"eval_hybrid_{args.fusion}{suffix}.json"
        else:
            output_path = DEFAULT_OUTPUT[args.fusion]

    print(
        f"模型：{embed.MODEL_NAME}  |  chunks={len(chunks)}  "
        f"|  questions={len(questions)}  |  每路候选={TOP_K_CANDIDATES}  "
        f"|  fusion={args.fusion}  |  route={'on' if args.route else 'off'}  "
        f"|  rerank={'on' if args.rerank else 'off'}  "
        f"|  dedup={'on' if args.dedup else 'off'}  "
        f"|  pc={'on' if args.parent_child else 'off'}  "
        f"|  decomp={'on' if args.decomp else 'off'}  "
        f"|  rewrite={'on' if args.rewrite else 'off'}"
        + (f"({args.rewrite_style})" if args.rewrite else "")
        + (f"|gate={args.rewrite_gate_mode}" if args.rewrite_gate else "")
    )

    rerank_model = None
    if args.rerank:
        t_load = time.perf_counter()
        rerank_model = load_reranker(args.rerank_model, args.rerank_device)
        print(
            f"精排模型已加载（{args.rerank_device}，{time.perf_counter() - t_load:.1f}s）："
            f"{_display(args.rerank_model)}  |  取前 {args.rerank_in} 条重排，留前 {RERANK_TOP_OUT} 条"
        )
    t_start = time.perf_counter()

    search_texts = (
        [q.get("search_text") or q["question"] for q in questions]
        if (args.rewrite and not args.dual)
        else None
    )
    dual_texts = [q.get("search_text") or q["question"] for q in questions] if (args.dual or args.router) else None
    dual_terms = [q.get("dual_terms", "") for q in questions] if (args.dual or args.router) else None
    if (args.dual or args.router) and args.dual_no_terms:
        dual_terms = [""] * len(questions)  # 空串 -> 该路 BM25 回落到改写句文本
    query_vectors = embed.encode_texts(
        search_texts or [q["question"] for q in questions],
        is_query=True,
    )
    payload, candidates_by_qid = evaluate(
        chunks,
        chunk_ids,
        embeddings,
        chunk_sections,
        questions,
        query_vectors,
        bm25_index,
        fusion=args.fusion,
        route=args.route,
        rerank_model=rerank_model,
        rerank_in=args.rerank_in,
        dedup=args.dedup,
        parent_child=args.parent_child,
        pc_per_section=args.pc_per_section,
        decomp=args.decomp,
        search_texts=search_texts,
        dual_texts=dual_texts,
        dual_terms=dual_terms,
        subchunk=args.subchunk,
        actions=actions,
    )

    elapsed = time.perf_counter() - t_start
    print(
        f"检索耗时：{elapsed:.2f}s（{len(questions)} 题，"
        f"平均 {elapsed * 1000 / len(questions):.0f}ms/题）"
    )

    print_summary(payload["summary"])
    if args.router:
        from collections import Counter
        dist = Counter(row.get("router_action") for row in payload["results"])
        print(f"\nLLM 路由动作分布：{dict(dist)}")
    if args.route:
        routed = [row["qid"] for row in payload["results"] if row.get("route") == "bm25"]
        print(
            f"\n路由：{len(routed)}/{len(payload['results'])} 题走 BM25 单路 -> "
            f"{', '.join(routed) if routed else '无'}"
        )
    print_diff(payload, bm25_payload, candidates_by_qid)
    print_ties(payload, candidates_by_qid, args.fusion)
    known = {row["qid"] for row in payload["results"]}
    for qid in ("q08", "q11", "d09", "d11"):
        if qid in known:
            print_top5(qid, payload, candidates_by_qid)
    print_acceptance(payload["summary"], bm25_payload["summary"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\n已写入：{_display(output_path)}")


if __name__ == "__main__":
    main()
