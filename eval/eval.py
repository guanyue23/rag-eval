# eval.py —— 向量检索基线指标（Hit@1/3/5、MRR@5）
#
# 用法：
#   python eval/eval.py
#
# 读取：
#   out/chunks.jsonl、out/chunk_ids.json、out/embeddings.npy
#   eval/questions_v6.jsonl
# 输出：
#   out/eval_embed.json
#
# 编码复用 src/embed.py 的 encode_texts()，20 个 query 一次批量编码；
# 模型在进程内只加载一次。
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
ROOT = EVAL_DIR.parent
SRC_DIR = ROOT / "src"
# 直接运行 python eval/eval.py 时，sys.path[0] 是 eval/，这里把 src/ 加进来
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import embed  # noqa: E402  （必须在 sys.path 调整之后导入）

OUT_DIR = ROOT / "out"
CHUNKS_PATH = OUT_DIR / "chunks.jsonl"
EMBEDDINGS_PATH = OUT_DIR / "embeddings.npy"
CHUNK_IDS_PATH = OUT_DIR / "chunk_ids.json"
QUESTIONS_PATH = EVAL_DIR / "questions_v6.jsonl"
OUTPUT_PATH = OUT_DIR / "eval_embed.json"
TOP_K = 5
SECTION_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)")


def _display(path: Path) -> str:
    """优先显示相对项目根目录的路径。"""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def load_jsonl(path: Path) -> list[dict]:
    """读取 JSONL；空行跳过，每条必须是 JSON 对象。"""
    if not path.is_file():
        raise SystemExit(f"找不到 {_display(path)}")

    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{_display(path)}:{lineno} 不是合法 JSON：{exc}") from exc
            if not isinstance(row, dict):
                raise SystemExit(f"{_display(path)}:{lineno} 应该是 JSON 对象")
            rows.append(row)

    if not rows:
        raise SystemExit(f"{_display(path)} 为空")
    return rows


def normalize_section(value: object) -> str:
    """把 '6.1.2 关于……' 归一化成 '6.1.2'；无编号返回空串。"""
    match = SECTION_RE.match(str(value or ""))
    return match.group(1) if match else ""


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    """读取并校验 questions_v6.jsonl。"""
    questions: list[dict] = []
    seen: set[str] = set()

    for idx, row in enumerate(load_jsonl(path), 1):
        qid = str(row.get("qid") or "").strip()
        qtype = str(row.get("type") or "").strip()
        question = str(row.get("question") or "").strip()
        gold_raw = row.get("gold_sections")

        if not qid or not qtype or not question:
            raise SystemExit(f"{_display(path)} 第 {idx} 条缺少 qid/type/question")
        if qid in seen:
            raise SystemExit(f"{_display(path)} 出现重复 qid：{qid}")
        if not isinstance(gold_raw, list) or not gold_raw:
            raise SystemExit(f"{_display(path)} 中 {qid} 的 gold_sections 必须是非空列表")

        gold_sections = [str(x).strip() for x in gold_raw]
        if any(not x for x in gold_sections):
            raise SystemExit(f"{_display(path)} 中 {qid} 的 gold_sections 含空值")
        if any(not normalize_section(x) for x in gold_sections):
            raise SystemExit(f"{_display(path)} 中 {qid} 的 gold_sections 有无法归一化的 section")

        seen.add(qid)
        questions.append(
            {
                "qid": qid,
                "type": qtype,
                "question": question,
                "gold_sections": gold_sections,
            }
        )

    if not questions:
        raise SystemExit(f"{_display(path)} 中没有问题")
    return questions


def load_index_data() -> tuple[list[dict], list[str], np.ndarray]:
    """读取 chunks/ids/embeddings，并执行长度一致性断言。"""
    chunks = embed.load_chunks(CHUNKS_PATH)

    if not CHUNK_IDS_PATH.is_file():
        raise SystemExit(f"找不到 {_display(CHUNK_IDS_PATH)}，请先运行 python src/embed.py --build")
    try:
        with CHUNK_IDS_PATH.open("r", encoding="utf-8") as fh:
            ids_raw = json.load(fh)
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

    # 题目要求：长度不一致立即退出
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

    return chunks, chunk_ids, embeddings.astype(np.float32, copy=False)


def _metrics(rows: list[dict]) -> dict:
    """对一组结果计算 n、Hit@1/3/5、MRR@5。"""
    n = len(rows)
    if n == 0:
        return {"n": 0, "hit@1": 0.0, "hit@3": 0.0, "hit@5": 0.0, "mrr@5": 0.0}

    def hit_at(k: int) -> float:
        return sum(1 for row in rows if row["hit_rank"] is not None and row["hit_rank"] <= k) / n

    mrr = sum(1.0 / row["hit_rank"] for row in rows if row["hit_rank"] is not None) / n
    return {
        "n": n,
        "hit@1": hit_at(1),
        "hit@3": hit_at(3),
        "hit@5": hit_at(5),
        "mrr@5": mrr,
    }


def evaluate(
    chunks: list[dict],
    chunk_ids: list[str],
    embeddings: np.ndarray,
    questions: list[dict],
    query_vectors: np.ndarray,
) -> dict:
    """计算全部指标并返回可 JSON 序列化的结果。"""
    n = len(questions)
    if query_vectors.ndim != 2 or query_vectors.shape[0] != n:
        raise SystemExit(f"query 向量形状异常：{query_vectors.shape}，期望 {n} 行")
    if query_vectors.shape[1] != embeddings.shape[1]:
        raise SystemExit(
            f"query 维度 {query_vectors.shape[1]} 与索引维度 {embeddings.shape[1]} 不一致"
        )

    chunk_by_id = {str(c["id"]): c for c in chunks}
    chunk_sections = [
        normalize_section(chunk_by_id[cid].get("section")) for cid in chunk_ids
    ]

    # embeddings 已 L2 归一化，query 也归一化，点积即余弦相似度
    scores = query_vectors @ embeddings.T
    if not np.isfinite(scores).all():
        raise SystemExit("相似度出现 NaN/Inf，请检查 embeddings.npy 或 query 编码结果")

    k = min(TOP_K, len(chunk_ids))
    # stable：同分时保持 chunk_ids 原顺序
    top_indices = np.argsort(-scores, axis=1, kind="stable")[:, :k]

    results: list[dict] = []
    for i, question in enumerate(questions):
        gold_set = {normalize_section(g) for g in question["gold_sections"]}
        hit_rank = None
        top5: list[dict] = []

        for rank, raw_idx in enumerate(top_indices[i], 1):
            idx = int(raw_idx)
            section = chunk_sections[idx]
            top5.append(
                {
                    "rank": rank,
                    "id": chunk_ids[idx],
                    "section": section,
                    "score": round(float(scores[i, idx]), 6),
                }
            )
            if hit_rank is None and section in gold_set:
                hit_rank = rank

        results.append(
            {
                "qid": question["qid"],
                "type": question["type"],
                "question": question["question"],
                "gold_sections": question["gold_sections"],
                "hit_rank": hit_rank,
                "top5": top5,
            }
        )

    summary = _metrics(results)
    by_type: dict[str, dict] = {}
    for question in questions:
        qtype = question["type"]
        if qtype not in by_type:
            by_type[qtype] = _metrics([r for r in results if r["type"] == qtype])
    summary["by_type"] = by_type

    assert summary["hit@1"] <= summary["hit@3"] <= summary["hit@5"]
    return {"summary": summary, "results": results}


def print_report(payload: dict) -> None:
    summary = payload["summary"]
    print(f"n={summary['n']}")
    print(
        f"Hit@1={summary['hit@1']:.4f}  "
        f"Hit@3={summary['hit@3']:.4f}  "
        f"Hit@5={summary['hit@5']:.4f}  "
        f"MRR@5={summary['mrr@5']:.4f}"
    )
    print("按 type 分组：")
    for qtype, m in summary["by_type"].items():
        print(
            f"  {qtype:<8} n={m['n']:<2} "
            f"Hit@1={m['hit@1']:.4f}  "
            f"Hit@3={m['hit@3']:.4f}  "
            f"Hit@5={m['hit@5']:.4f}  "
            f"MRR@5={m['mrr@5']:.4f}"
        )

    q01 = next((row for row in payload["results"] if row["qid"] == "q01"), None)
    if q01 is not None:
        print("\nq01 top5：")
        for item in q01["top5"]:
            section = item["section"] or "(无 section)"
            print(f"  {item['rank']}. {section:<10} {item['id']}  {item['score']:.4f}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    chunks, chunk_ids, embeddings = load_index_data()
    # 允许从命令行指定题集与输出，默认仍是 20 题训练集（保持旧行为）
    q_path = Path(sys.argv[1]) if len(sys.argv) > 1 else QUESTIONS_PATH
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else OUTPUT_PATH
    questions = load_questions(q_path)

    print(
        f"模型：{embed.MODEL_NAME}  |  chunks={len(chunks)}  "
        f"|  questions={len(questions)}"
    )

    # 20 个 query 一次性批量编码；encode_texts 内部复用同一个模型实例
    query_vectors = embed.encode_texts(
        [q["question"] for q in questions],
        is_query=True,
    )

    payload = evaluate(chunks, chunk_ids, embeddings, questions, query_vectors)

    print_report(payload)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\n已写入：{_display(out_path)}")


if __name__ == "__main__":
    main()
