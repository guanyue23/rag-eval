# bm25.py —— 阶段 1：BM25 单路检索与评测
#
# 用法：
#   python src/bm25.py
#
# 读取：
#   out/chunks.jsonl、eval/questions_v6.jsonl
# 输出：
#   out/eval_bm25.json
#
# 分词规则与步骤 0 一致：先抽取编号并加入 jieba 词典，再分词，
# 去掉纯标点/空白和停用词，英文统一小写。chunk 的 text 里保留了
# chapter/section 抬头，因此编号会进入索引，成为编号题的命中来源。
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import jieba

ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = ROOT / "out" / "chunks.jsonl"
QUESTIONS_PATH = ROOT / "eval" / "questions_v6.jsonl"
OUTPUT_PATH = ROOT / "out" / "eval_bm25.json"

K1 = 1.2
B = 0.75
TOP_K_RETRIEVE = 20
TOP_K_EVAL = 5

NUMBER_RE = re.compile(r"\d+(?:\.\d+)+")
SECTION_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)")
PUNCT_RE = re.compile(r"[\W_]+", re.UNICODE)

STOPWORDS = frozenset(
    "的 了 是 在 和 有 这 那 什么 怎么 讲 我们 你 我 他 它 可以 一个 "
    "就是 然后 所以 但是 因为 如果 不是 没有 时候 这个 那个".split()
)

# 同一进程里重复 add_word 同一个编号没有意义，缓存一下。
_ADDED_NUMBERS: set[str] = set()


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


def tokenize(text: str) -> list[str]:
    """按阶段 1 的规则分词。"""
    text = str(text or "")

    # a. 先抽出所有编号，确保 6.2.3 这类 token 不会被 jieba 拆开。
    for number in NUMBER_RE.findall(text):
        if number not in _ADDED_NUMBERS:
            jieba.add_word(number)
            _ADDED_NUMBERS.add(number)

    # b. jieba 分词；c/d/e. 过滤标点、空白、停用词，英文转小写。
    tokens: list[str] = []
    for raw_token in jieba.lcut(text):
        token = raw_token.strip().lower()
        if not token:
            continue
        if PUNCT_RE.fullmatch(token):
            continue
        if token in STOPWORDS:
            continue
        tokens.append(token)
    return tokens


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    """读取并校验 chunks.jsonl，只保留 BM25 需要的字段。"""
    chunks: list[dict] = []
    seen: set[str] = set()

    for idx, row in enumerate(load_jsonl(path), 1):
        chunk_id = str(row.get("id") or "").strip()
        text = str(row.get("text") or "")
        if not chunk_id or not text:
            raise SystemExit(f"{_display(path)} 第 {idx} 条缺少 id/text")
        if chunk_id in seen:
            raise SystemExit(f"{_display(path)} 出现重复 id：{chunk_id}")
        seen.add(chunk_id)
        chunks.append(
            {
                "id": chunk_id,
                "text": text,
                "section": str(row.get("section") or ""),
            }
        )

    if not chunks:
        raise SystemExit(f"{_display(path)} 中没有 chunk")
    return chunks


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
            raise SystemExit(
                f"{_display(path)} 中 {qid} 的 gold_sections 有无法归一化的 section"
            )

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


class BM25Index:
    """倒排统计 + BM25 打分。"""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.chunk_ids = [str(c["id"]) for c in chunks]
        self.sections = [normalize_section(c.get("section")) for c in chunks]
        self.docs = [tokenize(c["text"]) for c in chunks]
        self.doc_len = [len(doc) for doc in self.docs]
        self.N = len(self.docs)

        if self.N == 0:
            raise SystemExit("chunks 为空，无法建立 BM25 索引")
        self.avgdl = sum(self.doc_len) / self.N
        if self.avgdl <= 0:
            raise SystemExit("所有 chunk 分词后为空，无法建立 BM25 索引")

        self.tfs = [Counter(doc) for doc in self.docs]
        self.df: Counter[str] = Counter()
        for tf in self.tfs:
            self.df.update(tf.keys())

    def idf(self, term: str) -> float:
        """IDF(q) = ln(1 + (N - df + 0.5) / (df + 0.5))。"""
        df = self.df.get(term, 0)
        return math.log(1.0 + (self.N - df + 0.5) / (df + 0.5))

    def score(self, query_tokens: list[str], index: int) -> float:
        """按题目给定公式计算一个文档的 BM25 分数。"""
        if not query_tokens:
            return 0.0

        tf = self.tfs[index]
        dl = self.doc_len[index]
        norm = K1 * (1.0 - B + B * dl / self.avgdl)
        total = 0.0

        for term in query_tokens:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            total += self.idf(term) * freq * (K1 + 1.0) / (freq + norm)
        return total

    def search(self, query: str, top_k: int = TOP_K_RETRIEVE) -> list[tuple[str, str, float]]:
        """返回 (chunk_id, section, bm25_score) 的 top_k 列表。"""
        query_tokens = tokenize(query)
        scores = [self.score(query_tokens, i) for i in range(self.N)]
        # 同分时保持 chunk 原顺序，保证结果可复现。
        order = sorted(range(self.N), key=lambda i: -scores[i])[:top_k]
        return [(self.chunk_ids[i], self.sections[i], scores[i]) for i in order]


def _metrics(rows: list[dict]) -> dict:
    """对一组结果计算 n、Hit@1/3/5、MRR@5、Coverage@5、AllGold@5。

    Hit@k 只回答"有没有命中任意一个 gold"，多 gold 题（对比题、聚合题）
    会出现"命中一个就算过"的虚高；Coverage@5 看的是覆盖比例，
    AllGold@5 看的是"该有的全在不在"，两个指标一起才看得出选择层的质量。
    """
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "hit@1": 0.0,
            "hit@3": 0.0,
            "hit@5": 0.0,
            "mrr@5": 0.0,
            "coverage@5": 0.0,
            "all_gold@5": 0.0,
        }

    def hit_at(k: int) -> float:
        return (
            sum(1 for row in rows if row["hit_rank"] is not None and row["hit_rank"] <= k)
            / n
        )

    mrr = sum(1.0 / row["hit_rank"] for row in rows if row["hit_rank"] is not None) / n

    covered = 0.0
    all_gold = 0
    for row in rows:
        gold = {normalize_section(g) for g in row.get("gold_sections") or []}
        if not gold:
            continue
        got = {normalize_section(item["section"]) for item in (row.get("top5") or [])[:5]}
        hits = gold & got
        covered += len(hits) / len(gold)
        if len(hits) == len(gold):
            all_gold += 1

    return {
        "n": n,
        "hit@1": hit_at(1),
        "hit@3": hit_at(3),
        "hit@5": hit_at(5),
        "mrr@5": mrr,
        "coverage@5": covered / n,
        "all_gold@5": all_gold / n,
    }


def evaluate(index: BM25Index, questions: list[dict]) -> dict:
    """对全部问题检索 top20，按 top5 计算指标，返回可 JSON 序列化的结果。"""
    results: list[dict] = []

    for question in questions:
        qid = question["qid"]
        gold_set = {normalize_section(g) for g in question["gold_sections"]}
        ranked = index.search(question["question"], TOP_K_RETRIEVE)
        top5 = ranked[:TOP_K_EVAL]

        hit_rank = None
        top5_rows: list[dict] = []

        for rank, (chunk_id, section, score) in enumerate(top5, 1):
            top5_rows.append(
                {
                    "rank": rank,
                    "id": chunk_id,
                    "section": section,
                    "score": round(float(score), 6),
                }
            )
            if hit_rank is None and section in gold_set:
                hit_rank = rank

        results.append(
            {
                "qid": qid,
                "type": question["type"],
                "question": question["question"],
                "gold_sections": question["gold_sections"],
                "hit_rank": hit_rank,
                "top5": top5_rows,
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
    """打印 summary 表，以及每道 number 题的 top3。"""
    summary = payload["summary"]

    print("summary")
    print(f"  {'group':<10} {'n':>3} {'Hit@1':>7} {'Hit@3':>7} {'Hit@5':>7} {'MRR@5':>7}")
    print(
        f"  {'overall':<10} {summary['n']:>3} "
        f"{summary['hit@1']:>7.4f} {summary['hit@3']:>7.4f} "
        f"{summary['hit@5']:>7.4f} {summary['mrr@5']:>7.4f}"
    )
    for qtype, m in summary["by_type"].items():
        print(
            f"  {qtype:<10} {m['n']:>3} "
            f"{m['hit@1']:>7.4f} {m['hit@3']:>7.4f} "
            f"{m['hit@5']:>7.4f} {m['mrr@5']:>7.4f}"
        )

    print("\nnumber 题 top3：")
    for row in payload["results"]:
        if row["type"] != "number":
            continue
        print(f"{row['qid']} {row['question']}")
        for item in row["top5"][:3]:
            section = item["section"] or "(无 section)"
            print(f"  {item['rank']}. {section:<10} {item['id']}  {item['score']:.4f}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(description="BM25 单路检索与评测")
    parser.add_argument("--chunks", type=Path, default=CHUNKS_PATH)
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()

    chunks = load_chunks(args.chunks)
    questions = load_questions(args.questions)
    index = BM25Index(chunks)

    print(
        f"BM25: N={index.N}  avgdl={index.avgdl:.2f}  "
        f"k1={K1}  b={B}  questions={len(questions)}"
    )
    payload = evaluate(index, questions)
    print_report(payload)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\n已写入：{_display(args.output)}")


if __name__ == "__main__":
    main()
