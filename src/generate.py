# generate.py —— 阶段 3：把检索到的 top5 块交给 DeepSeek，产出“答案 + 引用编号 + 拒答”
#
# 用法：
#   python src/generate.py --dry-run                 # 只打印 prompt，不调 API、不花钱
#   python src/generate.py                           # 跑 eval/questions_gen.jsonl（默认）
#   python src/generate.py --query "Momentum 是什么"
#   python src/generate.py --questions eval/questions_gen.jsonl --out out/answers.jsonl
#
# 读取：out/chunks.jsonl、out/embeddings.npy、out/chunk_ids.json、.env 里的 DEEPSEEK_API_KEY
# 输出：out/answers.jsonl（每题一行）+ 终端逐题结论与验收表
#
# 三条生成约束（写在 SYSTEM_PROMPT 里，不是口头约定）：
#   1) 只依据 [1]–[5] 的资料，不用模型自己的知识；
#   2) 每个事实句末尾标 [n]；
#   3) 资料不足时只输出“资料中未提及”。
# 引用是模型“声称”的，所以生成后还要做一层粗略校验：
#   用 jieba 分词算“答案关键词有多少能在被引块里找到”（citation_coverage），
#   它不是 faithfulness 的严格定义，只用来把可疑引用挑出来人工复核。
from __future__ import annotations

import argparse  # 命令行参数
import json  # 读写 JSONL
import os  # 读环境变量
import re  # 抽取引用编号 [n]
import sys  # 调整 Windows 控制台编码
import time  # 记录单题延迟
from pathlib import Path  # 统一路径

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import bm25  # noqa: E402
import embed  # noqa: E402
import hybrid  # noqa: E402

OUT_DIR = ROOT / "out"
QUESTIONS_PATH = ROOT / "eval" / "questions_gen.jsonl"
OUTPUT_PATH = OUT_DIR / "answers.jsonl"

API_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"
DEFAULT_TEMPERATURE = 0.0  # 评测要可复现：同样的输入必须得到同样的答案
DEFAULT_MAX_TOKENS = 600
TOP_K_CONTEXT = 5  # 只喂 5 块：token 成本可控，也避开长上下文中间段被忽略
REFUSAL_TEXT = "资料中未提及"
CITE_RE = re.compile(r"\[(\d+)\]")
COVERAGE_MIN = 0.30  # 关键词覆盖率的参考阈值，只用于标记“可疑”，不是判决

SYSTEM_PROMPT = (
    "你是一个严格依据给定资料回答问题的助手。必须遵守以下规则：\n"
    "1. 只能使用用户消息中编号 [1]–[5] 的资料，不得使用资料之外的知识，也不得猜测。\n"
    "2. 每个陈述事实的句子末尾都要标注来源编号，如 [1] 或 [1][3]；编号只能来自给定的 1–5。\n"
    "3. 只要资料中能找到回答所需的依据，就必须回答；依据可以是正文、代码、表格、例子或同义表述，不要求与提问字面一致。\n"
    "4. 如果问题中的说法与资料矛盾，先指出“前提不对”，再依据资料说明正确情况并标引用；不要顺着错误前提回答。\n"
    "5. 如果资料只覆盖问题的一部分，回答有依据的部分，其余部分说明资料没有涉及，不要整体拒答。\n"
    "6. 只有当资料与问题完全无关、找不到任何可用依据时，才只输出一行：资料中未提及。不要解释原因。\n"
    "7. 用中文回答，不超过 200 字，不要写标题、不要分点列举原文，用通顺的段落概括。\n"
    "8. 不要复述问题，不要出现“根据资料”这类开场白。"
)

USER_TEMPLATE = "资料：\n{context}\n\n问题：{question}"


def _display(path: Path) -> str:
    """优先显示相对项目根目录的路径。"""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    """读取生成用的题目：qid / query 必填，expect 可选（answer 或 refuse）。"""
    if not path.is_file():
        raise SystemExit(f"找不到 {_display(path)}")
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{_display(path)}:{lineno} 不是合法 JSON：{exc}") from exc
            query = str(rec.get("query") or "").strip()
            if not query:
                raise SystemExit(f"{_display(path)}:{lineno} 缺少 query")
            expect = str(rec.get("expect") or "").strip() or None
            if expect not in (None, "answer", "refuse"):
                raise SystemExit(f"{_display(path)}:{lineno} 的 expect 只能是 answer/refuse")
            rows.append(
                {
                    "qid": str(rec.get("qid") or f"q{lineno:02d}"),
                    "query": query,
                    "expect": expect,
                }
            )
    if not rows:
        raise SystemExit(f"{_display(path)} 里没有题目")
    return rows


def build_client():
    """按 .env 里的 DEEPSEEK_API_KEY 建客户端；缺 key 时给出可操作提示。"""
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise SystemExit("缺少依赖 python-dotenv：pip install python-dotenv") from exc
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise SystemExit("缺少依赖 openai：pip install openai") from exc

    load_dotenv(ROOT / ".env")
    load_dotenv()  # 兜底：也读当前目录/用户目录的 .env
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise SystemExit(
            f"没有读到 DEEPSEEK_API_KEY。\n"
            f"请在 {_display(ROOT / '.env')} 里写一行：DEEPSEEK_API_KEY=sk-xxx"
        )
    return OpenAI(api_key=key, base_url=API_BASE_URL)


def format_context(candidates: list[dict], chunk_text: dict[str, str]) -> str:
    """把候选块拼成带编号的参考资料；抬头带小节号，帮助模型正确引用。"""
    blocks: list[str] = []
    for n, cand in enumerate(candidates, 1):
        section = str(cand.get("section") or "").strip() or "未知小节"
        text = chunk_text.get(cand["id"], "").strip()
        blocks.append(f"[{n}] （{section}）\n{text}")
    return "\n\n".join(blocks)


def call_model(client, model: str, query: str, context: str, max_tokens: int):
    """调用 chat.completions，返回（答案文本, usage, 延迟毫秒）。"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(context=context, question=query)},
    ]
    started = time.perf_counter()
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=DEFAULT_TEMPERATURE,
        max_tokens=max_tokens,
    )
    latency_ms = int((time.perf_counter() - started) * 1000)
    answer = (resp.choices[0].message.content or "").strip()
    usage = {
        "in": getattr(resp.usage, "prompt_tokens", None),
        "out": getattr(resp.usage, "completion_tokens", None),
    }
    return answer, usage, latency_ms


def parse_answer(answer: str, k: int) -> tuple[list[int], bool, bool]:
    """抽取引用编号，判定是否拒答、是否漏标引用。"""
    citations = sorted({int(n) for n in CITE_RE.findall(answer) if 1 <= int(n) <= k})
    explicit_refusal = REFUSAL_TEXT in answer
    refused = explicit_refusal
    no_citation = (not citations) and (not explicit_refusal)
    return citations, refused, no_citation


def citation_coverage(answer: str, candidates: list[dict], citations: list[int]) -> dict[int, float]:
    """粗略校验：答案关键词有多大比例出现在被引块里。

    这不是严格的 faithfulness（严格的要另一套 LLM judge 或人工逐句核对），
    只用来把“引用了但明显不搭”的情况挑出来复核。
    """
    clean = CITE_RE.sub("", answer)
    answer_tokens = set(bm25.tokenize(clean))
    if not answer_tokens:
        return {}
    result: dict[int, float] = {}
    for n in citations:
        text = str(candidates[n - 1].get("_text") or "")
        chunk_tokens = set(bm25.tokenize(text))
        if not chunk_tokens:
            result[n] = 0.0
            continue
        result[n] = round(len(answer_tokens & chunk_tokens) / len(answer_tokens), 3)
    return result


def run_one(
    client,
    model: str,
    question: dict,
    chunk_text: dict[str, str],
    chunk_sections: dict[str, str],
    chunks: list[dict],
    chunk_ids: list[str],
    embeddings,
    bm25_index: bm25.BM25Index,
    top_k: int,
    max_tokens: int,
    dry_run: bool,
) -> dict:
    """单题：检索 → 拼 prompt → 调模型 → 解析，返回一条结构化结果。"""
    query = question["query"]
    query_vector = embed.encode_texts([query], is_query=True)[0]
    candidates = hybrid.build_candidates(
        query, query_vector, embeddings, chunk_ids, chunk_sections, bm25_index, fusion="rrf"
    )[:top_k]
    for cand in candidates:  # 只在校验阶段用，不写进结果文件
        cand["_text"] = chunk_text.get(cand["id"], "")

    context = format_context(candidates, chunk_text)
    record: dict = {
        "qid": question["qid"],
        "query": query,
        "expect": question.get("expect"),
        "retrieved": [c["id"] for c in candidates],
        "sections": [c.get("section") or "" for c in candidates],
    }

    if dry_run:
        record.update({"answer": None, "citations": [], "refused": None, "no_citation": None})
        print(f"\n===== {question['qid']} {query} =====")
        print(f"检索：{list(zip(record['sections'], record['retrieved']))}")
        print(f"---- system ----\n{SYSTEM_PROMPT}\n---- user ----\n{context}\n---- 问题 ----\n{query}")
        return record

    try:
        answer, usage, latency_ms = call_model(client, model, query, context, max_tokens)
    except Exception as exc:  # 网络/额度/鉴权错误都不该让整批中断
        record.update({"answer": None, "error": f"{type(exc).__name__}: {exc}"})
        print(f"[{question['qid']}] 调用失败：{record['error']}")
        return record

    citations, refused, no_citation = parse_answer(answer, len(candidates))
    coverage = citation_coverage(answer, candidates, citations)
    record.update(
        {
            "answer": answer,
            "citations": citations,
            "cited_sections": [candidates[n - 1].get("section") or "" for n in citations],
            "refused": refused,
            "no_citation": no_citation,
            "citation_coverage": coverage,
            "latency_ms": latency_ms,
            "tokens": usage,
        }
    )

    judged = "refused" if refused else ("answered" if citations else "no_citation")
    mark = ""
    if coverage:
        low = [n for n, v in coverage.items() if v < COVERAGE_MIN]
        mark = f"  低覆盖引用：{low}" if low else "  引用覆盖正常"
    print(f"\n[{question['qid']}] {query}")
    print(f"  检索：{'、'.join(f'{s}/{i}' for s, i in zip(record['sections'], record['retrieved']))}")
    print(f"  答案（{latency_ms}ms, {usage['in']}+{usage['out']} tok）：{answer}")
    print(f"  引用：{citations or '无'} → {record['cited_sections'] or '无'}  判定：{judged}{mark}")
    return record


def print_acceptance(records: list[dict]) -> None:
    """按“库内题要答、库外题要拒”的约定做验收。"""
    usable = [r for r in records if not r.get("error") and r.get("refused") is not None]
    inside = [r for r in usable if r.get("expect") == "answer"]
    outside = [r for r in usable if r.get("expect") == "refuse"]

    print("\n验收")
    if inside:
        ok = sum(1 for r in inside if r["refused"] is False and r["citations"])
        print(f"  [{'PASS' if ok == len(inside) else 'FAIL'}] 库内题均有答案且带引用 ({ok}/{len(inside)})")
    if outside:
        ok = sum(1 for r in outside if r["refused"] is True)
        print(f"  [{'PASS' if ok == len(outside) else 'FAIL'}] 库外题均拒答 ({ok}/{len(outside)})")

    covs = [v for r in usable for v in (r.get("citation_coverage") or {}).values()]
    if covs:
        mean = sum(covs) / len(covs)
        flag = "PASS" if mean >= COVERAGE_MIN else "WARN"
        print(f"  [{flag}] 引用覆盖率均值 {mean:.3f}（阈值 {COVERAGE_MIN}，只作提示）")
    lat = [r.get("latency_ms") for r in usable if r.get("latency_ms")]
    if lat:
        print(f"  延迟：均值 {sum(lat) // len(lat)} ms，最大 {max(lat)} ms")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="检索 top5 + DeepSeek 生成（带引用与拒答）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            "  python src/generate.py --dry-run\n"
            "  python src/generate.py\n"
            '  python src/generate.py --query "Momentum 是什么"'
        ),
    )
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH, help="题目 JSONL")
    parser.add_argument("--query", help="单条问题（不读题目文件）")
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH, help="结果 JSONL")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"默认 {DEFAULT_MODEL}")
    parser.add_argument("--top-k", type=int, default=TOP_K_CONTEXT, help=f"喂给模型的块数（默认 {TOP_K_CONTEXT}）")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--dry-run", action="store_true", help="只打印 prompt，不调用 API")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    if args.top_k < 1:
        raise SystemExit("--top-k 必须 >= 1")

    if args.query:
        questions = [{"qid": "adhoc", "query": args.query.strip(), "expect": None}]
    else:
        questions = load_questions(args.questions)

    chunks, chunk_ids, embeddings, chunk_sections = hybrid.load_index_data()
    chunk_text = {str(c["id"]): str(c["text"]) for c in chunks}
    bm25_index = bm25.BM25Index(chunks)

    print(
        f"模型：{args.model}  |  chunks={len(chunks)}  |  questions={len(questions)}  "
        f"|  top_k={args.top_k}  |  {'dry-run' if args.dry_run else 'live'}"
    )
    client = None if args.dry_run else build_client()

    records = [
        run_one(
            client,
            args.model,
            q,
            chunk_text,
            chunk_sections,
            chunks,
            chunk_ids,
            embeddings,
            bm25_index,
            args.top_k,
            args.max_tokens,
            args.dry_run,
        )
        for q in questions
    ]

    if args.dry_run:
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"\n已写入：{_display(args.out)}")

    print_acceptance(records)


if __name__ == "__main__":
    main()
