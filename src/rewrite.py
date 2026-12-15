# rewrite.py —— 查询改写（Query Rewriting）
#
# 为什么单独一个文件：改写是「检索前」的一步，与 hybrid/generate 解耦，
# 方便单独 A/B（--rewrite 开/关），也方便缓存结果避免重复付费。
#
# 用法：
#   python src/rewrite.py --questions eval/questions_v6.jsonl --dry-run   # 只看提示词与缓存命中
#   python src/rewrite.py --questions eval/questions_v6.jsonl             # 真调 API，写缓存
#
# 缓存：out/rewrite_cache.json（key=原问题，避免同一题反复付费；可提交到仓库便于复现）
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# 注意：不要在这里 import generate —— generate 会 import hybrid，hybrid 又 import 本模块，
# 顶层互相 import 会形成循环依赖（generate 还没执行完就被再次导入）。
# 因此只在真正需要时（main / 直接调用）延迟 import。

CACHE_PATH = ROOT / "out" / "rewrite_cache.json"
DEFAULT_MODEL = "deepseek-chat"  # 与 generate.DEFAULT_MODEL 保持一致

# 提示词只做三件事：保留编号、把口语补成术语、限制长度。
# 不让它“扩写成一段话”——检索要的是关键词，不是自然语言长句。
PROMPT = """你是检索查询改写器。把用户问题改写成适合检索中文技术文档的关键词串：
1) 原文里的编号（如 6.1.4、第6章）和专有名词必须原样保留；
2) 把口语说法补成书中可能出现的书面术语（例：拉胯 → 效果差 训练集准确率高 测试集准确率低；准得离谱 → 过拟合）；
3) 只输出改写结果本身：不超过 60 个汉字，不要解释、不要引号、不要编号列表。

用户问题：{question}
改写结果："""

# 第二种风格：不重写整句，只在原句后面追加术语。
# 目的：保留 bge 句向量模型熟悉的“自然问句”输入分布，只补它缺的词面线索。
PROMPT_APPEND = """你是检索查询补全器。用户问题会被送进中文句向量模型检索技术文档：
1) 原句一个字都不要改，包括编号（如 6.1.4、第6章）和标点；
2) 在原句末尾追加最多 4 个书中可能出现的书面术语，用空格分隔；
3) 只输出“原句 + 追加词”这一行，不要解释、不要引号、不要换行。

用户问题：{question}
输出："""

PROMPT_DUAL = """你是检索查询改写器。给定一个用户问题，输出“改写句”和“关键词”两样东西：
1. 改写句：保持原意，用中文技术教材的说法重述一遍，不超过 60 字，不要解释、不要加引号。
2. 关键词：从改写句里挑 3-5 个在技术文档里能直接命中的术语，用逗号分隔。
只输出一行 JSON，不要代码块：{{"sentence": "改写句", "terms": ["术语1", "术语2"]}}
问题：{question}"""

PROMPTS = {"keywords": PROMPT, "append": PROMPT_APPEND, "dual": PROMPT_DUAL}



# 口语线索词表：只有命中这些词的问题才值得改写。
# 依据是实测——追加式改写对口语题 +50pt，对精确题 -30pt，不分流净收益为负。
COLLOQUIAL_RE = re.compile(
    r"啥|咋|老是|离谱|拉胯|叫啥|那个|其实|对吧|是不是|听说过|之字形|吗[？?]|呢[？?]|怎么办|怎么搞"
)


def looks_colloquial(question: str) -> bool:
    """粗判：含口语线索词才算口语题（宁可漏判，不要误判）。"""
    return bool(COLLOQUIAL_RE.search(question))


# 语义路由（替代上面的关键词表）：把「问题更像哪类描述」变成向量比较。
# 思路来自 all-in-rag ch4.14 的「嵌入相似度路由」：给每条路由写描述句，编码后取余弦最大者。
# 与关键词表的区别：不需要预先穷举口语词，判的是整句语义，而不是字面。
ROUTE_DESCS = {
    "colloquial": [
        "用户用口语描述一个现象或困惑，没有使用书里的术语，例如「训练半天没效果」「这玩意儿到底有啥用」。",
        "用户用自己的话抱怨或感叹学习过程中的问题，例如「老是记不住」「准得离谱」「一换数据就拉胯」。",
        "用户用日常说法追问一个技术概念，但没有说出任何专有名词或编号。",
    ],
    "factual": [
        "用户询问某个专有名词、人名、英文缩写或算法名称的定义，例如「什么是 Xavier 初始化」「Adam 是什么」。",
        "用户询问书里某一章或某一小节讲了什么，例如「6.1.4 讲了什么」「第 6 章讲啥」。",
        "用户要求比较两个技术概念的差别，或询问具体公式、参数取值、在哪一节出现。",
        "用户复述一句书里的原文，问它出自哪一节。",
    ],
}


def semantic_route(questions: list[dict], verbose: bool = True) -> list[bool]:
    """用句向量判断每题是否需要改写：colloquial 类返回 True。

    返回长度与 questions 相同的布尔列表；模型加载失败时抛异常，由调用方回落关键词表。
    """
    import numpy as np  # 延迟导入：只有走语义路由才需要

    import embed  # 同目录模块，复用已有 bge-small-zh 模型实例

    names = list(ROUTE_DESCS)
    desc_texts: list[str] = []
    desc_owner: list[str] = []
    for name in names:
        for text in ROUTE_DESCS[name]:
            desc_texts.append(text)
            desc_owner.append(name)
    desc_vecs = embed.encode_texts(desc_texts, is_query=True)
    query_texts = [str(row["question"]) for row in questions]
    query_vecs = embed.encode_texts(query_texts, is_query=True)
    sims = query_vecs @ desc_vecs.T  # 两边都已 L2 归一化，点积即余弦

    flags: list[bool] = []
    scores: list[tuple[float, float]] = []
    for i in range(len(questions)):
        best = {name: -1.0 for name in names}
        for j, owner in enumerate(desc_owner):
            best[owner] = max(best[owner], float(sims[i][j]))
        flags.append(best["colloquial"] > best["factual"])
        scores.append((best["colloquial"], best["factual"]))

    if verbose:
        labels = [row.get("type") for row in questions]
        if all(labels):  # 有标注才算准确率，否则只打印判定结果
            hit = sum(1 for flag, label in zip(flags, labels) if flag == (label == "colloquial"))
            print(f"语义路由：{hit}/{len(flags)} 与人工标签一致（正类=colloquial）")
            tp = sum(1 for f, l in zip(flags, labels) if f and l == "colloquial")
            fp = sum(1 for f, l in zip(flags, labels) if f and l != "colloquial")
            fn = sum(1 for f, l in zip(flags, labels) if (not f) and l == "colloquial")
            print(f"  混淆矩阵：TP={tp} FP={fp} FN={fn}（FP=精确题被误改写，FN=口语题漏改）")
        for row, flag, (sc, sf) in zip(questions, flags, scores):
            print(f"  {'改写' if flag else '原样'} {row.get('qid', '?'):>4} 口语={sc:.3f} 事实={sf:.3f}  {str(row['question'])[:34]}")
    return flags

def load_cache(path: Path = CACHE_PATH) -> dict[str, str]:
    """读缓存；坏文件按空缓存处理（不阻塞评测）。"""
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items() if isinstance(v, str) and v.strip()}


def save_cache(cache: dict[str, str], path: Path = CACHE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(dict(sorted(cache.items())), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def rewrite_one(client, question: str, model: str, prompt: str = PROMPT) -> str:
    """调一次模型；失败抛异常，由调用方决定是否回落原文。"""
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt.format(question=question)}],
        temperature=0.0,
        max_tokens=96,
    )
    text = (response.choices[0].message.content or "").strip()
    # 模型偶尔会自作多情加引号/换行，清理一下
    text = text.strip().strip("“”\"'").replace("\n", " ").strip()
    return text


def unpack_dual(value: str) -> tuple[str, str]:
    """缓存里 dual 风格存的是 JSON；兼容旧缓存里的纯文本。"""
    try:
        data = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return value.strip(), ""
    if not isinstance(data, dict):
        return str(value).strip(), ""
    sentence = str(data.get("sentence") or "").strip()
    terms = data.get("terms") or []
    if isinstance(terms, str):
        terms_text = terms.strip()
    else:
        terms_text = " ".join(str(t).strip() for t in terms if str(t).strip())
    return sentence, terms_text


def rewrite_dual_both(client, question: str, model: str) -> tuple[str, str]:
    """一次调用同时拿到“改写句”和“关键词”；解析失败时退回整段文本做句子。"""
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": PROMPT_DUAL.format(question=question)}],
        temperature=0.0,
        max_tokens=160,
    )
    text = (response.choices[0].message.content or "").strip()
    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    sentence, terms = unpack_dual(text)
    if not sentence:
        sentence = question
    return sentence, terms

def apply_rewrite(
    questions: list[dict],
    model: str = DEFAULT_MODEL,
    cache_path: Path = CACHE_PATH,
    dry_run: bool = False,
    verbose: bool = True,
    style: str = "keywords",
    gate: bool | str = False,
) -> list[dict]:
    """返回新列表：每题多一个 search_text 字段（原 question 保留用于展示与评分）。

    gate:
      False/"off"      —— 全部改写（实测净收益为负，只作对照）
      True/"keywords"  —— 关键词表分流（旧方案，作为对照）
      "semantic"       —— 句向量语义路由分流（当前方案）
    """
    prompt = PROMPTS.get(style)
    if prompt is None:
        raise SystemExit(f"未知改写风格：{style}（可选 {', '.join(PROMPTS)}）")
    gate_mode = "off"
    if gate is True:
        gate_mode = "keywords"
    elif isinstance(gate, str) and gate in ("keywords", "semantic"):
        gate_mode = gate
    need_list = None
    if gate_mode == "semantic":  # 先整批判定，再逐题改写
        need_list = semantic_route(questions, verbose=verbose)
    cache = load_cache(cache_path)
    out: list[dict] = []
    client = None
    hits = misses = failed = skipped = 0

    for index, row in enumerate(questions):
        original = str(row["question"])
        dual_terms = ""
        if gate_mode == "off":  # 不分流：每题都改写（双路时原句另有兜底）
            should_rewrite = True
        elif need_list is not None:
            should_rewrite = need_list[index]
        else:
            should_rewrite = looks_colloquial(original)
        if not should_rewrite:  # 分流：精确题原样检索
            item = dict(row)
            item["search_text"] = original
            out.append(item)
            skipped += 1
            continue
        rewritten = cache.get(original)

        if rewritten is None:
            if dry_run:
                rewritten = ""
                misses += 1
            else:
                if client is None:
                    import generate  # 延迟导入：避免与 hybrid.py 形成循环依赖

                    client = generate.build_client()
                try:
                    if style == "dual":
                        rewritten, dual_terms = rewrite_dual_both(client, original, model)
                    else:
                        rewritten = rewrite_one(client, original, model, prompt)
                except Exception as exc:  # 网络/额度问题不应中断评测
                    print(f"[warn] 改写失败，回落原文：{original[:30]}… ({exc})", file=sys.stderr)
                    rewritten = original
                    failed += 1
                else:
                    if not rewritten:
                        rewritten = original
                    cache[original] = (
                        json.dumps({"sentence": rewritten, "terms": dual_terms.split()}, ensure_ascii=False)
                        if style == "dual"
                        else rewritten
                    )
                    save_cache(cache, cache_path)
                    misses += 1
                time.sleep(0.05)  # 轻微限速，避免触发并发限制
        else:
            hits += 1

        if style == "dual" and rewritten:
            rewritten, dual_terms = unpack_dual(rewritten)
        item = dict(row)
        item["search_text"] = rewritten or original
        item["dual_terms"] = dual_terms
        out.append(item)

        if verbose:
            flag = "=" if item["search_text"] == original else "→"
            print(f"{row.get('qid', '?'):>4} {flag} {original}")
            if item["search_text"] != original:
                print(f"     {item['search_text']}")

    if verbose:
        print(
            f"\n改写完成：缓存命中 {hits}，新请求 {misses}，失败回落 {failed}，分流跳过 {skipped}"
            f"｜缓存 {cache_path}"
        )
    return out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="查询改写：把口语问题改写成检索关键词串")
    parser.add_argument("--questions", type=Path, default=ROOT / "eval" / "questions_v6.jsonl")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--cache", type=Path, default=CACHE_PATH)
    parser.add_argument("--dry-run", action="store_true", help="不调 API，只看缓存命中与提示词")
    parser.add_argument("--style", choices=tuple(PROMPTS), default="keywords", help="改写风格：keywords=整句改写成关键词串，append=原句追加术语")
    args = parser.parse_args()

    import bm25  # 延迟导入：main 只在命令行入口用到，避免循环依赖

    if args.style == "append" and args.cache == CACHE_PATH:  # 两种风格分开缓存，互不覆盖
        args.cache = CACHE_PATH.with_name("rewrite_cache_append.json")
    questions = bm25.load_questions(args.questions)
    if args.dry_run:
        print(PROMPTS[args.style].format(question="<你的问题>"))
        print("-" * 60)
    apply_rewrite(questions, args.model, args.cache, args.dry_run, style=args.style)


if __name__ == "__main__":
    main()
