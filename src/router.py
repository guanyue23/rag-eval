# router.py —— 动态检索路由（LLM 三动作语义路由器）
#
# 与 rewrite.py 的区别：rewrite 决定“怎么改”，router 决定“用哪条检索策略”。
# 三个动作（动作契约，下游 hybrid.py 按此执行）：
#   single_bm25 —— 编号直查：只走 BM25 单路（字面/编号最可靠）
#   dual        —— 双向协同：原句一路 + 改写句（向量）/关键词（BM25）一路，各 RRF 后融合
#   original    —— 原问题检索：向量 + BM25 + RRF，不改写、不单路
#
# 用法：
#   python src/router.py --questions eval/questions_v6.jsonl            # 真调 API（有缓存）
#   python src/router.py --questions eval/questions_v6.jsonl --dry-run  # 只看缓存命中
# 缓存：out/router_cache.json（key=原问题，value={"action","reason"}）
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

CACHE_PATH = ROOT / "out" / "router_cache.json"
DEFAULT_MODEL = "deepseek-chat"
ACTIONS = ("single_bm25", "dual", "original")
LLM_ACTIONS = ("dual", "original")
SECTION_RE = re.compile(r"\d+\.\d+")  # 只认 6.1.4 这种「数字.数字」小节号


def regex_action(question: str) -> dict | None:
    """编号直查由规则决定：题面出现且仅出现一个「数字.数字」小节号。"""
    hits = SECTION_RE.findall(str(question or ""))
    if len(hits) == 1:
        return {"action": "single_bm25", "reason": f"规则：题面仅有一个小节编号 {hits[0]}"}
    return None

PROMPT = """你是检索策略路由器。只判断这道题要不要先改写术语再检索，不要回答问题本身。
（题面里的小节编号由程序用正则判断，不归你判断。）

两种策略：
- "dual"：题面没有给出书里可检索的术语/名词，只用一个含糊的描述来指代某个概念（例如「那个衡量答案差多远的东西」「让参数自己往前滚越滚越快」），原句检索很难命中，需要先猜出它指什么、改写成术语，再用原句+改写句两路一起检索。
  注意：如果题面已经出现明确术语（如 softmax、输出层、NumPy 数组、残差块），即使语气口语（「对吧」「几个」「怎么定的」），也不要选 dual。
- "original"：其余情况：普通概念题、比较题、多跳题、简单语义题，用原句检索即可。

拿不准就选 "original"。
只输出一行 JSON，不要代码块、不要解释：{{"action": "dual|original", "reason": "一句话"}}

问题：{question}"""

JSON_RE = re.compile(r"\{[\s\S]*\}")


def _client():
    # 延迟导入：generate 会 import hybrid，顶层互相 import 会成环
    from generate import build_client

    return build_client()


def load_cache(path: Path = CACHE_PATH) -> dict[str, dict]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict] = {}
    for k, v in raw.items():
        if isinstance(v, dict) and v.get("action") in ACTIONS:
            out[str(k)] = {"action": v["action"], "reason": str(v.get("reason", ""))}
    return out


def save_cache(cache: dict[str, dict], path: Path = CACHE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(dict(sorted(cache.items())), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def parse_route(text: str) -> tuple[str, str]:
    """解析模型输出；解析不了就回落 original（宁可少做，不要乱做）。"""
    m = JSON_RE.search(text or "")
    if not m:
        return "original", "解析失败，回落 original"
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return "original", "解析失败，回落 original"
    action = str(obj.get("action", "")).strip()
    if action not in LLM_ACTIONS:
        return "original", f"动作 {action!r} 不在 LLM 可选范围，回落 original"
    return action, str(obj.get("reason", "")).strip()


def route_one(client, question: str, model: str = DEFAULT_MODEL, retries: int = 2) -> dict:
    last_exc: Exception | None = None
    for _ in range(retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": PROMPT.format(question=question)}],
                temperature=0,
                max_tokens=120,
            )
            action, reason = parse_route(resp.choices[0].message.content or "")
            return {"action": action, "reason": reason}
        except Exception as exc:  # 网络/接口错误：重试后回落
            last_exc = exc
    return {"action": "original", "reason": f"调用失败：{last_exc}"}


def apply_router(
    questions: list[dict],
    model: str = DEFAULT_MODEL,
    cache_path: Path = CACHE_PATH,
    verbose: bool = True,
    dry_run: bool = False,
) -> list[dict]:
    """返回新列表：每题多 router_action / router_reason 两个字段（不改原 question）。"""
    cache = load_cache(cache_path)
    client = None
    rows: list[dict] = []
    fresh = 0
    for q in questions:
        text = q["question"]
        fixed = regex_action(text)
        if fixed is not None:
            row = dict(q)
            row["router_action"] = fixed["action"]
            row["router_reason"] = fixed["reason"]
            rows.append(row)
            continue
        hit = cache.get(text)
        if hit is not None and hit["action"] not in LLM_ACTIONS:
            hit = None
        if hit is None:
            if dry_run:
                hit = {"action": "original", "reason": "(dry-run，未在缓存中，回落 original)"}
            else:
                if client is None:
                    client = _client()
                hit = route_one(client, text, model)
                cache[text] = hit
                fresh += 1
        row = dict(q)
        row["router_action"] = hit["action"]
        row["router_reason"] = hit["reason"]
        rows.append(row)
    if fresh:
        save_cache(cache, cache_path)
        if verbose:
            print(f"已写入路由缓存：{cache_path.name}（新增 {fresh} 条）")
    return rows


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="LLM 三动作检索路由")
    parser.add_argument("--questions", type=Path, default=ROOT / "eval" / "questions_v6.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "out" / "router_results.jsonl")
    parser.add_argument("--cache", type=Path, default=CACHE_PATH)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)

    questions = [
        json.loads(line)
        for line in args.questions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        questions = questions[: args.limit]
    rows = apply_router(questions, model=args.model, cache_path=args.cache, dry_run=args.dry_run)
    dist: dict[str, int] = {}
    for r in rows:
        dist[r["router_action"]] = dist.get(r["router_action"], 0) + 1
        print(f"{r['qid']}  {r['router_action']:<11} {r['question'][:30]}")
    print(f"动作分布（{len(rows)} 题）：{dist}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    print(f"已写入：{args.out}")


if __name__ == "__main__":
    main()
