"""生成 RAGAS 评估输入：90 题 -> reference + response + retrieved_contexts。

用法:
    python eval/build_ragas_dataset.py --limit 3        # 冒烟
    python eval/build_ragas_dataset.py                  # 全量
    python eval/build_ragas_dataset.py --refs-only      # 只生成参考答案
输出:
    eval/references_v6.jsonl    参考答案（可人工检查）
    eval/ragas_dataset.jsonl    RAGAS 输入（user_input/retrieved_contexts/response/reference/reference_contexts）
    eval/reference_check_10.md  10 题人工抽查表
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ask  # noqa: E402
import generate  # noqa: E402

Q_PATH = ROOT / "eval" / "questions_v6.jsonl"
CHUNKS_PATH = ROOT / "out" / "chunks.jsonl"
OUT_PATH = ROOT / "eval" / "ragas_dataset.jsonl"
REF_PATH = ROOT / "eval" / "references_v6.jsonl"
CHECK_PATH = ROOT / "eval" / "reference_check_10.md"

REF_SYSTEM = (
    "你是严谨的技术书编辑。只根据给出的书中小节原文，写一条标准答案。"
    "要求：1) 1-3 句话，不超过 120 字；2) 只写原文明确出现的信息，不补充原文没有的常识；"
    "3) 不要写引用编号、不要复述问题；4) 原文不足以回答时，只写“原文未明确说明”。"
)
REF_USER = "问题：{question}\n\n原文（小节 {sections}）：\n{context}\n\n出题人标注（仅供核对，不要照抄）：{note}"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def save_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )


def chunks_by_section() -> dict[str, list[dict]]:
    """按小节编号建索引：'1.5.3 NumPy 的算术运算' -> '1.5.3'。"""
    import re
    d: dict[str, list[dict]] = {}
    for c in load_jsonl(CHUNKS_PATH):
        sec = str(c.get("section") or "")
        code = sec.split(" ", 1)[0]
        if re.match(r"^\d+(?:\.\d+)*$", code):
            d.setdefault(code, []).append(c)
    return d


def gold_text(secs: list[str], by_sec: dict[str, list[dict]], max_chars: int = 2200) -> str:
    parts, total = [], 0
    for s in secs:
        for c in by_sec.get(str(s), []):
            t = str(c.get("text") or "")
            if total + len(t) > max_chars:
                break
            parts.append(t)
            total += len(t)
    return "\n\n".join(parts)


def make_reference(client, question: str, context: str, secs: list[str], note: str = "") -> str:
    r = client.chat.completions.create(
        model=generate.DEFAULT_MODEL,
        temperature=0,
        max_tokens=220,
        messages=[
            {"role": "system", "content": REF_SYSTEM},
            {"role": "user", "content": REF_USER.format(
                question=question, sections="、".join(secs), context=context, note=note or "（无）")},
        ],
    )
    return (r.choices[0].message.content or "").strip()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--refs-only", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    questions = load_jsonl(Q_PATH)
    if args.limit:
        questions = questions[: args.limit]
    by_sec = chunks_by_section()
    client = generate.build_client()

    # 已有参考答案则复用（断点续跑）
    cached: dict[str, str] = {}
    if REF_PATH.exists():
        for r in load_jsonl(REF_PATH):
            cached[r["qid"]] = r["reference"]

    ref_records, out_records = [], []
    for i, q in enumerate(questions, 1):
        qid, qtext = q["qid"], q["question"]
        behavior = q.get("expected_behavior", "answer")
        gold = q.get("gold_sections") or []

        if behavior == "refuse":
            reference = "资料中未提及。"
            ref_ctx: list[str] = []
        else:
            ctx = gold_text(gold, by_sec)
            if not ctx:
                print(f"[warn] {qid} gold 小节没有对应 chunk: {gold}")
                ref_ctx = []
                reference = cached.get(qid, "原文未明确说明")
            else:
                ref_ctx = [ctx]
                if qid in cached:
                    reference = cached[qid]
                else:
                    reference = make_reference(client, qtext, ctx, gold, str(q.get("note") or ""))
                    if "原文未明确说明" in reference and q.get("note"):
                        reference = str(q["note"])
                    print(f"[{i}/{len(questions)}] {qid} ref: {reference[:60]}")
        ref_records.append({
            "qid": qid, "type": q.get("type"), "split": q.get("split"),
            "question": qtext, "gold_sections": gold,
            "expected_behavior": behavior, "reference": reference,
        })

    save_jsonl(REF_PATH, ref_records)
    print(f"references -> {REF_PATH} ({len(ref_records)})")

    if args.refs_only:
        return

    # 第二轮：跑检索+生成，得到 RAGAS 需要的 response / retrieved_contexts
    engine = ask.Engine(device=args.device)
    for i, (q, ref) in enumerate(zip(questions, ref_records), 1):
        result = engine.ask(q["question"], client, top_k=5)
        selected, _ = engine.retrieve(q["question"], top_k=5)
        retrieved = [engine.texts[c["id"]] for c in selected]
        out_records.append({
            "qid": q["qid"], "split": q.get("split"), "type": q.get("type"),
            "expected_behavior": q.get("expected_behavior", "answer"),
            "user_input": q["question"],
            "response": result["answer"],
            "reference": ref["reference"],
            "retrieved_contexts": retrieved,
            "reference_contexts": ref_ctx_for(ref, by_sec),
            "retrieved_sections": [c["section"] for c in selected],
            "gold_sections": q.get("gold_sections") or [],
            "refused": result["refused"],
            "citations": result["citations"],
            "latency_ms": result["elapsed_ms"],
        })
        if i % 10 == 0:
            print(f"[{i}/{len(questions)}] answered")

    save_jsonl(OUT_PATH, out_records)
    print(f"ragas dataset -> {OUT_PATH} ({len(out_records)})")


def ref_ctx_for(ref: dict, by_sec: dict[str, list[dict]]) -> list[str]:
    gold = ref.get("gold_sections") or []
    ctx = gold_text(gold, by_sec)
    return [ctx] if ctx else []


if __name__ == "__main__":
    main()
