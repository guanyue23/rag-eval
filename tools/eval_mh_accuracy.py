"""Evaluate MultiHop QA answers with the two word-overlap variants used for B2.

This is a loose lexical proxy, not an LLM judge or semantic correctness check:
- strict: lowercase, whitespace-split word sets, hit if any gold word is in prediction
- relaxed: additionally replace non [a-z0-9 whitespace] with spaces and collapse spaces, then any overlap
The extraction regex and formulas mirror the earlier full-run evaluation.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

ANSWER_RE = re.compile(r'The answer to the question is\s+"(.*?)"', re.I | re.S)
PRICE_IN_CNY_PER_M = 2.0
PRICE_OUT_CNY_PER_M = 8.0
USAGE_KEYS = ("gap_in", "gap_out", "ans_in", "ans_out")


def extract_answer(text: str) -> str:
    m = ANSWER_RE.search(text or "")
    return m.group(1) if m else (text or "")


def norm_words(text: str, relaxed: bool) -> set[str]:
    s = (text or "").lower()
    if relaxed:
        s = re.sub(r"[^a-z0-9\s]", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        return set(s.split(" ")) - {""}
    return {w for w in re.split(r"\s+", s) if w}


def overlap_hit(pred: str, gold: str, relaxed: bool) -> bool:
    return bool(norm_words(pred, relaxed) & norm_words(gold, relaxed))


def add_accuracy(recs: list[dict], key: str, prefix: str) -> dict:
    strict = [overlap_hit(extract_answer(r.get(key, "")), r["gold_answer"], False) for r in recs]
    relaxed = [overlap_hit(extract_answer(r.get(key, "")), r["gold_answer"], True) for r in recs]
    return {prefix + "_strict_hits": sum(strict), prefix + "_strict_accuracy": round(sum(strict) / len(recs), 4),
            prefix + "_relaxed_hits": sum(relaxed), prefix + "_relaxed_accuracy": round(sum(relaxed) / len(recs), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    recs = [json.loads(line) for line in Path(args.results).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not recs:
        raise SystemExit("empty results file")
    n = len(recs)

    usage = {k: sum(int(r.get("usage", {}).get(k, 0)) for r in recs) for k in USAGE_KEYS}
    usage_in = usage["gap_in"] + usage["ans_in"]
    usage_out = usage["gap_out"] + usage["ans_out"]
    cost_in = usage_in / 1e6 * PRICE_IN_CNY_PER_M
    cost_out = usage_out / 1e6 * PRICE_OUT_CNY_PER_M

    report = {
        "n": n,
        "unique_qids": len({r["qid"] for r in recs}),
        "question_types": dict(Counter(r["question_type"] for r in recs)),
        "coverage_initial": round(sum(r["initial_coverage"] for r in recs) / n, 4),
        "coverage_final": round(sum(r["final_coverage"] for r in recs) / n, 4),
        "all_gold_initial": round(sum(r["initial_all_gold"] for r in recs) / n, 4),
        "all_gold_final": round(sum(r["final_all_gold"] for r in recs) / n, 4),
        "gained": sum(r["final_coverage"] > r["initial_coverage"] for r in recs),
        "lost": sum(r["final_coverage"] < r["initial_coverage"] for r in recs),
        "stop_reasons": dict(Counter(r.get("stop_reason") for r in recs)),
        "avg_gap_calls": round(sum(r["n_gap_calls"] for r in recs) / n, 2),
        "avg_queries": round(sum(r["n_queries"] for r in recs) / n, 2),
        "avg_evidence_final": round(sum(r["n_evidence_final"] for r in recs) / n, 2),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in recs) / n, 1),
        "usage_total": usage,
        "usage_input_total": usage_in,
        "usage_output_total": usage_out,
        "cost_input_cny_rough": round(cost_in, 6),
        "cost_output_cny_rough": round(cost_out, 6),
        "cost_total_cny_rough": round(cost_in + cost_out, 6),
        "price_assumption_cny_per_million": {"input": PRICE_IN_CNY_PER_M, "output": PRICE_OUT_CNY_PER_M},
        "answer_has_error_marker": sum(str(r.get("answer", "")).startswith("__ERROR__") for r in recs),
        "answer_insufficient": sum(extract_answer(r.get("answer", "")).strip().upper() == "INSUFFICIENT" for r in recs),
    }
    report.update(add_accuracy(recs, "answer", "final"))
    if any("baseline_answer" in r for r in recs):
        report.update(add_accuracy(recs, "baseline_answer", "baseline"))

    by_type = {}
    for typ in sorted({r["question_type"] for r in recs}):
        rr = [r for r in recs if r["question_type"] == typ]
        z = {"n": len(rr),
             "coverage_initial": round(sum(r["initial_coverage"] for r in rr) / len(rr), 4),
             "coverage_final": round(sum(r["final_coverage"] for r in rr) / len(rr), 4),
             "all_gold_initial": round(sum(r["initial_all_gold"] for r in rr) / len(rr), 4),
             "all_gold_final": round(sum(r["final_all_gold"] for r in rr) / len(rr), 4),
             "gained": sum(r["final_coverage"] > r["initial_coverage"] for r in rr),
             "lost": sum(r["final_coverage"] < r["initial_coverage"] for r in rr)}
        z.update(add_accuracy(rr, "answer", "final"))
        if any("baseline_answer" in r for r in rr):
            z.update(add_accuracy(rr, "baseline_answer", "baseline"))
        by_type[typ] = z
    report["by_type"] = by_type

    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()