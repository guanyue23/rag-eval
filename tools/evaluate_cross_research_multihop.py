"""Deterministic MultiHop-RAG coverage evaluation for the cross-agent supplement.

No LLM judge and no API calls. For each question: initial coverage uses evidence
from retrieval round 1; final coverage uses all retrieved evidence. Coverage is
the fraction of the source evidence_list fact strings that occur as exact
substrings of the joined evidence text (same mechanical definition as the
MultiHop agent-loop evaluation). "AllGold" means every fact is present.
It measures evidence presence only, not whether the answer is semantically right.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _usage(rec: dict) -> tuple[int, int]:
    u = rec.get("usage") or {}
    return (sum(int(v) for k, v in u.items() if str(k).endswith("_in")),
            sum(int(v) for k, v in u.items() if str(k).endswith("_out")))


def _cov(ev: list[dict], facts: list[str]) -> tuple[float, list[str]]:
    ctx = "\n".join(str(e.get("text") or "") for e in ev)
    hit = [f for f in facts if f in ctx]
    return (len(hit) / len(facts) if facts else 0.0), hit


def evaluate(questions: list[dict], rows: list[dict], baseline: list[dict]) -> dict:
    byq = {r.get("qid"): r for r in rows}
    base = {r["qid"]: r for r in baseline}
    items = []
    cats = defaultdict(list)
    for q in questions:
        row = byq.get(q["qid"])
        if row is None:
            it = {"qid": q["qid"], "source_qid": q.get("source_qid"), "category": q["category"],
                  "missing_result": True}
            items.append(it); cats[q["category"]].append(it); continue
        rec = row.get("record") or {}
        ev = rec.get("evidence") or []
        facts = q.get("evidence_facts") or []
        init_cov, init_hit = _cov([e for e in ev if int(e.get("round") or 1) <= 1], facts)
        final_cov, final_hit = _cov(ev, facts)
        ui, uo = _usage(rec)
        b = base.get(q["source_qid"], {})
        it = {
            "qid": q["qid"], "source_qid": q["source_qid"], "category": q["category"],
            "question": q["question"], "n_facts": len(facts),
            "initial_coverage": round(init_cov, 4), "final_coverage": round(final_cov, 4),
            "initial_all_gold": init_cov == 1.0, "final_all_gold": final_cov == 1.0,
            "n_missing_final_facts": len(facts) - len(final_hit),
            "missing_final_facts": [f for f in facts if f not in final_hit][:5],
            "n_retrieval_rounds": int(rec.get("n_retrieval_rounds") or 0),
            "stop_reason": rec.get("stop_reason", ""), "abstain": bool(rec.get("abstain")),
            "n_queries": len(rec.get("queries") or []),
            "n_evidence": int(rec.get("n_evidence") or len(ev)),
            "input_tokens": ui, "output_tokens": uo,
            "cost_cny": str(row.get("cost_cny", "")),
            "answer_preview": str(rec.get("answer") or "")[:500],
            "baseline_b2_final_coverage": b.get("final_coverage"),
            "baseline_b2_n_gap_calls": b.get("n_gap_calls"),
        }
        items.append(it); cats[q["category"]].append(it)

    def agg(xs: list[dict]) -> dict:
        good = [x for x in xs if not x.get("missing_result")]
        n = len(xs); nv = len(good)
        return {
            "n": n, "n_results_found": nv,
            "mean_initial_coverage": round(sum(x["initial_coverage"] for x in good) / nv, 4) if nv else None,
            "mean_final_coverage": round(sum(x["final_coverage"] for x in good) / nv, 4) if nv else None,
            "initial_all_gold_n": sum(bool(x["initial_all_gold"]) for x in good),
            "final_all_gold_n": sum(bool(x["final_all_gold"]) for x in good),
            "all_gold_rate": round(sum(bool(x["final_all_gold"]) for x in good) / nv, 4) if nv else None,
            "gained": sum(x["final_coverage"] > x["initial_coverage"] for x in good),
            "lost": sum(x["final_coverage"] < x["initial_coverage"] for x in good),
            "unchanged": sum(x["final_coverage"] == x["initial_coverage"] for x in good),
            "multi_round_n": sum(x["n_retrieval_rounds"] >= 2 for x in good),
            "multi_round_improved_n": sum(x["n_retrieval_rounds"] >= 2 and x["final_coverage"] > x["initial_coverage"] for x in good),
            "abstain_n": sum(bool(x["abstain"]) for x in good),
            "total_input_tokens": sum(x["input_tokens"] for x in good),
            "total_output_tokens": sum(x["output_tokens"] for x in good),
            "cost_cny_sum": str(sum(Decimal(x["cost_cny"] or "0") for x in good)),
        }

    overall = agg(items)
    bycat = {k: agg(v) for k, v in sorted(cats.items())}
    stops = Counter(x.get("stop_reason", "") for x in items if not x.get("missing_result"))
    rounds = Counter(x.get("n_retrieval_rounds", 0) for x in items if not x.get("missing_result"))
    baseline_mean = None
    if any(x.get("baseline_b2_final_coverage") is not None for x in items):
        vals = [x["baseline_b2_final_coverage"] for x in items if x.get("baseline_b2_final_coverage") is not None]
        baseline_mean = round(sum(vals) / len(vals), 4)
    return {
        "n_questions": len(questions), "n_results_found": overall["n_results_found"],
        "overall": overall, "by_category": bycat,
        "stop_reason_counts": dict(stops), "retrieval_round_counts": {str(k): v for k, v in sorted(rounds.items())},
        "multi_round_qids": [x["qid"] for x in items if not x.get("missing_result") and x["n_retrieval_rounds"] >= 2],
        "baseline_b2_parent_mean_final_coverage": baseline_mean,
        "criteria": "coverage = fraction of evidence_list fact strings that are exact substrings of joined retrieved evidence text; initial=round 1 only; final=all rounds; not semantic answer correctness",
        "items": items,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(ROOT / "data" / "cross_research_multihop15_questions.jsonl"))
    ap.add_argument("--results", default=str(ROOT / "out" / "cross_research_multihop15_results.jsonl"))
    ap.add_argument("--baseline", default=str(ROOT / "out" / "mh_b2_full.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "out" / "cross_research_multihop15_eval_summary.json"))
    args = ap.parse_args(argv)
    qs = load_jsonl(Path(args.questions)); rs = load_jsonl(Path(args.results)); base = load_jsonl(Path(args.baseline))
    s = evaluate(qs, rs, base)
    Path(args.out).write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    o = s["overall"]
    print("CROSS-AGENT MULTIHOP15 EVAL |", s["n_results_found"], "/", s["n_questions"])
    print("coverage initial->final", o["mean_initial_coverage"], "->", o["mean_final_coverage"],
          "| allgold", o["initial_all_gold_n"], "->", o["final_all_gold_n"], "/", o["n"])
    print("multi-round", o["multi_round_n"], s["multi_round_qids"], "| stops", s["stop_reason_counts"],
          "| rounds", s["retrieval_round_counts"])
    print("usage in", o["total_input_tokens"], "out", o["total_output_tokens"], "cost", o["cost_cny_sum"])
    for k, v in s["by_category"].items():
        print("CAT", k, v)
    print("baseline B2-parent mean final coverage on same source qids", s["baseline_b2_parent_mean_final_coverage"])
    for x in s["items"]:
        print("ITEM", x.get("qid"), x.get("source_qid"), "cov", x.get("initial_coverage"), "->", x.get("final_coverage"),
              "rounds", x.get("n_retrieval_rounds"), "stop", x.get("stop_reason"), "missing", x.get("n_missing_final_facts"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())