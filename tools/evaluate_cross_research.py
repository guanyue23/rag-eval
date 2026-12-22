"""Deterministic rubric evaluation for the cross-collection research pilot.

Reads the frozen question set and model output. No LLM judge, no API calls.
Success = every key fact matches its regex checks AND all cited ids are real
(and at least one citation exists). An expected-abstain question succeeds only
on the exact INSUFFICIENT output. "gold evidence supported" is a separate,
mechanical retrieval diagnostic, not the answer-accuracy measure.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _u(rec: dict) -> tuple[int, int]:
    u = rec.get("usage") or {}
    return (sum(int(v) for k, v in u.items() if str(k).endswith("_in")),
            sum(int(v) for k, v in u.items() if str(k).endswith("_out")))


def evaluate(questions: list[dict], rows: list[dict]) -> dict:
    byq = {r.get("qid"): r for r in rows}
    items = []
    cats = defaultdict(list)
    for q in questions:
        row = byq.get(q["qid"])
        if row is None:
            it = {"qid": q["qid"], "category": q["category"], "success": False,
                  "missing_result": True}
            items.append(it); cats[q["category"]].append(it); continue
        rec = row.get("record") or {}
        ev = rec.get("evidence") or []
        ev_ids = {str(e.get("cid")) for e in ev}
        gold = q.get("gold_by_collection") or {}
        hit_cols_c = []
        miss_cols = []
        for c in q.get("required_collections", []):
            hit = any(f"{c}:{g}" in ev_ids for g in (gold.get(c) or []))
            (hit_cols_c if hit else miss_cols).append(c)
        gold_all = bool(q.get("required_collections")) and not miss_cols
        answer = str(rec.get("answer") or "")
        checks = []
        for ch in q.get("checks") or []:
            passed = any(re.search(rx, answer, re.IGNORECASE) for rx in ch.get("any_regex", []))
            checks.append({"name": ch["name"], "passed": bool(passed)})
        rubric_all = bool(checks) and all(x["passed"] for x in checks)
        abstain = bool(rec.get("abstain"))
        cites = rec.get("citations") or {}
        n_refs = int(cites.get("n_refs", 0)); n_invalid = int(cites.get("n_invalid_refs", 0))
        n_valid = int(cites.get("n_valid_refs", 0))
        citations_valid = n_refs > 0 and n_invalid == 0
        if q.get("expected_abstain"):
            success = abstain
        else:
            success = bool(rubric_all and not abstain and citations_valid)
        ui, uo = _u(rec)
        it = {
            "qid": q["qid"], "category": q["category"], "success": bool(success),
            "expected_abstain": bool(q.get("expected_abstain")),
            "abstain": abstain, "rubric_pass": bool(rubric_all),
            "gold_evidence_all": bool(gold_all),
            "gold_hit_collections": hit_cols_c, "gold_missing_collections": miss_cols,
            "checks": checks, "stop_reason": rec.get("stop_reason", ""),
            "n_retrieval_rounds": rec.get("n_retrieval_rounds", 0),
            "n_evidence": rec.get("n_evidence", len(ev)),
            "n_refs": n_refs, "n_valid_refs": n_valid, "n_invalid_refs": n_invalid,
            "citations_valid": bool(citations_valid),
            "n_queries": len(rec.get("queries") or []),
            "input_tokens": ui, "output_tokens": uo,
            "cost_cny": str(row.get("cost_cny", "")),
            "answer": answer[:1500],
        }
        items.append(it); cats[q["category"]].append(it)

    def agg(xs: list[dict]) -> dict:
        n = len(xs)
        ans = [x for x in xs if not x.get("expected_abstain")]
        ins = [x for x in xs if x.get("expected_abstain")]
        return {
            "n": n,
            "n_success": sum(bool(x.get("success")) for x in xs),
            "success_rate": round(sum(bool(x.get("success")) for x in xs) / n, 4) if n else None,
            "n_gold_evidence_all": sum(bool(x.get("gold_evidence_all")) for x in xs),
            "gold_evidence_all_rate": round(sum(bool(x.get("gold_evidence_all")) for x in xs) / n, 4) if n else None,
            "answerable_n": len(ans),
            "answerable_rubric_pass": sum(bool(x.get("rubric_pass")) for x in ans),
            "answerable_rubric_pass_rate": round(sum(bool(x.get("rubric_pass")) for x in ans) / len(ans), 4) if ans else None,
            "answerable_citation_valid": sum(bool(x.get("citations_valid")) for x in ans),
            "answerable_citation_valid_rate": round(sum(bool(x.get("citations_valid")) for x in ans) / len(ans), 4) if ans else None,
            "answerable_success": sum(bool(x.get("success")) for x in ans),
            "answerable_success_rate": round(sum(bool(x.get("success")) for x in ans) / len(ans), 4) if ans else None,
            "expected_abstain_n": len(ins),
            "expected_abstain_correct": sum(bool(x.get("abstain")) for x in ins),
            "multi_round_n": sum(int(x.get("n_retrieval_rounds") or 0) >= 2 for x in xs),
            "total_input_tokens": sum(int(x.get("input_tokens") or 0) for x in xs),
            "total_output_tokens": sum(int(x.get("output_tokens") or 0) for x in xs),
        }

    overall = agg(items)
    by_category = {k: agg(v) for k, v in sorted(cats.items())}
    stops = Counter(x.get("stop_reason", "") for x in items)
    rounds = Counter(int(x.get("n_retrieval_rounds") or 0) for x in items)
    cost_total = sum(Decimal(str(x.get("cost_cny") or "0")) for x in items)
    # Prefer the ledger snapshot recorded after the last result row (covers rejected/abort costs).
    last_budget = (rows[-1].get("budget_after") if rows else None) or {}
    out = {
        "n_questions": len(questions), "n_results_found": sum(1 for q in questions if q["qid"] in byq),
        "overall": overall, "by_category": by_category,
        "stop_reason_counts": dict(stops), "retrieval_round_counts": {str(k): v for k, v in sorted(rounds.items())},
        "multi_round_qids": [x["qid"] for x in items if int(x.get("n_retrieval_rounds") or 0) >= 2],
        "usage": {"input_tokens": overall["total_input_tokens"], "output_tokens": overall["total_output_tokens"],
                  "cost_cny_from_rows": str(cost_total),
                  "budget_snapshot": last_budget},
        "criteria": "success(answerable)=all regex checks pass + not abstain + >=1 citation and zero invalid ids; success(insufficient)=exact INSUFFICIENT",
        "items": items,
    }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(ROOT / "data" / "cross_research_questions.jsonl"))
    ap.add_argument("--results", default=str(ROOT / "out" / "cross_research_v1_results.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "out" / "cross_research_v1_eval_summary.json"))
    args = ap.parse_args(argv)
    qs = load_jsonl(Path(args.questions)); rows = load_jsonl(Path(args.results))
    s = evaluate(qs, rows)
    Path(args.out).write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    o = s["overall"]
    print("CROSS RESEARCH EVAL | results", s["n_results_found"], "/", s["n_questions"])
    print("success", o["n_success"], "/", o["n"], "| gold evidence all", o["n_gold_evidence_all"], "/", o["n"],
          "| multi-round questions", o["multi_round_n"])
    print("answerable rubric pass", o["answerable_rubric_pass"], "/", o["answerable_n"],
          "| citation-valid", o["answerable_citation_valid"], "/", o["answerable_n"],
          "| answerable success", o["answerable_success"], "/", o["answerable_n"])
    print("expected insufficient correct", o["expected_abstain_correct"], "/", o["expected_abstain_n"])
    for k, v in s["by_category"].items():
        print("CAT", k, "success", v["n_success"], "/", v["n"], "gold", v["n_gold_evidence_all"],
              "rubric", v["answerable_rubric_pass"], "/", v["answerable_n"],
              "multi-round", v["multi_round_n"])
    print("STOP", s["stop_reason_counts"], "ROUNDS", s["retrieval_round_counts"])
    print("USAGE in", o["total_input_tokens"], "out", o["total_output_tokens"],
          "cost_from_rows", s["usage"]["cost_cny_from_rows"])
    fails = [x["qid"] for x in s["items"] if not x.get("success")]
    print("FAILS", fails)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
