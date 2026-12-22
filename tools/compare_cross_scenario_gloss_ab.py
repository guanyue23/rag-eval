"""Compare the frozen glossed final summary with the gloss-free rerun summary.
Only reads existing artifacts. Makes no model or network calls."""
from __future__ import annotations
import argparse, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OVERALL_FIELDS = [
    "n_threads", "n_threads_base_pass", "n_threads_full_pass",
    "n_turns", "n_turns_base_pass", "n_turns_full_pass",
    "n_clarify_expected", "n_clarify_base_pass",
    "n_answerable_turns", "n_answerable_base_pass", "n_answerable_sufficient",
    "n_abstain_expected", "n_abstain_base_pass", "n_answerable_final_all_gold",
    "n_gap_expected", "n_gap_recovered", "n_multi_round_turns",
    "n_stage_metrics_available", "n_plan_all_required",
    "mean_plan_collection_coverage", "mean_pre_rerank_coverage",
    "mean_reranked_coverage", "mean_rerank_topk_coverage", "mean_final_coverage",
    "mean_first_round_coverage", "mean_abstain_final_context_coverage",
    "citations_total", "references_in_answer_total", "citations_invalid_total",
    "retrieval_error_events", "cost_cny_sum",
]
MEAN_FIELDS = {
    "mean_plan_collection_coverage", "mean_pre_rerank_coverage", "mean_reranked_coverage",
    "mean_rerank_topk_coverage", "mean_final_coverage", "mean_first_round_coverage",
    "mean_abstain_final_context_coverage",
}

def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def load_jsonl(path):
    p = Path(path)
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

def flt(v):
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return v

def delta(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return round(b - a, 9 if isinstance(a, float) or isinstance(b, float) else 0)
    return None

def field_diff(before, after, keys):
    out = {}
    for k in keys:
        a, b = before.get(k), after.get(k)
        out[k] = {"before": a, "after": b, "delta": delta(a, b)}
    return out

def subset_summary(rows):
    ans = [r for r in rows if not r.get("expected_abstain") and r.get("expected_route") != "clarify"]
    return {
        "n_turns": len(rows),
        "n_turns_base_pass": sum(bool(r.get("base_pass")) for r in rows),
        "n_turns_full_pass": sum(bool(r.get("full_pass")) for r in rows),
        "answerable_base_pass": sum(bool(r.get("base_pass")) for r in ans),
        "answerable_full_pass": sum(bool(r.get("full_pass")) for r in ans),
    }

def transitions(before_rows, after_rows, field):
    b = {r["thread_id"] + "." + r["turn_id"]: r for r in before_rows}
    a = {r["thread_id"] + "." + r["turn_id"]: r for r in after_rows}
    keys = sorted(set(a) & set(b))
    d = {"both_pass": [], "gained": [], "lost": [], "both_fail": []}
    for k in keys:
        x, y = bool(b[k].get(field)), bool(a[k].get(field))
        name = "both_pass" if x and y else "gained" if (not x and y) else "lost" if (x and not y) else "both_fail"
        d[name].append(k)
    return {k: {"n": len(v), "ids": v} for k, v in d.items()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before-summary", default=r"D:/DSH-data/workspace-history_chat/.tmp/final_pre_cleanup_20261221/cross_scenarios_v1_final_summary.json")
    ap.add_argument("--after-summary", default=str(ROOT / "out/cross_scenarios_v1_final_summary.json"))
    ap.add_argument("--before-dataset", default=r"D:/DSH-data/workspace-history_chat/.tmp/final_pre_cleanup_20261221/cross_scenarios_v1_final.jsonl")
    ap.add_argument("--after-dataset", default=str(ROOT / "data/cross_scenarios_v1_final.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "out/cross_scenarios_v1_final_gloss_ab.json"))
    args = ap.parse_args()
    b, a = load_json(args.before_summary), load_json(args.after_summary)
    bd, ad = load_jsonl(args.before_dataset), load_jsonl(args.after_dataset)
    be, ae = b["evaluation"], a["evaluation"]
    bt, at = be["turns"], ae["turns"]
    assert len(bt) == len(at) == 595 and len(bd) == len(ad) == 280
    bk = sorted(r["thread_id"] + "." + r["turn_id"] for r in bt)
    ak = sorted(r["thread_id"] + "." + r["turn_id"] for r in at)
    assert bk == ak and len(set(bk)) == 595
    changed = []
    for x, y in zip(bd, ad):
        assert x["thread_id"] == y["thread_id"] and x["group"] == y["group"]
        for xt, yt in zip(x["turns"], y["turns"]):
            assert xt["turn_id"] == yt["turn_id"]
            if xt["message"] != yt["message"]:
                changed.append(y["thread_id"] + "." + yt["turn_id"])
    changed_set = set(changed)
    assert len(changed) == 46
    b_rows = {r["thread_id"] + "." + r["turn_id"]: r for r in bt}
    a_rows = {r["thread_id"] + "." + r["turn_id"]: r for r in at}
    out = {
        "schema_version": "cross_scenario_gloss_ab.v1",
        "note": "Descriptive paired before/after for one glossed frozen run and one gloss-free rerun; not a randomized causal estimate. Fixed regex/existence checks only.",
        "validation": {
            "same_595_turn_ids": True,
            "changed_turns": len(changed),
            "before_dataset_sha256": b["config"].get("dataset_sha256"),
            "after_dataset_sha256": a["config"].get("dataset_sha256"),
            "after_config_sha256": a["config"].get("dataset_sha256"),
            "after_rows": len(at), "after_readbacks_ok": a.get("readbacks_ok"), "after_run_clean": a.get("run_clean"),
        },
        "cost": {
            "before": {"spent_cny": flt(b["budget"]["spent_cny"]), "calls": b["budget"]["calls"], "input_tokens": b["budget"]["input_tokens"], "output_tokens": b["budget"]["output_tokens"], "wall_seconds": b["wall_seconds"]},
            "after": {"spent_cny": flt(a["budget"]["spent_cny"]), "calls": a["budget"]["calls"], "input_tokens": a["budget"]["input_tokens"], "output_tokens": a["budget"]["output_tokens"], "wall_seconds": a["wall_seconds"]},
        },
        "overall": field_diff(be["overall"], ae["overall"], OVERALL_FIELDS),
        "by_group": {g: field_diff(be["by_group"][g], ae["by_group"][g], OVERALL_FIELDS) for g in sorted(be["by_group"])},
        "changed_subset": {k: {"before": v["before"], "after": v["after"], "delta": v["delta"]} for k, v in zip(["n_turns", "n_turns_base_pass", "n_turns_full_pass", "answerable_base_pass", "answerable_full_pass"], [{"before": x, "after": y, "delta": delta(x, y)} for x, y in zip(subset_summary([b_rows[k] for k in changed]).values(), subset_summary([a_rows[k] for k in changed]).values())])},
        "unchanged_subset_summary": subset_summary([b_rows[k] for k in bk if k not in changed_set]) | {"after": subset_summary([a_rows[k] for k in ak if k not in changed_set])},
        "transitions": {"all": {"base_pass": transitions(bt, at, "base_pass"), "full_pass": transitions(bt, at, "full_pass")}, "changed_subset": {"base_pass": transitions([b_rows[k] for k in changed], [a_rows[k] for k in changed], "base_pass"), "full_pass": transitions([b_rows[k] for k in changed], [a_rows[k] for k in changed], "full_pass")}},
        "changed_turn_ids": changed,
        "changed_turn_rows": [{"key": k, "before": {"base_pass": b_rows[k].get("base_pass"), "full_pass": b_rows[k].get("full_pass"), "final_coverage": b_rows[k].get("final_coverage")}, "after": {"base_pass": a_rows[k].get("base_pass"), "full_pass": a_rows[k].get("full_pass"), "final_coverage": a_rows[k].get("final_coverage")}} for k in changed],
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    ov = out["overall"]
    print("GLOSS AB: base %s -> %s | full %s -> %s | after cost CNY %s" % (ov["n_turns_base_pass"]["before"], ov["n_turns_base_pass"]["after"], ov["n_turns_full_pass"]["before"], ov["n_turns_full_pass"]["after"], out["cost"]["after"]["spent_cny"]))
    print("wrote", args.out)

if __name__ == "__main__":
    main()