"""Offline v2 re-score of the archived final answers (no model/API call).

Reads the saved final responses and the human-reviewed v2 rubric dataset, writes
a new summary beside the frozen v1 summary.  It never overwrites the original
summary, result rows, checkpoint, or original dataset.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import evaluate_cross_scenarios as ev1  # noqa: E402
import evaluate_cross_scenarios_v2 as ev2  # noqa: E402

DATA_V1 = ROOT / "data" / "cross_scenarios_v1_final.jsonl"
DATA_V2 = ROOT / "data" / "cross_scenarios_v1_final_evalfix_v2.jsonl"
RESULTS = ROOT / "out" / "cross_scenarios_v1_final_results.jsonl"
SUMMARY_V1 = ROOT / "out" / "cross_scenarios_v1_final_summary.json"
SUMMARY_V2 = ROOT / "out" / "cross_scenarios_v1_final_evalfix_v2_summary.json"

DATA_V1_SHA = "427aa9c905f386082f44dd97d38ed914ad134d9dbe4bd59123208ef4cc1c76d6"
DATA_V2_SHA = "d4e9792387a9ac44a8223081b428081af9adca430f30e96a32490cb41b4dbf40"
RESULTS_SHA = "288ed18e96c0b8441b258904583e9d3814a984f47c278de1d7a731941d6cdf38"
SUMMARY_V1_SHA = "a122b34e2074aa5001be72ccf2464e389ab081a76308fb067ec04746239f5b56"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _brief(block: dict) -> dict:
    keys = [
        "n_threads", "n_threads_base_pass", "n_threads_full_pass",
        "n_turns", "n_turns_base_pass", "n_turns_full_pass",
        "n_clarify_expected", "n_clarify_base_pass",
        "n_answerable_turns", "n_answerable_base_pass", "n_answerable_sufficient",
        "n_abstain_expected", "n_abstain_base_pass",
        "n_answerable_final_all_gold", "n_gap_expected", "n_gap_recovered",
        "n_multi_round_turns",
    ]
    return {k: block.get(k) for k in keys}


def main() -> int:
    assert _sha(DATA_V1) == DATA_V1_SHA, "frozen v1 dataset changed"
    assert _sha(DATA_V2) == DATA_V2_SHA, "v2 correction dataset changed"
    assert _sha(RESULTS) == RESULTS_SHA, "archived final result rows changed"
    assert _sha(SUMMARY_V1) == SUMMARY_V1_SHA, "original official summary changed"

    rows = ev1.load_jsonl(RESULTS)
    threads_v1 = ev1.load_jsonl(DATA_V1)
    threads_v2 = ev1.load_jsonl(DATA_V2)
    old_doc = json.loads(SUMMARY_V1.read_text(encoding="utf-8"))
    old_eval = old_doc["evaluation"]
    new_eval = ev2.evaluate(rows, threads_v2)

    old_map = {(t["thread_id"], t["turn_id"]): t for t in old_eval["turns"]}
    new_map = {(t["thread_id"], t["turn_id"]): t for t in new_eval["turns"]}
    assert set(old_map) == set(new_map) and len(new_map) == 595
    gained_base = sorted(k for k in old_map if not old_map[k]["base_pass"] and new_map[k]["base_pass"])
    lost_base = sorted(k for k in old_map if old_map[k]["base_pass"] and not new_map[k]["base_pass"])
    gained_full = sorted(k for k in old_map if not old_map[k]["full_pass"] and new_map[k]["full_pass"])
    lost_full = sorted(k for k in old_map if old_map[k]["full_pass"] and not new_map[k]["full_pass"])

    changed = []
    for a, b in zip(threads_v1, threads_v2):
        for ta, tb in zip(a["turns"], b["turns"]):
            if ta != tb:
                changed.append(a["thread_id"] + "." + ta["turn_id"])

    report = {
        "schema_version": "cross_scenario_evalfix_rescore.v2",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "rules_version": "v2",
        "scope": "Offline re-score of the same saved final answers; no model or API call, no answer/result rewrite.",
        "usage": {"model_calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_cny": "0.000000"},
        "inputs": {
            "results": {"path": "out/cross_scenarios_v1_final_results.jsonl", "sha256": RESULTS_SHA,
                        "n_rows": len(rows), "unchanged": True},
            "dataset_v1": {"path": "data/cross_scenarios_v1_final.jsonl", "sha256": DATA_V1_SHA,
                           "unchanged": True, "is_official_old": True},
            "dataset_v2": {"path": "data/cross_scenarios_v1_final_evalfix_v2.jsonl", "sha256": DATA_V2_SHA,
                           "bytes": DATA_V2.stat().st_size, "changed_turns": len(changed)},
            "old_summary": {"path": "out/cross_scenarios_v1_final_summary.json", "sha256": SUMMARY_V1_SHA,
                            "unchanged": True, "is_official_old": True},
        },
        "change_scope": {
            "what": "Only answer-check regexes or two misplaced checks changed; 37 turns differ in the v2 dataset.",
            "unchanged_fields": ["message", "gold_cids", "expected_abstain", "route", "status", "expect_gap"],
            "changed_turn_keys": sorted(changed),
        },
        "old_overall": old_eval["overall"],
        "old_by_group": old_eval["by_group"],
        "new_overall": new_eval["overall"],
        "delta_overall": _brief(new_eval["overall"]),
        "gains": {
            "base_pass_gained": ["%s.%s" % k for k in gained_base],
            "full_pass_gained": ["%s.%s" % k for k in gained_full],
            "base_pass_lost": ["%s.%s" % k for k in lost_base],
            "full_pass_lost": ["%s.%s" % k for k in lost_full],
            "n_base_gained": len(gained_base), "n_full_gained": len(gained_full),
            "n_base_lost": len(lost_base), "n_full_lost": len(lost_full),
        },
        "evaluation": new_eval,
        "measurement_note": (
            "base_pass = route/status/answer checks/abstain flag/citation existence (corrected answer-only proxy); "
            "full_pass additionally requires the old process conditions (sufficient/stop fields and fixed gold "
            "coverage). Regex, citation-existence, and gold coverage are deterministic mechanical checks, NOT a "
            "semantic correctness judgement. RAGAS was not run."
        ),
    }
    SUMMARY_V2.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    design = {
        "schema_version": "cross_scenario_evalfix_v2.design",
        "created_by": "tools/build_cross_scenarios_final_evalfix_v2.py",
        "parent": "data/cross_scenarios_v1_final.jsonl",
        "parent_sha256": DATA_V1_SHA,
        "file": "data/cross_scenarios_v1_final_evalfix_v2.jsonl",
        "sha256": DATA_V2_SHA,
        "bytes": DATA_V2.stat().st_size,
        "changed_turns": len(changed),
        "changed_turn_keys": sorted(changed),
        "why": (
            "Human review of the saved final answers found 24 expected-gap turns whose first round already "
            "covered all gold and 34 answer-only false negatives (12 natural-language refusals, 20 answer "
            "regex/synonym misses, 2 misplaced news checks). Correct the expectation checks without changing "
            "questions, gold evidence, answers, routes, thresholds, or model outputs."
        ),
        "does_not_modify_official_v1": True,
        "model_calls": 0,
    }
    design_path = ROOT / "data" / "cross_scenarios_v1_final_evalfix_v2.design.json"
    design_path.write_text(json.dumps(design, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("wrote", SUMMARY_V2, SUMMARY_V2.stat().st_size, "bytes sha256", _sha(SUMMARY_V2))
    print("wrote", design_path, design_path.stat().st_size, "bytes sha256", _sha(design_path))
    print("old -> new overall:", json.dumps(_brief(new_eval["overall"]), ensure_ascii=False))
    print("gained base/full", len(gained_base), len(gained_full), "lost", len(lost_base), len(lost_full))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
