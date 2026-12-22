"""Regression checks for the corrected (v2) evaluator and correction dataset.

Pure offline tests: load archived final outputs, rescore them with v2 rules,
and compare with the frozen v1 result.  No LLM/API is called.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import evaluate_cross_scenarios as ev1  # noqa: E402
import evaluate_cross_scenarios_v2 as ev2  # noqa: E402

N = 0
V1_SHA = "427aa9c905f386082f44dd97d38ed914ad134d9dbe4bd59123208ef4cc1c76d6"
V2_SHA = "d4e9792387a9ac44a8223081b428081af9adca430f30e96a32490cb41b4dbf40"
RESULTS_SHA = "288ed18e96c0b8441b258904583e9d3814a984f47c278de1d7a731941d6cdf38"
OLD_SUMMARY_SHA = "a122b34e2074aa5001be72ccf2464e389ab081a76308fb067ec04746239f5b56"


def ok(cond, msg):
    global N
    assert cond, msg
    N += 1
    print("PASS", msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


v1p = ROOT / "data" / "cross_scenarios_v1_final.jsonl"
v2p = ROOT / "data" / "cross_scenarios_v1_final_evalfix_v2.jsonl"
resp = ROOT / "out" / "cross_scenarios_v1_final_results.jsonl"
sp = ROOT / "out" / "cross_scenarios_v1_final_summary.json"
ok(sha(v1p) == V1_SHA, "original frozen v1 dataset unchanged")
ok(sha(v2p) == V2_SHA, "corrected v2 dataset hash fixed")
ok(sha(resp) == RESULTS_SHA, "same saved final responses unchanged")
ok(sha(sp) == OLD_SUMMARY_SHA, "original official summary remains unchanged")

import json  # noqa: E402

old = json.loads(sp.read_text(encoding="utf-8"))["evaluation"]
v1 = ev1.load_jsonl(v1p)
v2 = ev1.load_jsonl(v2p)
rows = ev1.load_jsonl(resp)

changed = []
for a, b in zip(v1, v2):
    assert a["thread_id"] == b["thread_id"] and a["group"] == b["group"]
    assert len(a["turns"]) == len(b["turns"])
    for ta, tb in zip(a["turns"], b["turns"]):
        assert ta["turn_id"] == tb["turn_id"] and ta["message"] == tb["message"]
        ea, eb = ta["expect"], tb["expect"]
        for key in set(ea) | set(eb):
            if key != "checks":
                assert ea.get(key) == eb.get(key), (a["thread_id"], ta["turn_id"], key)
        if ta != tb:
            changed.append(a["thread_id"] + "." + ta["turn_id"])
ok(len(changed) == 37, "only 37 turns changed and only their answer-check rubric changed")
ok(len(v1) == len(v2) == 280 and sum(len(t["turns"]) for t in v2) == 595,
   "same 280 threads / 595 turns; no question/gold/route/abstain/gap edits")
ok(changed and "final_br_D6.t1" in changed and "final_br_D7.t1" in changed
   and "final_clear_21.t2" in changed, "three hand-inspected per-turn edits are present")

a = ev1.evaluate(rows, v1)
b = ev2.evaluate(rows, v2)
ok(a["overall"] == old["overall"], "v1 default reproduces frozen old summary overall counts")
ok((b["overall"]["n_turns_base_pass"], b["overall"]["n_turns_full_pass"]) == (576, 503),
   "v2 offline rescore: 576/595 base, 503/595 full")
ok((b["overall"]["n_threads_base_pass"], b["overall"]["n_threads_full_pass"]) == (262, 202),
   "v2 offline rescore: 262/280 thread base, 202/280 thread full")
ok(b["overall"]["n_answerable_base_pass"] == 472 and b["overall"]["n_abstain_base_pass"] == 69,
   "answerable base 472/490, abstain base 69/70; clarify remains 35/35")
ok(b["overall"]["n_gap_recovered"] == 8 and b["overall"]["n_multi_round_turns"] == 137
   and b["overall"]["n_answerable_sufficient"] == 464
   and b["overall"]["n_answerable_final_all_gold"] == 434,
   "v2 changes only pass decisions; underlying rounds/gold/sufficiency counts unchanged")

amap = {(t["thread_id"], t["turn_id"]): t for t in a["turns"]}
bmap = {(t["thread_id"], t["turn_id"]): t for t in b["turns"]}
assert set(amap) == set(bmap) and len(amap) == 595
gained_base = sorted(k for k in amap if not amap[k]["base_pass"] and bmap[k]["base_pass"])
lost_base = sorted(k for k in amap if amap[k]["base_pass"] and not bmap[k]["base_pass"])
gained_full = sorted(k for k in amap if not amap[k]["full_pass"] and bmap[k]["full_pass"])
lost_full = sorted(k for k in amap if amap[k]["full_pass"] and not bmap[k]["full_pass"])
ok(len(gained_base) == 34 and not lost_base, "base pass gains exactly 34 and loses none")
ok(len(gained_full) == 41 and not lost_full, "full pass gains exactly 41 and loses none")

# 1) Early coverage: expected_gap is only a process expectation if first round is short.
gap_keys = [k for k, t in bmap.items() if t["expected_gap"]]
already = {k: t for k, t in bmap.items() if k in gap_keys and t["first_round_coverage"] == 1}
ok(len(gap_keys) == 35 and len(already) == 24, "24 expected-gap turns already cover all gold in round 1")
ok(all(t["full_pass"] for t in already.values()),
   "all 24 already-covered expected-gap turns now pass instead of failing for no gap")
still_gap = [k for k in gap_keys if bmap[k]["first_round_coverage"] is not None
             and bmap[k]["first_round_coverage"] < 1]
ok(len(still_gap) == 11 and sum(bmap[k]["full_pass"] for k in still_gap) == 7,
   "remaining 11 actual first-round gaps: 7 full pass, 4 still fail")
old_gap_fail_new_pass = [k for k in gained_full if k[1] == "t1" and k[0].startswith("final_gap_")]
ok(len(old_gap_fail_new_pass) == 24, "gap-label fix accounts for 24 of 41 full-pass gains")
ok(all("expected second-round gap recovery did not happen" in amap[k]["stage_failures"]
       for k in old_gap_fail_new_pass), "these 24 were old gap-label failures only")

# 2) NFKC answer text normalisation accepts real superscript LR but still matches content.
for k in [("final_clear_32", "t1"), ("final_par_21", "t2"), ("final_par_32", "t1")]:
    t = bmap[k]
    ok((not amap[k]["base_pass"]) and t["base_pass"] and t["semantic_abstain"] is False,
       f"{k[0]}.{k[1]} superscript-notation answer passes under NFKC")
ok("10⁻⁵" in bmap[("final_clear_32", "t1")]["answer"],
   "superscript-minus answer recorded in saved response")
ok(bmap[("final_clear_32", "t1")]["answer_check_text_normalized"] is True,
   "NFKC-normalised answer is flagged for regex matching")

# 3) Explicit natural-language refusals are accepted only in v2; a real answer is not.
abstain_keys = [k for k, t in bmap.items() if t["expected_abstain"]]
new_abst = sorted(k for k in abstain_keys if not amap[k]["base_pass"] and bmap[k]["base_pass"])
ok(len(new_abst) == 12 and all(bmap[k]["semantic_abstain"] for k in new_abst),
   "12 natural-language refusals become base passes; all marked semantic_abstain")
ok(("final_abstain_29", "t2") in abstain_keys and not bmap[("final_abstain_29", "t2")]["base_pass"]
   and not bmap[("final_abstain_29", "t2")]["semantic_abstain"],
   "final_abstain_29.t2 (actual answer) still fails; refusal rule is not blanket")
ok(all(t["base_pass"] for t in bmap.values() if t["expected_abstain"] and t["semantic_abstain"]),
   "all expected-abstain turns judged semantic refusal pass base")
# The phrase helper is a refusal cue, not a global semantic classifier: it
# also fires on answers that say "the documents do not give X" inside a
# partial answer.  v2 only consults it in the expected_abstain branch; other
# branches keep their original checks (covered by the unchanged pass counts).
ok(all(not t["actual_abstain"] for t in bmap.values()
       if t["expected_abstain"] is False and t["base_pass"] and t["semantic_abstain"]),
   "phrase-helper hits on passing answerable turns do not alter their pass decision")

# 4) Remaining base failures and post-correction full failures.
base_fail = sorted(k for k in bmap if not bmap[k]["base_pass"])
ok(len(base_fail) == 19, "19 base failures remain (old 53 -> new 19)")
ok(len([k for k in base_fail if bmap[k]["base_failures"] == ["missing citations for answerable turn"]]) == 8,
   "8 remaining base failures are citation-existence only")
ok(len([k for k in bmap if bmap[k]["base_pass"] and not bmap[k]["full_pass"]]) == 73,
   "73 turns pass answers but still miss process/stage conditions")
ok(("final_three_04", "t1") in base_fail and ("final_amb_13", "t3") in base_fail
   and ("final_par_29", "t1") not in base_fail, "remaining content mistakes stay failed; answer-only false negatives fixed")

print(f"ALL CROSS SCENARIO EVAL-V2 TESTS PASSED: {N} assertions (no LLM API)")
