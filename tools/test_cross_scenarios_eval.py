"""No-model unit tests for the scenario evaluator and dataset validation."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import evaluate_cross_scenarios as ev  # noqa: E402
from run_cross_scenarios import validate_dataset  # noqa: E402

DEV = ROOT / "data" / "cross_scenarios_v1_dev.jsonl"
N = 0


def ok(cond, msg):
    global N
    assert cond, msg
    N += 1
    print("PASS", msg)


def spec(*, gold=("book:g1", "book:g2"), req=("book",), abstain=False,
         pattern="alpha", gap=False, anchor=None, route="retrieve"):
    if route == "clarify":
        return {"turn_id": "t1", "message": "which?", "expect": {
            "status": "needs_clarification", "route": "clarify", "expected_abstain": False,
            "required_collections": [], "gold_cids": [], "checks": [],
            "clarification_any": ["哪一|哪一个"], "anchor_any": anchor or []}}
    e = {"status": "completed", "route": "retrieve", "expected_abstain": abstain,
         "required_collections": list(req), "gold_cids": list(gold),
         "checks": [] if abstain else [{"name": "rule", "any_regex": [pattern]}]}
    if gap:
        e["expect_gap"] = True
    if anchor:
        e["anchor_any"] = anchor
    return {"turn_id": "t1", "message": "question", "expect": e}


def event(*, pre=("g1",), rr=("g1",), selected=("g1",), top_k=2, round_no=1, col="book"):
    return {"collection": col, "query": "q", "round": round_no, "error": None,
            "hits": [{"cid": col + ":" + x} for x in selected],
            "diagnostics": {"schema_version": 1, "collection": col, "route": "hybrid", "top_k": top_k,
                            "n_pre_rerank": len(pre), "n_reranked": len(rr), "n_selected": len(selected),
                            "pre_rerank": [{"pool_rank": i + 1, "raw_id": x} for i, x in enumerate(pre)],
                            "reranked": [{"rerank_rank": i + 1, "raw_id": x} for i, x in enumerate(rr)],
                            "selected": [{"rank": i + 1, "raw_id": x} for i, x in enumerate(selected)]}}


def resp(events, evidence_ids, answer, *, sufficient=True, stop="sufficient",
         abstain=None, resolved="question", clarify=None, status="completed", route="retrieve"):
    if route == "clarify":
        return {"status": status, "route": route, "answer": None, "abstain": False,
                "research": None, "citations": [], "clarification": clarify,
                "resolved_question": None, "usage": {"research": {"calls": 0}}}
    if abstain is None:
        abstain = answer.strip(" .") == "INSUFFICIENT"
    ev_ids = set(evidence_ids)
    raw = ev._CITE_RE.findall(answer)
    valid = [x for x in raw if x in ev_ids]
    invalid = [x for x in raw if x not in ev_ids]
    rec = {"question": "question", "answer": answer, "stop_reason": stop, "sufficient": sufficient,
           "abstain": abstain, "n_retrieval_rounds": max([e["round"] for e in events] or [0]),
           "n_evidence": len(evidence_ids), "queries": [],
           "evidence": [{"cid": x} for x in evidence_ids],
           "usage": {}, "n_plan": 1, "n_assess": len(events), "n_answer": 1,
           "trace": [{"stage": "plan", "queries": [{"collection": "book", "query": "q"}],
                      "fallback": False, "raw_ok": True}],
           "retrieval_events": events,
           "citations": {"n_refs": len(raw), "n_valid_refs": len(valid), "n_invalid_refs": len(invalid),
                         "invalid": invalid[:10], "n_unique_valid": len(set(valid))}}
    return {"status": status, "route": route, "answer": answer, "abstain": abstain,
            "research": rec, "citations": [{"cid": x} for x in dict.fromkeys(valid)],
            "clarification": None, "resolved_question": resolved,
            "usage": {"research": {"calls": 1}}}


def row(response, http=200):
    return {"http_status": http, "response": response, "cost_cny": "0.001"}


def analyze(spec_turn, response):
    return ev.evaluate_turn(spec_turn, row(response), "syn", "syn_group", "syn", 0)


# ---- full two-round retrieval path ------------------------------------------------
e1 = event(pre=("g1",), rr=("g1",), selected=("g1",), round_no=1)
e2 = event(pre=("g2",), rr=("g2",), selected=("g2",), round_no=2)
r = resp([e1, e2], ["book:g1", "book:g2"], "alpha [book:g1] [book:g2]")
t = analyze(spec(gap=True), r)
ok(t["base_pass"] and t["full_pass"], "two-round full path passes; final gold coverage=1")
ok(t["pre_rerank_coverage"] == 1.0 and t["reranked_coverage"] == 1.0 and t["final_coverage"] == 1.0,
   "pre-rerank pool, reranked pool and final evidence coverage all become 1 after union")
ok(t["first_round_coverage"] == 0.5 and t["round_count"] == 2 and t["multi_round"],
   "first-round coverage stays 0.5 while final coverage is 1, multi-round flagged")
ok(t["cause_of_gap_recovery"] and t["new_gold_by_round"] == {"1": 1, "2": 1},
   "gap recovery records one new gold chunk in round 2")

# same evidence, but gap was not expected: still full pass and no recovery label
t2 = analyze(spec(gap=False), r)
ok(t2["full_pass"] and not t2["cause_of_gap_recovery"], "gap label only applies to expect_gap turns")

# first round already complete, but expect_gap says it should need a second round
r_early = resp([event(pre=("g1", "g2"), rr=("g1", "g2"), selected=("g1", "g2"), round_no=1,
                      top_k=2), e2], ["book:g1", "book:g2"], "alpha [book:g1]")
t3 = analyze(spec(gap=True), r_early)
ok(t3["base_pass"] and not t3["full_pass"] and any("gap" in x for x in t3["stage_failures"]),
   "expected gap is a separate stage failure even when answer is correct")

# wrong regex fails base, full too
r_wrong = resp([e1, e2], ["book:g1", "book:g2"], "beta [book:g1]")
t4 = analyze(spec(), r_wrong)
ok(not t4["base_pass"] and not t4["full_pass"], "answer regex mismatch fails turn")

# missing final gold: base can pass with a valid partial answer, full must fail
r_part = resp([e1], ["book:g1"], "alpha [book:g1]")
t5 = analyze(spec(), r_part)
ok(t5["base_pass"] and not t5["full_pass"] and t5["final_coverage"] == 0.5,
   "final evidence missing one gold chunk fails full pass but not answer checks")

# rerank top20 has both, top-k/dedup only keeps one
ed = event(pre=("g1", "g2"), rr=("g1", "g2"), selected=("g1",), top_k=2)
rd = resp([ed], ["book:g1"], "alpha [book:g1]")
td = analyze(spec(), rd)
ok(td["reranked_coverage"] == 1.0 and td["rerank_topk_coverage"] == 1.0 and td["final_coverage"] == 0.5,
   "dedup/final cut is visible: after rerank=1, pre-dedup top-k=1, final=.5")
ok(td["dedup_or_cut_gold"] == 1 and not td["full_pass"], "one gold chunk recorded as lost by dedup/final cut")

# missing diagnostics should be explicit, not silently scored 0
nod = copy.deepcopy(e1); nod["diagnostics"] = {}
tnd = analyze(spec(), resp([nod], ["book:g1"], "alpha [book:g1]"))
ok(not tnd["stage_metrics_available"] and tnd["pre_rerank_coverage"] is None
   and "missing stage diagnostics" in tnd["stage_failures"], "missing stage diagnostics flagged explicitly")

# ---- citations --------------------------------------------------------------------
# duplicate inline refs: n_refs=3 but response list has 2 unique valid cids
rdup = resp([e1, e2], ["book:g1", "book:g2"], "alpha [book:g1] [book:g1] [book:g2]")
tdup = analyze(spec(), rdup)
ok(tdup["base_pass"] and tdup["full_pass"] and tdup["references_in_answer"] == 3 and tdup["citations_total"] == 2,
   "duplicate citations: occurrence count 3 and unique displayed list 2 both accepted")
rbad = resp([e1, e2], ["book:g1", "book:g2"], "alpha [book:g1] [book:not_evidence]")
tbad = analyze(spec(), rbad)
ok(not tbad["base_pass"] and tbad["citations_invalid_independent"] == 1,
   "citation id absent from evidence fails even if response display list omits invalid id")

# ---- abstain ----------------------------------------------------------------------
ra = resp([e1], ["book:g1"], "INSUFFICIENT", sufficient=False, stop="max_rounds", abstain=True)
ta = analyze(spec(gold=("book:g1",), abstain=True, pattern="never"), ra)
ok(ta["base_pass"] and ta["full_pass"] and ta["actual_abstain"] is True and ta["sufficient"] is False,
   "expected abstain passes only with INSUFFICIENT marker and sufficient=false")
rnot = resp([e1], ["book:g1"], "I do not know", sufficient=False, stop="max_rounds", abstain=True)
tn = analyze(spec(gold=("book:g1",), abstain=True, pattern="never"), rnot)
ok(not tn["base_pass"] and any("INSUFFICIENT" in x for x in tn["base_failures"]),
   "abstain with a non-exact answer string fails base")
rsuf = resp([e1], ["book:g1"], "INSUFFICIENT", sufficient=True, stop="sufficient", abstain=True)
ts = analyze(spec(gold=("book:g1",), abstain=True, pattern="never"), rsuf)
ok(ts["base_pass"] and not ts["full_pass"], "abstain with sufficient=true fails stage condition")

# ---- clarify ----------------------------------------------------------------------
rc = resp([], [], "", route="clarify", status="needs_clarification", clarify="请问您指哪一个值？")
tc = analyze(spec(route="clarify"), rc)
ok(tc["base_pass"] and tc["full_pass"] and tc["stage_pass"] is None and tc["citations_total"] == 0,
   "clarify with matching wording passes without retrieval or citations")
rc2 = resp([], [], "", route="clarify", status="needs_clarification", clarify="请补充信息")
tc2 = analyze(spec(route="clarify"), rc2)
ok(not tc2["base_pass"], "clarify without expected wording fails")
rc3 = dict(rc); rc3["research"] = {"answer": "oops"}
tc3 = analyze(spec(route="clarify"), rc3)
ok(not tc3["base_pass"] and "clarify includes research" in tc3["base_failures"],
   "clarify that unexpectedly includes research fails")
rc4 = dict(rc); rc4["usage"] = {"research": {"calls": 1}}
tc4 = analyze(spec(route="clarify"), rc4)
ok(not tc4["base_pass"] and "clarify made research calls" in tc4["base_failures"],
   "clarify that spends research calls fails")

# ---- aggregation / thread grouping / missing rows ---------------------------------
th = {"thread_id": "syn", "group": "syn_group", "scenario": "synthetic", "turns": [spec()]}
full = ev.evaluate([dict(row(r), dataset_thread_id="syn", turn_id="t1")], [th])
ok(full["overall"]["n_threads_full_pass"] == 1 and full["overall"]["n_turns_full_pass"] == 1
   and full["by_group"]["syn_group"]["n_turns_base_pass"] == 1, "aggregate counts one fully passing thread")
miss = ev.evaluate([], [th])
ok(miss["overall"]["n_turns_base_pass"] == 0 and miss["overall"]["n_turns"] == 1
   and miss["threads"][0]["failed_base_turns"] == ["t1"], "missing result row is a failure, not excluded")
dupe = ev.evaluate([dict(row(r), dataset_thread_id="syn", turn_id="t1"), dict(row(r), dataset_thread_id="syn", turn_id="t1")], [th])
ok(dupe["overall"]["n_turns_base_pass"] == 0 and any("duplicate" in x for x in dupe["turns"][0]["base_failures"]),
   "duplicate rows for one turn are flagged")
# pre-rerank stricter than final is captured separately (pool .5, final 1)
rr_half = event(pre=("g1",), rr=("g1", "g2"), selected=("g1", "g2"), round_no=1, top_k=2)
thalf = analyze(spec(), resp([rr_half], ["book:g1", "book:g2"], "alpha [book:g1]"))
ok(thalf["pre_rerank_coverage"] == 0.5 and thalf["reranked_coverage"] == 1.0 and thalf["final_coverage"] == 1.0,
   "candidate recall, post-rerank recall and final recall are separate numbers")

# ---- real dev dataset static validation only; zero model calls --------------------
threads = ev.load_jsonl(DEV)
stats = validate_dataset(threads)
ok(stats["n_threads"] == 24 and stats["n_turns"] == 52 and len(stats["by_group_threads"]) == 8,
   "real dev dataset validates: 24 threads, 52 turns, 8 groups")
empty = ev.evaluate([], threads)
ok(empty["overall"]["n_threads"] == 24 and empty["overall"]["n_turns"] == 52
   and empty["overall"]["n_turns_base_pass"] == 0, "real dev dataset empty-result pass reports all missing")
print(f"ALL CROSS SCENARIO EVALUATOR TESTS PASSED: {N} assertions (no LLM API)")
