"""Offline per-stage evaluator for cross-collection multi-turn scenarios.

Reads the raw /api/chat result rows and the frozen scenario file. It never calls a
model. It separates:
  * answer/route/clarify/citation-existence checks;
  * per-stage gold evidence coverage from retrieval diagnostics;
  * stop/abstain/multi-round conditions.
Regex answer checks are deterministic rules, not a semantic judge.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import sys
import unicodedata


GROUPS = (
    "clear_reference", "true_ambiguity", "cross_turn_synthesis",
    "parallel_two_source", "bridge_two_source", "three_source",
    "gap_second_round", "insufficient_abstain",
)


def _int(value, default=0):
    try:
        return int(value)
    except Exception:
        return default


def _ratio(num, den):
    return None if not den else round(float(num) / float(den), 6)


def _mean(values):
    vals = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return round(sum(vals) / len(vals), 6) if vals else None


def _dec(value):
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return Decimal(0)


_CITE_RE = re.compile(r"\[((?:book|hetero|news):[^\]\s]+)\]")


def _natural_language_abstention(answer):
    """Recognise a qualified refusal in v2; this is not a truth judge.

    The UI prompt asks for the literal marker INSUFFICIENT, but earlier final
    answers often said that the cited source did not provide the requested
    number.  Human review confirmed 12 such turns.  This guard only looks for
    an explicit missing-information statement; it does not award a pass just
    because a question was marked expected_abstain.
    """
    text = str(answer or "").strip()
    if not text or text.strip(" .") == "INSUFFICIENT":
        return False
    if re.match(r"^\s*(?:没有|否)[，,。.!！:：]", text):
        return True
    zh_neg = r"(?:并未|未|没有|没能|无法|不能)"
    zh_say = r"(?:给出|提供|报告|提及|说明|透露|指明|列明|回答|确定|判断|查到|找到|获得|写明|提到)"
    if re.search(zh_neg + r"[^。；;\n]{0,30}" + zh_say, text):
        return True
    en_neg = r"(?:does not|did not|doesn't|didn't|doesn’t|not|cannot|can't|can not|unable to)"
    en_say = r"(?:give|giving|provide|providing|report|reporting|mention|mentioning|state|stating|specify|specifying|include|including|say|saying|determine|answer)"
    if re.search(en_neg + r"\b" + en_say + r"\b", text, re.IGNORECASE):
        return True
    if re.search(r"\bwithout\s+(?:giving|providing|reporting|mentioning|stating|specifying)\b", text, re.IGNORECASE):
        return True
    if re.search(r"\bno\b[^.!?\n]{0,60}\b(?:is|are|was|were)\s+(?:given|provided|reported|mentioned|specified|stated)\b", text, re.IGNORECASE):
        return True
    return False


def _regex_any(patterns, text):
    return any(re.search(str(p), str(text), re.IGNORECASE) for p in (patterns or []))


def _phase_ids(collection, diag, phase):
    out = set()
    for row in diag.get(phase) or []:
        raw = str(row.get("raw_id") or "")
        if raw:
            out.add(collection + ":" + raw)
    return out


def _retrieval_analysis(rec, gold_set):
    """Extract stage-specific candidate ids and compare with the fixed gold set."""
    events = [e for e in (rec.get("retrieval_events") or []) if isinstance(e, dict)]
    has_diag = bool(events) and all(
        isinstance(e.get("diagnostics"), dict) and e["diagnostics"].get("schema_version") == 1
        for e in events
    )
    final_ids = {str(e.get("cid")) for e in (rec.get("evidence") or []) if isinstance(e, dict)}
    hits_union = {str(hit.get("cid")) for e in events for hit in (e.get("hits") or []) if isinstance(hit, dict)}
    pre, reranked, topk, selected = set(), set(), set(), set()
    by_round = defaultdict(set)
    error_events = 0
    for event in events:
        room = _int(event.get("round"))
        error_events += int(bool(event.get("error")))
        if not has_diag:
            cids = {str(h.get("cid")) for h in (event.get("hits") or []) if isinstance(h, dict)}
            by_round[room].update(cids)
            continue
        diag = event["diagnostics"]
        col = str(event.get("collection") or diag.get("collection") or "")
        pre |= _phase_ids(col, diag, "pre_rerank")
        reranked |= _phase_ids(col, diag, "reranked")
        sel = _phase_ids(col, diag, "selected")
        selected |= sel
        by_round[room].update(sel)
        k = _int(diag.get("top_k"))
        rows = [r for r in (diag.get("reranked") or []) if isinstance(r, dict)]
        rows.sort(key=lambda r: _int(r.get("rerank_rank")))
        topk |= {col + ":" + str(r.get("raw_id")) for r in rows[:k] if r.get("raw_id")}
    rounds = sorted(r for r in by_round if r > 0)
    rec_rounds = _int(rec.get("n_retrieval_rounds"), 0)
    n_rounds = rec_rounds or len(rounds)
    first = by_round.get(1, set())
    counts_by_round, new_by_round = {}, {}
    seen = set()
    for r in rounds:
        hit = gold_set & by_round.get(r, set())
        counts_by_round[str(r)] = len(hit)
        new_by_round[str(r)] = len(hit - seen)
        seen |= hit
    gold_n = len(gold_set)
    final_hit = gold_set & final_ids
    res = {
        "has_diagnostics": bool(has_diag),
        "events": len(events),
        "error_events": error_events,
        "round_count": n_rounds,
        "rounds_seen": rounds,
        "round_count_consistent": (not events) or len(rounds) == n_rounds,
        "gold_n": gold_n,
        "pre_rerank_hits": len(gold_set & pre) if has_diag else None,
        "pre_rerank_coverage": _ratio(len(gold_set & pre), gold_n) if has_diag else None,
        "reranked_hits": len(gold_set & reranked) if has_diag else None,
        "reranked_coverage": _ratio(len(gold_set & reranked), gold_n) if has_diag else None,
        "rerank_topk_hits": len(gold_set & topk) if has_diag else None,
        "rerank_topk_coverage": _ratio(len(gold_set & topk), gold_n) if has_diag else None,
        "final_hits": len(final_hit),
        "final_coverage": _ratio(len(final_hit), gold_n),
        "first_round_hits": len(gold_set & first),
        "first_round_coverage": _ratio(len(gold_set & first), gold_n),
        "all_gold_final": bool(gold_n and final_hit == gold_set),
        "gold_hits_by_round": counts_by_round,
        "new_gold_by_round": new_by_round,
        "dedup_or_cut_gold": len((gold_set & topk) - selected) if has_diag else None,
        "selected_matches_final": (selected == final_ids) if has_diag else None,
        "hits_match_final": (hits_union == final_ids),
    }
    return res


def _plan_analysis(rec, required):
    trace = rec.get("trace") or []
    plan = None
    for item in trace:
        if isinstance(item, dict) and item.get("stage") == "plan":
            plan = item
            break
    queries = (plan or {}).get("queries") or []
    cols = {str(q.get("collection")) for q in queries if isinstance(q, dict) and q.get("collection")}
    req = set(map(str, required or []))
    return {
        "plan_collections": sorted(cols),
        "plan_coverage": _ratio(len(cols & req), len(req)) if req else None,
        "missing_planned_collections": sorted(req - cols),
        "plan_found": plan is not None,
    }


def evaluate_turn(spec_turn, row, thread_id, group, scenario, turn_index, *, rules_version="v1"):
    if rules_version not in ("v1", "v2"):
        raise ValueError(f"unknown rules_version: {rules_version!r}")
    expect = spec_turn.get("expect") or {}
    exp_route = expect.get("route")
    exp_status = expect.get("status")
    exp_abstain = bool(expect.get("expected_abstain", False))
    failures, stage_failures = [], []
    http = None if row is None else row.get("http_status")
    response = (row or {}).get("response")
    if not isinstance(response, dict):
        response = {}
    if row is None:
        failures.append("missing result row")
    if http != 200:
        failures.append(f"HTTP {http}")
    status_actual = response.get("status")
    route_actual = response.get("route")
    if status_actual != exp_status:
        failures.append(f"status {status_actual!r} != {exp_status!r}")
    if route_actual != exp_route:
        failures.append(f"route {route_actual!r} != {exp_route!r}")
    answer = str(response.get("answer") or "")
    # v2 compares answer text after Unicode compatibility folding (e.g. 10⁻⁵ ->
    # 10-5). v1 stays unchanged so saved historical summaries can be reproduced.
    answer_check_text = unicodedata.normalize("NFKC", answer) if rules_version == "v2" else answer
    semantic_abstain = bool(answer.strip(" .") == "INSUFFICIENT" or _natural_language_abstention(answer))
    resolved = str(response.get("resolved_question") or "")
    answer_checks = []
    for chk in expect.get("checks") or []:
        ok = _regex_any(chk.get("any_regex"), answer_check_text)
        answer_checks.append({"name": chk.get("name"), "passed": bool(ok)})
        if not ok:
            failures.append("answer check failed: " + str(chk.get("name")))
    anchors = expect.get("anchor_any") or []
    anchor_ok = None
    if anchors:
        anchor_ok = _regex_any(anchors, resolved)
        if not anchor_ok:
            failures.append("resolved_question missing context anchor")
    clarification = str(response.get("clarification") or "")
    clar_patterns = expect.get("clarification_any") or []
    clar_ok = None
    if exp_route == "clarify":
        if clar_patterns:
            clar_ok = _regex_any(clar_patterns, clarification)
            if not clar_ok:
                failures.append("clarification missing expected wording")
        if response.get("research") is not None:
            failures.append("clarify includes research")
        if response.get("citations"):
            failures.append("clarify includes citations")
        rusage = (response.get("usage") or {}).get("research") or {}
        if _int(rusage.get("calls"), 0) != 0:
            failures.append("clarify made research calls")
        if not clarification:
            failures.append("missing clarification text")

    rec = response.get("research") if exp_route == "retrieve" else None
    citations_total = 0
    references_in_answer = 0
    citations_invalid = 0
    rec_citations = {}
    if exp_route == "retrieve":
        if not isinstance(rec, dict):
            failures.append("retrieve missing research")
        if not answer:
            failures.append("missing answer")
        top_cits = response.get("citations") or []
        if isinstance(rec, dict):
            ev_ids = {str(e.get("cid")) for e in (rec.get("evidence") or []) if isinstance(e, dict)}
            # n_refs counts bracket occurrences in the answer; response.citations is
            # the de-duplicated list of valid ids derived for the UI (see finalize
            # and chat_agent._derive_citations). Do not compare their lengths.
            raw_refs = _CITE_RE.findall(answer)
            references_in_answer = len(raw_refs)
            valid_set = {c for c in raw_refs if c in ev_ids}
            citations_invalid = sum(1 for c in raw_refs if c not in ev_ids)
            listed = [str(c.get("cid")) for c in top_cits if isinstance(c, dict)] if isinstance(top_cits, list) else []
            citations_total = len(listed)
            if len(listed) != len(set(listed)) or set(listed) != valid_set:
                failures.append("response citations list disagrees with answer references")
            rec_citations = rec.get("citations") or {}
            rep_invalid = _int(rec_citations.get("n_invalid_refs"), 0)
            rep_refs = _int(rec_citations.get("n_refs"), 0)
            rep_valid = _int(rec_citations.get("n_valid_refs"), 0)
            rep_unique = _int(rec_citations.get("n_unique_valid"), 0)
            if citations_invalid:
                failures.append("citation id not in evidence")
            if rep_invalid:
                failures.append("record reports invalid citation id")
            if (rep_invalid != citations_invalid or rep_refs != references_in_answer
                    or rep_valid != references_in_answer - citations_invalid or rep_unique != len(valid_set)):
                failures.append("citation counts disagree with independent check")
            if exp_abstain:
                if rules_version == "v2":
                    # v2 scores the visible answer: literal marker or an explicit
                    # statement that the cited source did not provide it.
                    if not semantic_abstain:
                        failures.append("expected abstain but answer is neither INSUFFICIENT nor an explicit refusal")
                else:
                    if not bool(response.get("abstain")) or not bool(rec.get("abstain")):
                        failures.append("expected abstain not marked")
                    if answer.strip(" .") != "INSUFFICIENT":
                        failures.append("abstain answer is not exact INSUFFICIENT")
            else:
                if bool(response.get("abstain")) or bool(rec.get("abstain")):
                    failures.append("unexpected abstain")
                if citations_total < 1 or rep_refs < 1:
                    failures.append("missing citations for answerable turn")
                if not rec.get("evidence"):
                    failures.append("missing evidence for answerable turn")

    gold_set = {str(x) for x in (expect.get("gold_cids") or []) if x}
    if exp_route == "retrieve" and isinstance(rec, dict):
        st = _retrieval_analysis(rec, gold_set)
        pa = _plan_analysis(rec, expect.get("required_collections") or [])
        if not st["has_diagnostics"]:
            stage_failures.append("missing stage diagnostics")
        if st["has_diagnostics"] and not st["selected_matches_final"]:
            stage_failures.append("diagnostics.selected differs from final evidence")
        if not st["hits_match_final"]:
            stage_failures.append("event hits differ from final evidence")
        if not st["round_count_consistent"]:
            stage_failures.append("retrieval round count inconsistent")
        if exp_abstain:
            if rec.get("sufficient") is not False:
                stage_failures.append("abstain record sufficient is not false")
            if not rec.get("abstain"):
                stage_failures.append("record abstain is not true")
            if not rec.get("evidence") or not st["events"]:
                stage_failures.append("abstain without retrieval")
        else:
            if rec.get("sufficient") is not True:
                stage_failures.append("answerable record sufficient is not true")
            if rec.get("abstain"):
                stage_failures.append("answerable record abstain is true")
            if rec.get("stop_reason") != "sufficient":
                stage_failures.append("answerable stop_reason is not sufficient")
            if not st["all_gold_final"]:
                stage_failures.append("final evidence does not cover all fixed gold chunks")
            if expect.get("expect_gap"):
                if rules_version == "v2":
                    # The expectation describes the intended difficulty, not a
                    # requirement to spend a second round when round one already
                    # satisfied it. Only an actual first-round shortfall needs
                    # the two-round recovery condition.
                    if (st["first_round_coverage"] is not None and st["first_round_coverage"] < 1
                            and not (st["round_count"] >= 2 and st["all_gold_final"])):
                        stage_failures.append("first-round gap did not recover by the final round")
                elif not (st["first_round_coverage"] is not None and st["first_round_coverage"] < 1
                          and st["round_count"] >= 2 and st["all_gold_final"]):
                    stage_failures.append("expected second-round gap recovery did not happen")
    else:
        if exp_route == "clarify":
            st = None
            pa = None
        else:
            st = None
            pa = None

    if exp_route != "retrieve":
        sufficient = None
        stop_reason = None
        abstain_actual = None
        route_stage_pass = None
    else:
        sufficient = (rec or {}).get("sufficient") if isinstance(rec, dict) else None
        stop_reason = (rec or {}).get("stop_reason") if isinstance(rec, dict) else None
        abstain_actual = bool((rec or {}).get("abstain")) if isinstance(rec, dict) else None
        route_stage_pass = bool(stage_failures == [] and isinstance(rec, dict))

    base_pass = not failures
    full_pass = bool(base_pass and (exp_route != "retrieve" or route_stage_pass))
    result = {
        "thread_id": thread_id,
        "group": group,
        "scenario": scenario,
        "turn_index": turn_index,
        "turn_id": spec_turn.get("turn_id"),
        "expected_route": exp_route,
        "expected_status": exp_status,
        "expected_abstain": exp_abstain,
        "expected_gap": bool(expect.get("expect_gap")),
        "http_status": http,
        "actual_status": status_actual,
        "actual_route": route_actual,
        "actual_abstain": abstain_actual if exp_route == "retrieve" else bool(response.get("abstain")),
        "sufficient": sufficient,
        "stop_reason": stop_reason,
        "base_pass": base_pass,
        "stage_pass": route_stage_pass,
        "full_pass": full_pass,
        "base_failures": failures,
        "stage_failures": stage_failures,
        "answer_checks": answer_checks,
        "anchor_ok": anchor_ok,
        "clarification_ok": clar_ok,
        "citations_total": citations_total,
        "references_in_answer": references_in_answer,
        "citations_invalid_independent": citations_invalid,
        "resolved_question": resolved,
        "answer": answer,
        "gold_n": len(gold_set),
        "required_collections": list(expect.get("required_collections") or []),
        "plan_collections": (pa or {}).get("plan_collections", []) if isinstance(pa, dict) else [],
        "plan_coverage": (pa or {}).get("plan_coverage") if isinstance(pa, dict) else None,
        "missing_planned_collections": (pa or {}).get("missing_planned_collections", []) if isinstance(pa, dict) else [],
        "stage_metrics_available": bool(st and st["has_diagnostics"]),
        "pre_rerank_coverage": (st or {}).get("pre_rerank_coverage"),
        "reranked_coverage": (st or {}).get("reranked_coverage"),
        "rerank_topk_coverage": (st or {}).get("rerank_topk_coverage"),
        "final_coverage": (st or {}).get("final_coverage"),
        "first_round_coverage": (st or {}).get("first_round_coverage"),
        "all_gold_final": (st or {}).get("all_gold_final"),
        "round_count": (st or {}).get("round_count", 0),
        "multi_round": bool((st or {}).get("round_count", 0) and st.get("round_count", 0) >= 2),
        "gold_hits_by_round": (st or {}).get("gold_hits_by_round", {}),
        "new_gold_by_round": (st or {}).get("new_gold_by_round", {}),
        "dedup_or_cut_gold": (st or {}).get("dedup_or_cut_gold"),
        "error_events": (st or {}).get("error_events", 0),
        "cause_of_gap_recovery": bool(
            expect.get("expect_gap") and (st or {}).get("first_round_coverage") is not None
            and (st or {}).get("first_round_coverage", 1) < 1
            and (st or {}).get("all_gold_final") and (st or {}).get("round_count", 0) >= 2
        ),
        "cost_cny": str((row or {}).get("cost_cny") or "0"),
    }
    if rules_version == "v2":
        result["semantic_abstain"] = semantic_abstain
        result["answer_check_text_normalized"] = bool(answer_check_text != answer)
    return result


def _aggregate(turns, threads):
    retrieve = [t for t in turns if t["expected_route"] == "retrieve"]
    answerable = [t for t in retrieve if not t["expected_abstain"]]
    abstain = [t for t in retrieve if t["expected_abstain"]]
    clarify = [t for t in turns if t["expected_route"] == "clarify"]
    with_metric = [t for t in answerable if t["stage_metrics_available"]]
    def m(field, items=answerable):
        return _mean([t.get(field) for t in items])
    return {
        "n_threads": len(threads),
        "n_threads_base_pass": sum(1 for t in threads if t.get("thread_base_pass")),
        "n_threads_full_pass": sum(1 for t in threads if t.get("thread_full_pass")),
        "n_turns": len(turns),
        "n_turns_base_pass": sum(1 for t in turns if t.get("base_pass")),
        "n_turns_full_pass": sum(1 for t in turns if t.get("full_pass")),
        "n_clarify_expected": len(clarify),
        "n_clarify_base_pass": sum(1 for t in clarify if t.get("base_pass")),
        "n_answerable_turns": len(answerable),
        "n_answerable_base_pass": sum(1 for t in answerable if t.get("base_pass")),
        "n_answerable_sufficient": sum(1 for t in answerable if t.get("sufficient") is True),
        "n_abstain_expected": len(abstain),
        "n_abstain_base_pass": sum(1 for t in abstain if t.get("base_pass")),
        "n_answerable_final_all_gold": sum(1 for t in answerable if t.get("all_gold_final") is True),
        "n_gap_expected": sum(1 for t in retrieve if t.get("expected_gap")),
        "n_gap_recovered": sum(1 for t in retrieve if t.get("cause_of_gap_recovery")),
        "n_multi_round_turns": sum(1 for t in retrieve if t.get("multi_round")),
        "stop_reason_counts": dict(sorted({
            str(t.get("stop_reason")): sum(1 for x in retrieve if x.get("stop_reason") == t.get("stop_reason"))
            for t in retrieve
        }.items(), key=lambda kv: str(kv[0]))),
        "n_stage_metrics_available": len(with_metric),
        "mean_plan_collection_coverage": m("plan_coverage", retrieve),
        "n_plan_all_required": sum(1 for t in retrieve if t.get("plan_coverage") == 1),
        "mean_pre_rerank_coverage": m("pre_rerank_coverage", with_metric),
        "mean_reranked_coverage": m("reranked_coverage", with_metric),
        "mean_rerank_topk_coverage": m("rerank_topk_coverage", with_metric),
        "mean_final_coverage": m("final_coverage", answerable),
        "mean_first_round_coverage": m("first_round_coverage", answerable),
        "mean_abstain_final_context_coverage": m("final_coverage", abstain),
        "citations_total": sum(_int(t.get("citations_total")) for t in turns),
        "references_in_answer_total": sum(_int(t.get("references_in_answer")) for t in turns),
        "citations_invalid_total": sum(_int(t.get("citations_invalid_independent")) for t in turns),
        "retrieval_error_events": sum(_int(t.get("error_events")) for t in turns),
        "cost_cny_sum": str(sum((_dec(t.get("cost_cny")) for t in turns), Decimal(0))),
    }


def evaluate(rows, threads, *, rules_version="v1"):
    by_key = defaultdict(list)
    for row in rows or []:
        if isinstance(row, dict):
            by_key[(row.get("dataset_thread_id"), row.get("turn_id"))].append(row)
    used = set()
    turns, thread_items = [], []
    for th in threads:
        tid, group = th.get("thread_id"), th.get("group")
        for i, spec_turn in enumerate(th.get("turns") or []):
            matches = by_key.get((tid, spec_turn.get("turn_id")), [])
            used.add((tid, spec_turn.get("turn_id")))
            row = matches[-1] if matches else None
            t = evaluate_turn(spec_turn, row, tid, group, th.get("scenario", ""), i,
                              rules_version=rules_version)
            if len(matches) > 1:
                t["base_pass"] = False
                t["full_pass"] = False
                t["base_failures"].append(f"duplicate rows: {len(matches)}")
            turns.append(t)
        own = [t for t in turns if t["thread_id"] == tid]
        n_expected = len(th.get("turns") or [])
        thread_items.append({
            "thread_id": tid, "group": group, "scenario": th.get("scenario", ""),
            "n_expected_turns": n_expected, "n_rows": sum(len(by_key.get((tid, s.get("turn_id")), [])) for s in th.get("turns") or []),
            "thread_base_pass": bool(len(own) == n_expected and all(t["base_pass"] for t in own)),
            "thread_full_pass": bool(len(own) == n_expected and all(t["full_pass"] for t in own)),
            "failed_base_turns": [t["turn_id"] for t in own if not t["base_pass"]],
            "failed_full_turns": [t["turn_id"] for t in own if not t["full_pass"]],
        })
    extra = [{"dataset_thread_id": k[0], "turn_id": k[1], "n": len(v)}
             for k, v in by_key.items() if k not in used]
    by_group = {}
    for g in list(GROUPS) + sorted({t["group"] for t in threads} - set(GROUPS)):
        ts = [t for t in turns if t["group"] == g]
        ths = [t for t in thread_items if t["group"] == g]
        if ts or ths:
            by_group[g] = _aggregate(ts, ths)
    result = {
        "schema_version": "cross_scenario_eval.v2" if rules_version == "v2" else "cross_scenario_eval.v1",
        "n_threads": len(threads),
        "n_expected_turns": len(turns),
        "n_rows": len(rows or []),
        "n_extra_or_unknown_rows": sum(x["n"] for x in extra),
        "extra_rows": extra,
        "overall": _aggregate(turns, thread_items),
        "by_group": by_group,
        "threads": thread_items,
        "turns": turns,
        "notes": [
            "Deterministic answer regex and citation-existence checks only; not a semantic judge.",
            "Gold coverage is the fraction of the frozen gold chunk ids found in candidate/evidence ids.",
            "pre_rerank is the union candidate pool; reranked is the top20 before final top-k/dedup; "
            "rerank_topk is top-k before book-section dedup; final is the delivered evidence.",
            "A base pass checks route/status/answer rules/abstain flag/citations. A full pass additionally "
            "checks the record's sufficient/stop fields and that final delivered evidence covers all gold chunks.",
            "Mean candidate-stage coverage excludes intended abstain turns; intended abstain context coverage is separate.",
        ],
    }
    if rules_version == "v2":
        result["rules_version"] = "v2"
        result["notes"].append(
            "rules v2: Unicode NFKC-normalised answer regex; explicit natural-language refusal accepted; "
            "expected-gap label no longer fails a turn whose first round already covers all gold facts. "
            "No new model calls; v1 rules remain available for historical reproduction."
        )
    return result


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate saved cross-collection scenario rows offline")
    ap.add_argument("--rows", required=True, help="results JSONL from run_cross_scenarios.py")
    ap.add_argument("--dataset", default=str(Path(__file__).resolve().parents[1] / "data" / "cross_scenarios_v1_dev.jsonl"))
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    summary = evaluate(load_jsonl(args.rows), load_jsonl(args.dataset))
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(json.dumps(summary["overall"], ensure_ascii=False))
    for g, v in summary["by_group"].items():
        print(g, json.dumps({k: v[k] for k in ("n_threads", "n_threads_base_pass", "n_threads_full_pass",
              "n_turns", "n_turns_base_pass", "n_turns_full_pass", "n_multi_round_turns",
              "n_gap_recovered", "n_abstain_base_pass")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
