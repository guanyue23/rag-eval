"""Approved Chat Gateway pilot: 35 frozen research questions + 11 multi-turn threads.

This is a PAID runner (user approved a hard cap of CNY 2). Every LLM request is
accounted through ONE global CostBudget, including resolver calls made before
the original research graph. The existing frozen results are never overwritten.
No LLM judge: evaluation uses the old deterministic rubrics and new ASCII/Unicode
regex checks frozen in data/chat_pilot_multiturn.jsonl.

Run from the project root with the main conda Python (it has torch/etc; importing
rag_service appends the project .venv so LangGraph/FastAPI/semantic-router load).
Use --run explicitly; without it the script only validates and exits.
"""
from __future__ import annotations

import argparse
from decimal import Decimal
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from rag_service.cross_budget import CostBudget  # noqa: E402
from rag_service.chat_app import create_chat_app  # noqa: E402
from rag_service.chat_gate import load_calibrated_gate  # noqa: E402
from rag_service.cross_retrieval import CrossCorpusRuntime  # noqa: E402
from calibrate_chat_gate import LocalBgeM3Encoder  # noqa: E402
from evaluate_cross_research import evaluate as evaluate_custom  # noqa: E402
from evaluate_cross_research_multihop import evaluate as evaluate_mh15  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def public_snapshot(snap: dict) -> dict:
    return {k: v for k, v in snap.items() if k != "ledger"}


def delta_cny(before: dict, after: dict) -> str:
    return str((Decimal(after["spent_cny"]) - Decimal(before["spent_cny"])).quantize(Decimal("0.000001")))


class GloballyBudgetedRuntime:
    """Forward runtime attributes, accounting every ask against one shared budget.

    ChatMeter wraps this object inside the app (and keeps its own per-turn ledger
    for the response body). The outer ledger here is the only global hard cap.
    """

    def __init__(self, inner: Any, budget: CostBudget) -> None:
        self.inner = inner
        self.budget = budget

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def ask(self, messages: list[dict], max_tokens: int, json_mode: bool = False):
        ticket = self.budget.reserve(messages, max_tokens)
        try:
            raw, usage = self.inner.ask(messages, max_tokens, json_mode)
        except Exception as exc:
            self.budget.abort(ticket, f"{type(exc).__name__}: {exc}")
            raise
        self.budget.settle(ticket, usage)
        return raw, usage


def regex_any(patterns: list[str], text: str) -> bool:
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def check_turn(body: dict, spec: dict) -> dict:
    expect = spec["expect"]
    failures: list[str] = []
    checks_out: list[dict] = []
    status = body.get("status")
    route = body.get("route")
    if status != expect["status"]:
        failures.append(f"status {status!r} != {expect['status']!r}")
    if route != expect["route"]:
        failures.append(f"route {route!r} != {expect['route']!r}")
    if expect["route"] == "clarify":
        if body.get("research") is not None:
            failures.append("clarify includes research")
        if body.get("citations"):
            failures.append("clarify includes citations")
        us = body.get("usage") or {}
        rpart = us.get("research")
        if rpart is not None and int(rpart.get("calls") or 0) != 0:
            failures.append("clarify made research calls")
        if not body.get("clarification"):
            failures.append("missing clarification text")
    elif expect["route"] == "retrieve":
        rec = body.get("research")
        if not isinstance(rec, dict):
            failures.append("retrieve missing research")
        if not body.get("answer"):
            failures.append("missing answer")
        for ch in expect.get("checks") or []:
            ok = regex_any(ch["any_regex"], str(body.get("answer") or ""))
            checks_out.append({"name": ch["name"], "passed": bool(ok)})
            if not ok:
                failures.append("answer check failed: " + str(ch["name"]))
        anchors = expect.get("anchor_any") or []
        if anchors and not regex_any(anchors, str(body.get("resolved_question") or "")):
            failures.append("resolved_question missing context anchor")
        if not body.get("citations"):
            failures.append("no citations")
        if isinstance(rec, dict):
            c = rec.get("citations") or {}
            if int(c.get("n_invalid_refs") or 0) != 0:
                failures.append("invalid citation id")
            if int(c.get("n_refs") or 0) < 1:
                failures.append("no citation refs in research")
    return {"passed": not failures, "failures": failures, "checks": checks_out,
            "anchor_expected": bool(expect.get("anchor_any")), "route": route,
            "status": status}


def check_regression(body: dict) -> dict:
    failures: list[str] = []
    if body.get("route") != "retrieve":
        failures.append(f"route is {body.get('route')!r}, expected retrieve")
    if body.get("status") != "completed":
        failures.append(f"status is {body.get('status')!r}, expected completed")
    fd = body.get("frontdoor") or {}
    gate_obs = fd.get("gate") or {}
    if gate_obs.get("route") != "retrieve":
        failures.append(f"frontdoor gate route is {gate_obs.get('route')!r}")
    if not isinstance(body.get("research"), dict):
        failures.append("missing research record")
    return {"passed": not failures, "failures": failures, "gate": gate_obs,
            "resolution": fd.get("resolution")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Chat Gateway approved pilot (global CNY 2 cap)")
    ap.add_argument("--run", action="store_true", help="acknowledge paid API calls; otherwise validate only")
    ap.add_argument("--skip-regression", action="store_true", help="omit the frozen old 35; only for a separately approved multiturn-only run")
    ap.add_argument("--max-cost-cny", default="2.0")
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gate-device", default="cpu")
    ap.add_argument("--gate-batch-size", type=int, default=16)
    ap.add_argument("--gate-model", default="D:/DSH-data/workspace_history_chat/models/bge-m3")
    ap.add_argument("--gate-artifact", default=str(ROOT / "out" / "chat_gate_calibrated.json"))
    ap.add_argument("--api-timeout-sec", type=float, default=60.0)
    ap.add_argument("--api-max-retries", type=int, default=1)
    ap.add_argument("--reg-out", default=str(ROOT / "out" / "chat_pilot_regression_results.jsonl"))
    ap.add_argument("--mt-out", default=str(ROOT / "out" / "chat_pilot_multiturn_results.jsonl"))
    ap.add_argument("--checkpoint-db", default=str(ROOT / "out" / "chat_pilot_checkpoints.sqlite3"))
    ap.add_argument("--summary", default=str(ROOT / "out" / "chat_pilot_summary.json"))
    ap.add_argument("--custom-questions", default=str(ROOT / "data" / "cross_research_questions.jsonl"))
    ap.add_argument("--mh15-questions", default=str(ROOT / "data" / "cross_research_multihop15_questions.jsonl"))
    ap.add_argument("--multiturn-questions", default=str(ROOT / "data" / "chat_pilot_multiturn.jsonl"))
    ap.add_argument("--baseline-mh", default=str(ROOT / "out" / "mh_b2_full.jsonl"))
    args = ap.parse_args(argv)

    custom_qs = load_jsonl(Path(args.custom_questions))
    mh_qs = load_jsonl(Path(args.mh15_questions))
    mt_qs = load_jsonl(Path(args.multiturn_questions))
    all_qids = [q["qid"] for q in custom_qs] + [q["qid"] for q in mh_qs]
    assert len(custom_qs) == 20 and len(mh_qs) == 15
    assert len(all_qids) == len(set(all_qids)), "duplicate qid across old 35"
    assert len(mt_qs) == 11 and len({q["thread_id"] for q in mt_qs}) == 11
    assert {q["group"] for q in mt_qs} == {"clear_reference", "truly_ambiguous", "cross_turn"}
    assert sum(len(q["turns"]) for q in mt_qs) == 27
    for q in mt_qs:
        assert [t["turn_id"] for t in q["turns"]] == [f"t{i + 1}" for i in range(len(q["turns"]))]

    out_paths = [Path(args.reg_out), Path(args.mt_out), Path(args.summary), Path(args.checkpoint_db),
                 Path(args.checkpoint_db + "-wal"), Path(args.checkpoint_db + "-shm")]
    existed = [str(p) for p in out_paths if p.exists()]
    if existed:
        print("REFUSING TO OVERWRITE existing pilot output:", existed)
        return 2
    if not args.run:
        scope = "0 old questions + 11 threads/27 turns" if args.skip_regression else "35 old questions + 11 threads/27 turns"
        print(f"VALIDATION ONLY: {scope}; no API called. Pass --run to execute.")
        print("gate artifact:", args.gate_artifact, "| max cost CNY:", args.max_cost_cny)
        return 0

    budget = CostBudget(args.max_cost_cny)
    print("Loading runtime (local retrieval models only; no API yet)...", flush=True)
    t_load = time.perf_counter()
    runtime = CrossCorpusRuntime(device=args.device)
    print(f"runtime ready in {time.perf_counter() - t_load:.1f}s | catalog=" +
          str({c["name"]: c["size"] for c in runtime.catalog()}), flush=True)
    if args.api_timeout_sec > 0:
        client = runtime.mh._get_client().with_options(
            timeout=float(args.api_timeout_sec), max_retries=int(args.api_max_retries))
        runtime.mh.client = client
        runtime.client = client
        print(f"API client timeout={args.api_timeout_sec}s max_retries={args.api_max_retries}", flush=True)
    print("Loading frozen calibrated gate encoder on", args.gate_device, flush=True)
    gate_encoder = LocalBgeM3Encoder(args.gate_model, args.gate_device, args.gate_batch_size)
    gate = load_calibrated_gate(args.gate_artifact, gate_encoder)
    gate_info = {"threshold": float(gate.threshold), "calibrated": bool(gate.router.calibrated),
                 "allowed_labels": sorted(getattr(gate, "allowed_labels", []) or [])}
    print("GATE READY", json.dumps(gate_info, ensure_ascii=False), flush=True)

    wrapped = GloballyBudgetedRuntime(runtime, budget)
    app = create_chat_app(runtime=wrapped, gate=gate, checkpoint_db=args.checkpoint_db,
                          max_rounds=args.max_rounds, max_cost_cny=args.max_cost_cny)
    from fastapi.testclient import TestClient
    t_start = time.time()
    aborted = None
    reg_count = 0
    mt_count = 0
    reg_readbacks: list[dict] = []
    mt_readbacks: list[dict] = []

    with TestClient(app, raise_server_exceptions=False) as client:
        health = client.get("/health")
        print("HEALTH", health.status_code, health.json(), flush=True)
        if health.status_code != 200:
            print("HEALTH FAILED; abort before any paid call")
            return 2

        # ---- 35 frozen cross-collection questions, one turn each --------------------
        reg_questions = [] if args.skip_regression else custom_qs + mh_qs
        for i, q in enumerate(reg_questions, 1):
            before = budget.snapshot()
            t0 = time.perf_counter()
            rr = client.post("/api/chat", json={"message": q["question"], "turn_id": "t1"})
            wall_ms = int((time.perf_counter() - t0) * 1000)
            try:
                body = rr.json()
            except Exception:
                body = {"non_json_status": rr.status_code, "raw": rr.text[:1000]}
            after = budget.snapshot()
            row = {"phase": "regression35", "index": i, "qid": q["qid"],
                   "question": q["question"], "http_status": rr.status_code,
                   "response": body, "elapsed_ms": wall_ms,
                   "cost_cny": delta_cny(before, after), "budget_after": public_snapshot(after)}
            if rr.status_code == 200 and isinstance(body, dict):
                row["check"] = check_regression(body)
            else:
                row["check"] = {"passed": False, "failures": [f"HTTP {rr.status_code}"]}
            append_jsonl(Path(args.reg_out), row)
            reg_count += 1
            print(f"REG [{i}/35] {q['qid']} HTTP {rr.status_code} pass={row['check']['passed']} "
                  f"route={body.get('route') if isinstance(body, dict) else '?'} "
                  f"{wall_ms}ms delta_cny={row['cost_cny']} spent={after['spent_cny']} "
                  f"calls={after['calls']}", flush=True)
            if rr.status_code != 200:
                aborted = f"regression {q['qid']} HTTP {rr.status_code}"
                break
            if budget.blocked:
                aborted = "global budget blocked"
                break

        # ---- 11 threads / 27 turns: interleave by depth -----------------------------
        if aborted is None:
            mt_state = {q["thread_id"]: {"question": q, "thread_id": None} for q in mt_qs}
            max_depth = max(len(q["turns"]) for q in mt_qs)
            for depth in range(max_depth):
                for q in mt_qs:
                    label = q["thread_id"]
                    st = mt_state[label]
                    if depth >= len(q["turns"]):
                        continue
                    turn = q["turns"][depth]
                    if der := (st["thread_id"] is None) != (depth == 0):
                        aborted = f"thread mapping broken for {label} at depth {depth}: {der}"
                        break
                    payload = {"message": turn["message"], "turn_id": turn["turn_id"]}
                    if depth > 0:
                        payload["thread_id"] = st["thread_id"]
                    before = budget.snapshot()
                    t0 = time.perf_counter()
                    rr = client.post("/api/chat", json=payload)
                    wall_ms = int((time.perf_counter() - t0) * 1000)
                    try:
                        body = rr.json()
                    except Exception:
                        body = {"non_json_status": rr.status_code, "raw": rr.text[:1000]}
                    after = budget.snapshot()
                    if depth == 0 and isinstance(body, dict) and body.get("thread_id"):
                        st["thread_id"] = body["thread_id"]
                    row = {"phase": "multiturn", "index": mt_count + 1, "dataset_thread_id": label,
                           "group": q["group"], "scenario": q["scenario"],
                           "turn_index": depth, "turn_id": turn["turn_id"],
                           "message": turn["message"], "http_status": rr.status_code,
                           "response": body, "elapsed_ms": wall_ms,
                           "cost_cny": delta_cny(before, after), "budget_after": public_snapshot(after)}
                    if rr.status_code == 200 and isinstance(body, dict):
                        row["check"] = check_turn(body, turn)
                    else:
                        row["check"] = {"passed": False, "failures": [f"HTTP {rr.status_code}"]}
                    append_jsonl(Path(args.mt_out), row)
                    mt_count += 1
                    print(f"MT [{mt_count}/27] {label}.{turn['turn_id']} ({q['group']}) "
                          f"HTTP {rr.status_code} pass={row['check']['passed']} "
                          f"status={body.get('status') if isinstance(body, dict) else '?'} "
                          f"route={body.get('route') if isinstance(body, dict) else '?'} "
                          f"{wall_ms}ms delta_cny={row['cost_cny']} spent={after['spent_cny']} "
                          f"calls={after['calls']}", flush=True)
                    if rr.status_code != 200:
                        aborted = f"multiturn {label}.{turn['turn_id']} HTTP {rr.status_code}"
                        break
                    if budget.blocked:
                        aborted = "global budget blocked"
                        break
                if aborted:
                    break

        # ---- checkpoint readback and thread isolation checks (local GET, no API) ---
        def readback(tid: str) -> dict:
            r = client.get("/api/chat/" + tid)
            try:
                j = r.json()
            except Exception:
                j = {"raw": r.text[:500]}
            return {"thread_id": tid, "http_status": r.status_code, "body": j}

        if reg_count:
            for line in load_jsonl(Path(args.reg_out)):
                b = line.get("response") or {}
                tid = b.get("thread_id") if isinstance(b, dict) else None
                if not tid:
                    reg_readbacks.append({"qid": line["qid"], "ok": False, "error": "no thread id"})
                    continue
                rb = readback(tid)
                turns = (rb.get("body") or {}).get("turns") or []
                ok = (rb["http_status"] == 200 and len(turns) == 1
                      and turns[0].get("question") == line["question"])
                reg_readbacks.append({"qid": line["qid"], "ok": bool(ok), "thread_id": tid,
                                      "turn_count": len(turns), "http_status": rb["http_status"]})
            # uniqueness among regression threads
            tids = [x.get("thread_id") for x in reg_readbacks if x.get("thread_id")]
            reg_readbacks.append({"global_check": True, "unique_thread_ids": len(tids) == len(set(tids)),
                                  "n_threads": len(tids)})

        if mt_count:
            for q in mt_qs:
                tid = mt_state[q["thread_id"]]["thread_id"]
                if not tid:
                    mt_readbacks.append({"dataset_thread_id": q["thread_id"], "ok": False,
                                         "error": "no thread id"})
                    continue
                rb = readback(tid)
                turns = (rb.get("body") or {}).get("turns") or []
                exp_qs = [t["message"] for t in q["turns"]]
                got_qs = [x.get("question") for x in turns]
                exp_ids = [t["turn_id"] for t in q["turns"]]
                got_ids = [x.get("turn_id") for x in turns]
                ok = bool(rb["http_status"] == 200 and got_qs == exp_qs and got_ids == exp_ids)
                mt_readbacks.append({"dataset_thread_id": q["thread_id"], "thread_id": tid,
                                     "ok": ok, "http_status": rb["http_status"],
                                     "n_turns": len(turns), "expected_turns": len(q["turns"])})
            tids = [x.get("thread_id") for x in mt_readbacks if x.get("thread_id")]
            mt_readbacks.append({"global_check": True, "unique_thread_ids": len(tids) == len(set(tids)),
                                 "n_threads": len(tids)})

    snap = budget.snapshot()
    config = {"max_cost_cny": str(args.max_cost_cny), "max_rounds": args.max_rounds, "top_k": args.top_k,
              "device": args.device, "gate_device": args.gate_device,
              "api_timeout_sec": args.api_timeout_sec, "api_max_retries": args.api_max_retries,
              "gate_artifact": args.gate_artifact, "gate": gate_info,
              "checkpoint_db": args.checkpoint_db,
              "skip_regression": args.skip_regression,
              "pricing": "CNY 2/M input + 8/M output; budget-price estimate, not an invoice"}
    summary: dict[str, Any] = {"schema_version": "chat_pilot_summary.v1", "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                               "wall_seconds": round(time.time() - t_start, 1), "aborted": aborted,
                               "config": config, "budget": snap,
                               "counts": {"regression_rows": reg_count, "multiturn_rows": mt_count}}

    # Evaluation uses the same frozen deterministic functions as the old 35-question run.
    if reg_count == 35:
        reg_lines = load_jsonl(Path(args.reg_out))
        def eval_rows(lines):
            return [{"qid": r["qid"], "record": ((r.get("response") or {}).get("research") if r.get("http_status") == 200 else None),
                     "cost_cny": r["cost_cny"], "budget_after": r["budget_after"]} for r in lines]
        s20 = evaluate_custom(custom_qs, eval_rows(reg_lines[:20]))
        baseline = load_jsonl(Path(args.baseline_mh))
        s15 = evaluate_mh15(mh_qs, eval_rows(reg_lines[20:]), baseline)
        summary["main20_eval"] = s20
        summary["multihop15_eval"] = s15
        summary["old35_gate_retrieve"] = {
            "n": len(reg_lines), "n_route_retrieve": sum((r.get("response") or {}).get("route") == "retrieve" for r in reg_lines),
            "n_gate_retrieve": sum((((r.get("response") or {}).get("frontdoor") or {}).get("gate") or {}).get("route") == "retrieve" for r in reg_lines),
        }

    if mt_count:
        mt_lines = load_jsonl(Path(args.mt_out))
        by_thread: dict[str, list[dict]] = {}
        for r in mt_lines:
            by_thread.setdefault(r["dataset_thread_id"], []).append(r)
        thread_items = []
        for q in mt_qs:
            rs = sorted(by_thread.get(q["thread_id"], []), key=lambda x: x["turn_index"])
            ok = len(rs) == len(q["turns"]) and all(x.get("check", {}).get("passed") for x in rs)
            thread_items.append({"dataset_thread_id": q["thread_id"], "group": q["group"],
                                 "scenario": q["scenario"], "thread_pass": bool(ok),
                                 "n_turns": len(rs), "failed_turns": [x["turn_id"] for x in rs if not x.get("check", {}).get("passed")]})
        groups = {}
        for g in ("clear_reference", "truly_ambiguous", "cross_turn"):
            xs = [x for x in thread_items if x["group"] == g]
            groups[g] = {"n_threads": len(xs), "n_thread_pass": sum(x["thread_pass"] for x in xs),
                         "passed": all(x["thread_pass"] for x in xs)}
        summary["multiturn_eval"] = {"groups": groups, "threads": thread_items,
                                     "turn_passes": sum(bool(r.get("check", {}).get("passed")) for r in mt_lines)}
        mt_invalid = 0
        mt_citations = 0
        for rline in mt_lines:
            rb_body = rline.get("response") or {}
            rb_evidence = (rb_body.get("research") or {}).get("evidence") or []
            ev_ids = {e.get("cid") for e in rb_evidence}
            for c in rb_body.get("citations") or []:
                mt_citations += 1
                if c.get("cid") not in ev_ids:
                    mt_invalid += 1
        summary["multiturn_eval"]["citations_total"] = mt_citations
        summary["multiturn_eval"]["invalid_refs_total"] = mt_invalid

    summary["regression_readbacks"] = reg_readbacks
    summary["multiturn_readbacks"] = mt_readbacks

    # Acceptance criteria frozen before the paid run (no post-hoc moving of bars).
    acc = {}
    if "main20_eval" in summary:
        o20 = summary["main20_eval"]["overall"]
        acc["main20"] = {"n_success": o20["n_success"], "pass": o20["n_success"] >= 18,
                         "expected_abstain_correct": o20["expected_abstain_correct"],
                         "expected_abstain_n": o20["expected_abstain_n"],
                         "abstain_ok": o20["expected_abstain_correct"] == 2 and o20["expected_abstain_n"] == 2}
        o15 = summary["multihop15_eval"]["overall"]
        inv20 = sum(int(x.get("n_invalid_refs") or 0) for x in summary["main20_eval"]["items"])
        inv15 = sum(int(x.get("n_invalid_refs") or 0) for x in summary["multihop15_eval"]["items"])
        acc["mh15"] = {"mean_final_coverage": o15["mean_final_coverage"],
                       "final_all_gold_n": o15["final_all_gold_n"],
                       "pass": o15["mean_final_coverage"] >= 0.70 and o15["final_all_gold_n"] >= 8}
        acc["invalid_refs_total_main20"] = inv20
        acc["invalid_refs_total_mh15"] = inv15
        acc["invalid_refs_zero"] = inv20 == 0 and inv15 == 0
        g = summary["old35_gate_retrieve"]
        acc["old35_gate_retrieve"] = g["n_gate_retrieve"] == 35 and g["n_route_retrieve"] == 35
    if "multiturn_eval" in summary:
        gs = summary["multiturn_eval"]["groups"]
        acc["multiturn"] = {"clear_reference": gs["clear_reference"]["passed"],
                            "truly_ambiguous": gs["truly_ambiguous"]["passed"],
                            "cross_turn": gs["cross_turn"]["passed"]}
        acc["invalid_refs_total_multiturn"] = summary["multiturn_eval"]["invalid_refs_total"]
        acc["invalid_refs_zero_multiturn"] = acc["invalid_refs_total_multiturn"] == 0
    mt_readbacks_ok = bool(mt_readbacks and mt_readbacks[-1].get("unique_thread_ids")
                               and all(x.get("ok") for x in mt_readbacks if "global_check" not in x))
    if args.skip_regression:
        acc["readbacks_ok"] = mt_readbacks_ok
    else:
        acc["readbacks_ok"] = bool(reg_readbacks and reg_readbacks[-1].get("unique_thread_ids")
                                   and all(x.get("ok") for x in reg_readbacks if "global_check" not in x)
                                   and mt_readbacks_ok)
    summary["acceptance"] = acc
    summary["notes"] = ["LLM API calls in this pilot count against ONE shared budget.",
                        "Deterministic regex + citation-existence rubrics only; no semantic judge.",
                        "Accuracy here is not comparable to earlier different-sample experiments."]
    Path(args.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("PILOT FINISHED", json.dumps({"aborted": aborted, "spent_cny": snap["spent_cny"], "calls": snap["calls"],
                                           "input_tokens": snap["input_tokens"], "output_tokens": snap["output_tokens"],
                                           "acceptance": acc}, ensure_ascii=False), flush=True)
    mt_ok = all(bool((acc.get("multiturn") or {}).get(k)) for k in ("clear_reference", "truly_ambiguous", "cross_turn"))
    if args.skip_regression:
        go = bool(aborted is None and mt_count == 27 and mt_ok and acc.get("readbacks_ok")
                  and acc.get("invalid_refs_zero_multiturn"))
    else:
        go = bool(aborted is None and acc.get("old35_gate_retrieve") and acc.get("invalid_refs_zero")
                  and acc.get("readbacks_ok") and (acc.get("main20") or {}).get("pass")
                  and (acc.get("main20") or {}).get("abstain_ok") and (acc.get("mh15") or {}).get("pass")
                  and mt_ok)
    print("ACCEPTANCE GO=", go, flush=True)
    return 0 if go else 1


if __name__ == "__main__":
    raise SystemExit(main())
