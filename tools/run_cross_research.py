"""Run the cross-collection LangGraph research agent on a question JSONL.

This is the ONLY new module that calls paid LLM APIs. It reserves a worst-case
cost before every call via rag_service.cross_budget and stops before exceeding
--max-cost-cny. Output is appended question-by-question and resumable.
"""
from __future__ import annotations

import argparse
from decimal import Decimal
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_service.cross_budget import CostBudget, make_budgeted_ask, record_usage_cost  # noqa: E402
from rag_service.cross_retrieval import CrossCorpusRuntime  # noqa: E402
from rag_service.research_agent import build_research_graph, make_initial_state  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except Exception as exc:
                print(f"WARN ignoring malformed line {i} in {path}: {exc}", file=sys.stderr)
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def sum_usage(usage: dict) -> tuple[int, int]:
    return (sum(int(v) for k, v in usage.items() if str(k).endswith("_in")),
            sum(int(v) for k, v in usage.items() if str(k).endswith("_out")))


def _budget_public(snap: dict) -> dict:
    return {k: v for k, v in snap.items() if k != "ledger"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Cross-collection research agent runner (budget-capped)")
    p.add_argument("--questions", default=str(ROOT / "data" / "cross_research_questions.jsonl"))
    p.add_argument("--out", default=str(ROOT / "out" / "cross_research_v1_results.jsonl"))
    p.add_argument("--summary", default=str(ROOT / "out" / "cross_research_v1_run_summary.json"))
    p.add_argument("--max-cost-cny", type=float, default=10.0)
    p.add_argument("--max-rounds", type=int, default=3)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--limit", type=int, default=0, help="first N selected questions; 0 = all")
    p.add_argument("--qids", default="", help="comma-separated subset of qids")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--api-timeout-sec", type=float, default=60.0,
                   help="per-HTTP-attempt client timeout; set <=0 to keep the SDK default")
    p.add_argument("--api-max-retries", type=int, default=1,
                   help="SDK retries for connection/timeout/server errors")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    qpath, outpath, sumpath = Path(args.questions), Path(args.out), Path(args.summary)
    questions = load_jsonl(qpath)
    if not questions:
        print(f"no questions in {qpath}")
        return 2
    if args.qids:
        want = [x.strip() for x in args.qids.split(",") if x.strip()]
        questions = [q for q in questions if q.get("qid") in set(want)]
    if args.limit and args.limit > 0:
        questions = questions[:args.limit]
    if not questions:
        print("no selected questions")
        return 2

    existing = [] if args.no_resume else load_jsonl(outpath)
    done_ids = {r.get("qid") for r in existing if r.get("qid")}
    prior = max_accum = Decimal("0")
    prior_in = prior_out = prior_calls = 0
    prior_blocked = False
    if existing:
        last = existing[-1].get("budget_after") or {}
        if last:
            prior = Decimal(str(last.get("spent_cny", "0")))
            prior_in = int(last.get("input_tokens", 0))
            prior_out = int(last.get("output_tokens", 0))
            prior_calls = int(last.get("calls", 0))
            prior_blocked = bool(last.get("blocked", False))
        else:
            for r in existing:
                u = (r.get("record") or {}).get("usage") or {}
                i, o = sum_usage(u)
                prior_in += i; prior_out += o
                prior += record_usage_cost(u); prior_calls += 1
    budget = CostBudget(args.max_cost_cny)
    if prior > 0:
        try:
            budget.adopt_spent(prior, prior_in, prior_out, prior_calls, reason="prior rows in out file")
        except Exception as exc:
            print("PRIOR SPEND EXCEEDS BUDGET:", exc)
            return 2
    if prior_blocked:
        print("WARNING: a previous run in this output was budget-blocked; no new calls will be made.")
    pending = [q for q in questions if q.get("qid") not in done_ids]
    if prior_blocked:
        pending = []

    print(f"questions selected={len(questions)} already_done={len(questions) - len(pending)} "
          f"pending={len(pending)} limit_cny={args.max_cost_cny} restored_spent={prior}")
    t_start = time.time()
    errors = []
    new_count = 0

    if pending and not prior_blocked:
        print("Loading three local retrieval collections (no API calls yet)...", flush=True)
        t_load = time.perf_counter()
        runtime = CrossCorpusRuntime(device=args.device)
        print(f"RUNTIME READY in {time.perf_counter() - t_load:.1f}s | catalog=" +
              str({c["name"]: c["size"] for c in runtime.catalog()}), flush=True)
        if args.api_timeout_sec > 0:
            # The SDK default timeout is several minutes; one stalled request
            # must not hang a budgeted pilot for the whole outer call.
            client = runtime.mh._get_client().with_options(
                timeout=float(args.api_timeout_sec), max_retries=int(args.api_max_retries))
            runtime.mh.client = client
            runtime.client = client
            print(f"API client: timeout={args.api_timeout_sec}s "
                  f"max_retries={args.api_max_retries}", flush=True)
        budget_ask = make_budgeted_ask(runtime, budget)
        graph = build_research_graph(budget_ask, lambda c, q, k: runtime.search(c, q, k),
                                     top_k=args.top_k, max_rounds=args.max_rounds)
        for idx, q in enumerate(pending, 1):
            if args.max_rounds < 1:
                raise SystemExit("--max-rounds must be >= 1")
            t0 = time.perf_counter()
            before = budget.snapshot()
            row = {
                "qid": q["qid"], "category": q.get("category"), "question": q["question"],
                "required_collections": q.get("required_collections", []),
                "expected_abstain": bool(q.get("expected_abstain", False)),
            }
            try:
                state = graph.invoke(make_initial_state(q["question"], qid=q["qid"],
                                                        max_rounds=args.max_rounds))
                rec = state.get("record")
                if not isinstance(rec, dict):
                    raise RuntimeError("graph finished without a record")
                row["status"] = "ok"
                row["record"] = rec
            except Exception as exc:
                row["status"] = "error"
                row["record"] = None
                row["error"] = f"{type(exc).__name__}: {exc}"[:1000]
                errors.append(q["qid"])
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            after = budget.snapshot()
            delta = (Decimal(after["spent_cny"]) - Decimal(before["spent_cny"])).quantize(Decimal("0.000001"))
            row["elapsed_ms"] = elapsed_ms
            row["cost_cny"] = str(delta)
            row["budget_after"] = _budget_public(after)
            if row.get("record"):
                ui, uo = sum_usage(row["record"].get("usage") or {})
                row["input_tokens"] = ui
                row["output_tokens"] = uo
                row["usage_cost_cny"] = str(record_usage_cost(row["record"].get("usage") or {}))
                row["answer_preview"] = str(row["record"].get("answer", ""))[:240]
            append_jsonl(outpath, row)
            new_count += 1
            print(f"[{idx}/{len(pending)}] {q['qid']} {row['status']} {elapsed_ms}ms "
                  f"delta_cny={delta} spent={after['spent_cny']} calls={after['calls']} "
                  f"tokens={row.get('input_tokens', 0)}+{row.get('output_tokens', 0)} "
                  f"rounds={(row.get('record') or {}).get('n_retrieval_rounds', 0)} "
                  f"stop={(row.get('record') or {}).get('stop_reason', '')}", flush=True)
            if budget.blocked:
                print("BUDGET CAP REACHED: stopping before more calls.", flush=True)
                break

    snap = budget.snapshot()
    summary = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "wall_seconds_this_invocation": round(time.time() - t_start, 1),
        "questions_file": str(qpath), "results_file": str(outpath),
        "n_selected": len(questions), "n_already_done_before_run": len(questions) - len(pending),
        "n_new_this_run": new_count, "n_errors_this_run": len(errors),
        "config": {"max_rounds": args.max_rounds, "top_k": args.top_k, "device": args.device,
                   "max_cost_cny": args.max_cost_cny, "model": "deepseek-chat (CrossCorpusRuntime default)",
                   "api_timeout_sec": args.api_timeout_sec, "api_max_retries": args.api_max_retries},
        "budget": snap,
        "pricing_assumption": "CNY 2/M input + 8/M output; conservative budget, not an invoice",
    }
    sumpath.parent.mkdir(parents=True, exist_ok=True)
    sumpath.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"RUN SUMMARY {sumpath} | spent={snap['spent_cny']} CNY / {snap['limit_cny']} "
          f"input={snap['input_tokens']} output={snap['output_tokens']} calls={snap['calls']}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
