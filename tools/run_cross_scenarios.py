"""Multi-turn cross-collection scenario runner (default: validation only).

Without --run this script only validates the JSONL and refuses to touch model
clients or the network. With --run (which needs explicit user approval for that
exact batch and budget) it sends each frozen turn through /api/chat in-process,
using one shared CostBudget hard cap and appending raw results after every turn.

The old 35-question, 27-turn and retrieval-diag results are never overwritten.
There is no automatic resume/retry loop: an aborted run stops after writing what
already happened, and a rerun needs new output paths.
"""
from __future__ import annotations

import argparse
from decimal import Decimal
import hashlib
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

from evaluate_cross_scenarios import load_jsonl  # noqa: E402
from evaluate_cross_scenarios_v2 import evaluate as evaluate_scenarios  # noqa: E402


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def public_snapshot(snap: dict) -> dict:
    return {k: v for k, v in snap.items() if k != "ledger"}


def delta_cny(before: dict, after: dict) -> str:
    return str((Decimal(str(after["spent_cny"])) - Decimal(str(before["spent_cny"]))).quantize(Decimal("0.000001")))


class GloballyBudgetedRuntime:
    def __init__(self, inner: Any, budget: Any) -> None:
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


def validate_dataset(threads: list[dict]) -> dict:
    if not threads:
        raise ValueError("empty dataset")
    ids = [th.get("thread_id") for th in threads]
    if len(ids) != len(set(ids)) or not all(isinstance(x, str) and x for x in ids):
        raise ValueError("thread ids must be unique non-empty strings")
    by_group = {}
    for th in threads:
        g = th.get("group")
        if not isinstance(g, str) or not g:
            raise ValueError(f"bad group for {th.get('thread_id')}")
        by_group[g] = by_group.get(g, 0) + 1
        turns = th.get("turns") or []
        if not turns:
            raise ValueError(f"no turns for {th.get('thread_id')}")
        want = [f"t{i + 1}" for i in range(len(turns))]
        if [t.get("turn_id") for t in turns] != want:
            raise ValueError(f"turn ids not sequential for {th.get('thread_id')}")
        for turn in turns:
            if not isinstance(turn.get("message"), str) or not turn["message"].strip():
                raise ValueError("empty message")
            exp = turn.get("expect") or {}
            if exp.get("route") not in ("clarify", "retrieve"):
                raise ValueError("bad expect.route")
            if exp.get("status") not in ("completed", "needs_clarification"):
                raise ValueError("bad expect.status")
            if exp.get("route") == "clarify" and exp.get("status") != "needs_clarification":
                raise ValueError("clarify status mismatch")
            if exp.get("route") == "retrieve" and exp.get("status") != "completed":
                raise ValueError("retrieve status mismatch")
            if not isinstance(exp.get("expected_abstain"), bool):
                raise ValueError("expected_abstain must be bool")
            if exp.get("route") == "clarify":
                if exp.get("gold_cids") or exp.get("required_collections"):
                    raise ValueError("clarify turn must not require gold/collections")
            else:
                if not exp.get("gold_cids") or not exp.get("required_collections"):
                    raise ValueError("retrieve turn missing gold_cids/required_collections")
                for gid in exp["gold_cids"]:
                    if str(gid).split(":", 1)[0] not in exp["required_collections"]:
                        raise ValueError("gold cid prefix not in required_collections")
            for key in ("any_regex", "anchor_any", "clarification_any"):
                patterns = exp.get(key)
                if patterns:
                    for p in patterns:
                        re.compile(p)
            for chk in exp.get("checks") or []:
                if not chk.get("name") or not chk.get("any_regex"):
                    raise ValueError("bad answer check")
                for p in chk["any_regex"]:
                    re.compile(p)
    return {"n_threads": len(threads), "n_turns": sum(len(th["turns"]) for th in threads),
            "by_group_threads": dict(sorted(by_group.items()))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Cross-collection multi-turn scenario runner (validation by default)")
    ap.add_argument("--run", action="store_true", help="actually call the paid chat endpoint; otherwise validate only")
    ap.add_argument("--phase", choices=("dev", "final"), default="dev", help="label this batch in outputs; final marks the frozen acceptance run")
    ap.add_argument("--dataset", default=str(ROOT / "data" / "cross_scenarios_v1_dev.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "out" / "cross_scenarios_v1_dev_results.jsonl"))
    ap.add_argument("--summary", default=str(ROOT / "out" / "cross_scenarios_v1_dev_summary.json"))
    ap.add_argument("--checkpoint-db", default=str(ROOT / "out" / "cross_scenarios_v1_dev_checkpoints.sqlite3"))
    ap.add_argument("--max-cost-cny", default="1.5")
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gate-device", default="cpu")
    ap.add_argument("--gate-batch-size", type=int, default=16)
    ap.add_argument("--gate-model", default="D:/DSH-data/workspace_history_chat/models/bge-m3")
    ap.add_argument("--gate-artifact", default=str(ROOT / "out" / "chat_gate_calibrated.json"))
    ap.add_argument("--api-timeout-sec", type=float, default=60.0)
    ap.add_argument("--api-max-retries", type=int, default=1)
    args = ap.parse_args(argv)

    dataset_path = Path(args.dataset)
    raw_bytes = dataset_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    threads = load_jsonl(dataset_path)
    stats = validate_dataset(threads)
    print("VALIDATION:", json.dumps(stats, ensure_ascii=False), "sha256=" + sha, flush=True)

    output_paths = [Path(args.out), Path(args.summary), Path(args.checkpoint_db),
                    Path(args.checkpoint_db + "-wal"), Path(args.checkpoint_db + "-shm")]
    existed = [str(x) for x in output_paths if x.exists()]
    if existed:
        print("REFUSING TO OVERWRITE existing scenario output:", existed)
        return 2
    if not args.run:
        print("VALIDATION ONLY: no API called. Pass --run to execute this frozen dataset.", flush=True)
        print("dataset:", args.dataset, "| threads:", stats["n_threads"], "| turns:", stats["n_turns"],
              "| max cost CNY:", args.max_cost_cny, "| max_rounds:", args.max_rounds, "| top_k:", args.top_k)
        return 0

    # Imported only for a real approved run; validation stays lightweight.
    from rag_service.cross_budget import CostBudget
    from rag_service.chat_app import create_chat_app
    from rag_service.chat_gate import load_calibrated_gate
    from rag_service.cross_retrieval import CrossCorpusRuntime
    from calibrate_chat_gate import LocalBgeM3Encoder
    from fastapi.testclient import TestClient

    budget = CostBudget(args.max_cost_cny)
    print("Loading runtime (local retrieval models only; no API yet)...", flush=True)
    t_load = time.perf_counter()
    runtime = CrossCorpusRuntime(device=args.device)
    print(f"runtime ready in {time.perf_counter() - t_load:.1f}s | catalog="
          + str({c["name"]: c["size"] for c in runtime.catalog()}), flush=True)
    if args.api_timeout_sec > 0:
        client_llm = runtime.mh._get_client().with_options(
            timeout=float(args.api_timeout_sec), max_retries=int(args.api_max_retries))
        runtime.mh.client = client_llm
        runtime.client = client_llm
        print(f"API client timeout={args.api_timeout_sec}s max_retries={args.api_max_retries}", flush=True)
    print("Loading calibrated gate encoder on", args.gate_device, flush=True)
    gate_encoder = LocalBgeM3Encoder(args.gate_model, args.gate_device, args.gate_batch_size)
    gate = load_calibrated_gate(args.gate_artifact, gate_encoder)
    gate_info = {"threshold": float(gate.threshold), "calibrated": bool(gate.router.calibrated),
                 "allowed_labels": sorted(getattr(gate, "allowed_labels", []) or [])}
    print("GATE READY", json.dumps(gate_info, ensure_ascii=False), flush=True)

    wrapped = GloballyBudgetedRuntime(runtime, budget)
    app = create_chat_app(runtime=wrapped, gate=gate, checkpoint_db=args.checkpoint_db,
                          max_rounds=args.max_rounds, max_cost_cny=args.max_cost_cny)
    expected_rows = stats["n_turns"]
    row_count = 0
    aborted = None
    sent: dict[str, list[dict]] = {th["thread_id"]: [] for th in threads}
    thread_ids: dict[str, str | None] = {th["thread_id"]: None for th in threads}
    readbacks: list[dict] = []
    t_start = time.time()
    with TestClient(app, raise_server_exceptions=False) as client:
        health = client.get("/health")
        print("HEALTH", health.status_code, health.json(), flush=True)
        if health.status_code != 200:
            print("HEALTH FAILED; abort before any paid call")
            return 2
        max_depth = max(len(th["turns"]) for th in threads)
        for depth in range(max_depth):
            for th in threads:
                label = th["thread_id"]
                if depth >= len(th["turns"]):
                    continue
                turn = th["turns"][depth]
                if depth == 0 and thread_ids[label] is not None:
                    aborted = f"thread id already set before first turn for {label}"
                    break
                if depth > 0 and not thread_ids[label]:
                    aborted = f"missing thread_id for {label} at depth {depth}"
                    break
                payload = {"message": turn["message"], "turn_id": turn["turn_id"]}
                if depth > 0:
                    payload["thread_id"] = thread_ids[label]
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
                    thread_ids[label] = str(body["thread_id"])
                row = {"phase": "scenario_" + args.phase, "index": row_count + 1, "dataset_thread_id": label,
                       "group": th["group"], "scenario": th["scenario"], "turn_index": depth,
                       "turn_id": turn["turn_id"], "message": turn["message"],
                       "http_status": rr.status_code, "response": body, "elapsed_ms": wall_ms,
                       "cost_cny": delta_cny(before, after), "budget_after": public_snapshot(after)}
                append_jsonl(Path(args.out), row)
                row_count += 1
                sent[label].append(turn)
                print(f"DEV [{row_count}/{expected_rows}] {label}.{turn['turn_id']} ({th['group']}) "
                      f"HTTP {rr.status_code} {wall_ms}ms delta_cny={row['cost_cny']} spent={after['spent_cny']} "
                      f"calls={after['calls']}", flush=True)
                if rr.status_code != 200:
                    aborted = f"{label}.{turn['turn_id']} HTTP {rr.status_code}"
                    break
                if depth == 0 and not thread_ids[label]:
                    aborted = f"{label} first response missing thread_id"
                    break
                if budget.blocked:
                    aborted = "global budget blocked"
                    break
            if aborted:
                break

        for th in threads:
            label = th["thread_id"]
            tid = thread_ids[label]
            if not tid:
                readbacks.append({"dataset_thread_id": label, "ok": False, "error": "no thread id"})
                continue
            r = client.get("/api/chat/" + tid)
            try:
                j = r.json()
            except Exception:
                j = {"raw": r.text[:500]}
            turns = (j or {}).get("turns") or []
            exp_qs = [x["message"] for x in sent[label]]
            exp_ids = [x["turn_id"] for x in sent[label]]
            got_qs = [x.get("question") for x in turns]
            got_ids = [x.get("turn_id") for x in turns]
            ok = bool(r.status_code == 200 and got_qs == exp_qs and got_ids == exp_ids)
            readbacks.append({"dataset_thread_id": label, "thread_id": tid, "ok": ok,
                              "http_status": r.status_code, "n_turns": len(turns),
                              "sent_turns": len(sent[label]), "expected_turns": len(th["turns"])})
        tids = [x.get("thread_id") for x in readbacks if x.get("thread_id")]
        readbacks.append({"global_check": True, "unique_thread_ids": len(tids) == len(set(tids)),
                          "n_threads": len(tids)})

    snap = budget.snapshot()
    rows = load_jsonl(Path(args.out)) if Path(args.out).exists() else []
    ev = evaluate_scenarios(rows, threads)
    config = {"dataset": str(dataset_path), "dataset_sha256": sha, "phase": args.phase, "max_cost_cny": str(args.max_cost_cny),
              "max_rounds": args.max_rounds, "top_k": args.top_k, "device": args.device,
              "gate_device": args.gate_device, "api_timeout_sec": args.api_timeout_sec,
              "api_max_retries": args.api_max_retries, "gate_artifact": args.gate_artifact,
              "gate": gate_info, "checkpoint_db": args.checkpoint_db,
              "pricing": "CNY 2/M input + 8/M output; budget-price estimate, not an invoice"}
    readbacks_ok = bool(readbacks and readbacks[-1].get("unique_thread_ids")
                        and all(x.get("ok") for x in readbacks if "global_check" not in x)
                        and all(x.get("sent_turns") == x.get("expected_turns") for x in readbacks if "global_check" not in x))
    clean = bool(aborted is None and row_count == expected_rows and readbacks_ok and not snap.get("blocked"))
    summary = {"schema_version": "cross_scenario_run.v1", "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
               "wall_seconds": round(time.time() - t_start, 1), "aborted": aborted, "run_clean": clean,
               "config": config, "budget": public_snapshot(snap),
               "counts": {"rows": row_count, "expected_rows": expected_rows},
               "readbacks": readbacks, "readbacks_ok": readbacks_ok, "evaluation": ev,
               "notes": (["Frozen final acceptance batch; one run, no prompt or threshold tuning.",
                         "One shared budget covers resolver and research calls; no automatic resume or rerun.",
                         "Answer regex and citation-existence checks are deterministic, not semantic judgment.",
                         "Stage coverage uses retrieval diagnostics logged by this run; old outputs lack them."]
                        if args.phase == "final" else
                        ["Development batch for debugging; not a final acceptance score.",
                         "One shared budget covers resolver and research calls; no automatic resume or rerun.",
                         "Answer regex and citation-existence checks are deterministic, not semantic judgment.",
                         "Stage coverage uses retrieval diagnostics logged by this run; old outputs lack them."])}
    Path(args.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("SCENARIO RUN FINISHED", json.dumps({"aborted": aborted, "run_clean": clean,
          "spent_cny": snap.get("spent_cny"), "calls": snap.get("calls"),
          "input_tokens": snap.get("input_tokens"), "output_tokens": snap.get("output_tokens"),
          "rows": row_count}, ensure_ascii=False), flush=True)
    o = ev["overall"]
    print("EVAL overall base/full turns:", o["n_turns_base_pass"], o["n_turns_full_pass"],
          "/", o["n_turns"], "| threads:", o["n_threads_base_pass"], o["n_threads_full_pass"],
          "/", o["n_threads"], flush=True)
    return 0 if clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
