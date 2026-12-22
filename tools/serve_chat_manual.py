"""Local manual-test server for the cross-collection Chat Gateway.

This script only serves the page and the existing /api/chat routes. It never
posts a question by itself. Opening the page, /health, and reading a thread do
not call an LLM. A question the user submits can call the paid API, so one
shared in-process CostBudget limits ALL manual calls. Its starting spend also
includes the recorded dev and final acceptance batches and earlier manual calls.

Run from the project root with the main conda Python (see README §40):
  python -B tools/serve_chat_manual.py --port 8001
  python -B tools/serve_chat_manual.py --check-budget-only
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

DEFAULT_TOTAL_BUDGET_CNY = "10.0"
DEFAULT_PER_TURN_CAP_CNY = "0.20"
DEFAULT_DEV_SUMMARY = ROOT / "out" / "cross_scenarios_v1_dev_summary.json"
DEFAULT_FINAL_SUMMARY = ROOT / "out" / "cross_scenarios_v1_final_summary.json"
DEFAULT_LEDGER = ROOT / "out" / "chat_manual_spend.json"
DEFAULT_CHECKPOINT = ROOT / "out" / "chat_manual_checkpoints.sqlite3"
DEFAULT_GATE_MODEL = "D:/DSH-data/workspace_history_chat/models/bge-m3"
DEFAULT_GATE_ARTIFACT = ROOT / "out" / "chat_gate_calibrated.json"


def _read_ledger(path: Path) -> dict:
    if not path.exists():
        return {"manual_spent_cny": "0", "input_tokens": 0, "output_tokens": 0,
                "calls": 0, "aborted_calls": 0}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != "chat_manual_spend.v1":
        raise ValueError("unexpected manual ledger schema in " + str(path))
    return data


def _summary_spend(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError("required completed-batch summary is missing: " + str(path))
    data = json.loads(path.read_text(encoding="utf-8"))
    budget = data.get("budget") or {}
    if "spent_cny" not in budget:
        raise ValueError("summary has no budget.spent_cny: " + str(path))
    return {"spent_cny": str(Decimal(str(budget["spent_cny"])).quantize(Decimal("0.000001"))),
            "input_tokens": int(budget.get("input_tokens", 0)),
            "output_tokens": int(budget.get("output_tokens", 0)),
            "calls": int(budget.get("calls", 0))}


def budget_plan(total_budget_cny: str, dev_summary: Path, final_summary: Path,
                ledger_path: Path) -> dict:
    """Combine already-recorded spend and return the remaining overall allowance."""
    total = Decimal(str(total_budget_cny))
    if total <= 0:
        raise ValueError("total_budget_cny must be positive")
    dev = _summary_spend(dev_summary)
    final = _summary_spend(final_summary)
    prior = _read_ledger(ledger_path)
    prior_spent = Decimal(str(prior.get("manual_spent_cny", "0")))
    spent = (Decimal(dev["spent_cny"]) + Decimal(final["spent_cny"]) + prior_spent).quantize(Decimal("0.000001"))
    remaining = (total - spent).quantize(Decimal("0.000001"))
    return {"total_budget_cny": str(total), "dev_spent_cny": dev["spent_cny"],
            "final_spent_cny": final["spent_cny"], "previous_manual_spent_cny": str(prior_spent),
            "recorded_spend_cny": str(spent), "remaining_before_manual_cny": str(remaining),
            "dev_input_tokens": dev["input_tokens"], "dev_output_tokens": dev["output_tokens"],
            "dev_calls": dev["calls"], "final_input_tokens": final["input_tokens"],
            "final_output_tokens": final["output_tokens"], "final_calls": final["calls"],
            "manual_input_tokens": int(prior.get("input_tokens", 0)),
            "manual_output_tokens": int(prior.get("output_tokens", 0)),
            "manual_calls": int(prior.get("calls", 0)),
            "manual_aborted_calls": int(prior.get("aborted_calls", 0))}


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class BudgetedRuntime:
    """Forward runtime attributes; account every ask before and after the call."""

    def __init__(self, inner: Any, budget: Any, ledger_path: Path, prior: dict) -> None:
        self.inner = inner
        self.budget = budget
        self.ledger_path = ledger_path
        self._ledger_lock = threading.Lock()
        self._spent = Decimal(str(prior.get("manual_spent_cny", "0")))
        self._in = int(prior.get("input_tokens", 0))
        self._out = int(prior.get("output_tokens", 0))
        self._calls = int(prior.get("calls", 0))
        self._aborted = int(prior.get("aborted_calls", 0))

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def _persist(self) -> None:
        with self._ledger_lock:
            _write_json_atomic(self.ledger_path, {
                "schema": "chat_manual_spend.v1",
                "manual_spent_cny": str(self._spent.quantize(Decimal("0.000001"))),
                "input_tokens": self._in, "output_tokens": self._out,
                "calls": self._calls, "aborted_calls": self._aborted,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            })

    def ask(self, messages: list[dict], max_tokens: int, json_mode: bool = False):
        ticket = self.budget.reserve(messages, max_tokens)
        try:
            raw, usage = self.inner.ask(messages, max_tokens, json_mode)
        except Exception as exc:
            charged = self.budget.abort(ticket, f"{type(exc).__name__}: {exc}")
            self._spent += charged
            self._aborted += 1
            self._persist()
            raise
        charged = self.budget.settle(ticket, usage)
        self._spent += charged
        self._in += int(usage.get("in", 0))
        self._out += int(usage.get("out", 0))
        self._calls += 1
        self._persist()
        return raw, usage


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Local manual Chat Gateway page (no automatic paid calls)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--total-budget-cny", default=DEFAULT_TOTAL_BUDGET_CNY,
                    help="overall project budget; recorded dev, final, and previous manual spend are subtracted")
    ap.add_argument("--max-cost-per-turn-cny", default=DEFAULT_PER_TURN_CAP_CNY,
                    help="per-request cap handed to the existing Chat Gateway budget")
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gate-device", default="cpu")
    ap.add_argument("--gate-batch-size", type=int, default=16)
    ap.add_argument("--gate-model", default=DEFAULT_GATE_MODEL)
    ap.add_argument("--gate-artifact", default=str(DEFAULT_GATE_ARTIFACT))
    ap.add_argument("--api-timeout-sec", type=float, default=60.0)
    ap.add_argument("--api-max-retries", type=int, default=1)
    ap.add_argument("--checkpoint-db", default=str(DEFAULT_CHECKPOINT))
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    ap.add_argument("--dev-summary", default=str(DEFAULT_DEV_SUMMARY))
    ap.add_argument("--final-summary", default=str(DEFAULT_FINAL_SUMMARY))
    ap.add_argument("--check-budget-only", action="store_true",
                    help="print the budget calculation and exit without loading models or serving")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ledger_path = Path(args.ledger)
    try:
        prior = _read_ledger(ledger_path)
        plan = budget_plan(args.total_budget_cny, Path(args.dev_summary), Path(args.final_summary), ledger_path)
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print("BUDGET CHECK FAILED:", exc, flush=True)
        return 2
    remaining = Decimal(plan["remaining_before_manual_cny"])
    if args.check_budget_only:
        print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
        print("remaining_before_manual_cny=" + str(remaining), flush=True)
        return 0
    if remaining <= 0:
        print("NO BUDGET LEFT: recorded spend already reaches the overall budget", flush=True)
        return 2
    if Decimal(str(args.max_cost_per_turn_cny)) <= 0:
        print("max-cost-per-turn-cny must be positive", flush=True)
        return 2

    # Imports are after the cheap budget-only path so a budget check never loads models.
    from rag_service.cross_budget import CostBudget
    from rag_service.chat_app import create_chat_app
    from rag_service.chat_gate import load_calibrated_gate
    from rag_service.cross_retrieval import CrossCorpusRuntime
    from calibrate_chat_gate import LocalBgeM3Encoder

    budget = CostBudget(args.total_budget_cny)
    budget.adopt_spent(Decimal(plan["recorded_spend_cny"]),
                       input_tokens=(int(plan["dev_input_tokens"]) + int(plan["final_input_tokens"]) +
                                     int(plan["manual_input_tokens"])),
                       output_tokens=(int(plan["dev_output_tokens"]) + int(plan["final_output_tokens"]) +
                                      int(plan["manual_output_tokens"])),
                       calls=(int(plan["dev_calls"]) + int(plan["final_calls"]) + int(plan["manual_calls"])),
                       reason="dev batch + final acceptance + earlier manual spend")
    print("MANUAL BUDGET PLAN", json.dumps(plan, ensure_ascii=False), flush=True)
    print("Per-turn cap CNY: " + str(args.max_cost_per_turn_cny), flush=True)
    print("Loading local retrieval models (no paid API call yet)...", flush=True)
    t0 = time.perf_counter()
    runtime = CrossCorpusRuntime(device=args.device)
    print(f"runtime ready in {time.perf_counter() - t0:.1f}s | catalog=" +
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
    print("GATE READY", json.dumps({"threshold": float(gate.threshold),
          "calibrated": bool(gate.router.calibrated),
          "allowed_labels": sorted(getattr(gate, "allowed_labels", []) or [])}, ensure_ascii=False), flush=True)
    wrapped = BudgetedRuntime(runtime, budget, ledger_path, prior)
    app = create_chat_app(runtime=wrapped, gate=gate, checkpoint_db=args.checkpoint_db,
                          max_rounds=args.max_rounds, max_cost_cny=args.max_cost_per_turn_cny)
    print(f"MANUAL CHAT READY: http://{args.host}:{args.port}/", flush=True)
    print("Open this link in the local browser. Closing the page does not spend money.", flush=True)
    print("Stop with Ctrl+C in the terminal that runs this process.", flush=True)
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
