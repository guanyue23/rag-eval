"""One-shot local evaluation of the frozen semantic-router chat front door.

Loads the calibrated artifact (threshold/calibrator frozen before holdout),
reads data/chat_gate_holdout.jsonl ONCE, and writes a report.  It never fits,
never searches for a new threshold, never changes routes and never calls an LLM.
This is a local bge-m3 embedding only (no API, no generated answer).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rag_service.chat_gate import DIRECT_LABELS, load_calibrated_gate  # noqa: E402
from calibrate_chat_gate import LocalBgeM3Encoder, read_jsonl, summarize  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_holdout(rows: list[dict], artifact: dict, calibration: list[dict]) -> None:
    assert len(rows) == 36, len(rows)
    ids = [r["id"] for r in rows]
    texts = [r["text"] for r in rows]
    assert len(ids) == len(set(ids)) and len(texts) == len(set(texts))
    assert all(str(i).startswith("hold_") for i in ids)
    assert Counter(r["expected_route"] for r in rows) == {"direct": 18, "retrieve": 18}
    direct = [r for r in rows if r["expected_route"] == "direct"]
    assert Counter(r["label"] for r in direct) == {name: 3 for name in DIRECT_LABELS}
    assert all(r["label"] is None for r in rows if r["expected_route"] == "retrieve")
    seed = {u for r in artifact["routes"] for u in r["utterances"]}
    cal = {r["text"] for r in calibration}
    assert not (seed & set(texts)), "holdout overlaps stored seed utterance"
    assert not (cal & set(texts)), "holdout overlaps calibration text"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", default=str(ROOT / "out" / "chat_gate_calibrated.json"))
    ap.add_argument("--holdout", default=str(ROOT / "data" / "chat_gate_holdout.jsonl"))
    ap.add_argument("--calibration", default=str(ROOT / "data" / "chat_gate_calibration.jsonl"))
    ap.add_argument("--report", default=str(ROOT / "out" / "chat_gate_holdout_report.json"))
    ap.add_argument("--model", default="D:/DSH-data/workspace_history_chat/models/bge-m3")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    artifact_path = Path(args.artifact)
    holdout_path = Path(args.holdout)
    calibration_path = Path(args.calibration)
    report_path = Path(args.report)
    if report_path.exists():
        raise FileExistsError(f"refusing to rerun an already-written holdout report: {report_path}")
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "chat_gate_calibrated.v1":
        raise ValueError("unsupported gate artifact")
    threshold = float(payload["threshold"])
    rows = read_jsonl(holdout_path)
    calibration = read_jsonl(calibration_path)
    validate_holdout(rows, payload, calibration)
    if args.device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    encoder = LocalBgeM3Encoder(args.model, device, args.batch_size)
    gate = load_calibrated_gate(artifact_path, encoder)
    assert abs(gate.threshold - threshold) < 1e-15
    texts = [r["text"] for r in rows]
    t0 = time.perf_counter()
    scores = asyncio.run(gate.router._scores_many(texts))
    summary, details = summarize(gate.router, rows, scores, threshold)
    actual = []
    for row, d in zip(rows, details):
        choice = gate.decide(row["text"])
        actual.append({"route": choice.route, "label": choice.label,
                       "confidence": choice.confidence, "threshold": choice.threshold,
                       "fallback": choice.fallback})
        if (choice.route == "direct") != d["routed_direct"]:
            raise AssertionError(f"live gate differs from frozen-score summary for {row['id']}")
        if choice.route == "direct" and choice.label != d["routed_label"]:
            raise AssertionError(f"live gate label differs for {row['id']}")
    elapsed = time.perf_counter() - t0
    for d, a in zip(details, actual):
        d["gate_decision"] = a
    by_category: dict[str, dict] = {}
    for d in details:
        cat = str(d.get("category") or "?" )
        x = by_category.setdefault(cat, {"n": 0, "expected_direct": 0, "direct_routed": 0,
                                         "must_retrieve_routed_direct": 0})
        x["n"] += 1
        if d["expected_route"] == "direct":
            x["expected_direct"] += 1
            x["direct_routed"] += int(d["routed_direct"])
        else:
            x["must_retrieve_routed_direct"] += int(d["routed_direct"])
    gate_pass = (summary["must_retrieve_routed_direct"] == 0
                 and summary["direct_routed"] >= 15
                 and summary["direct_wrong_label"] == 0)
    report = {
        "schema_version": "chat_gate_holdout_report.v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Single frozen-threshold evaluation on held-out local embedding data; no LLM API, no threshold change.",
        "encoder_model": args.model, "device": device,
        "artifact": str(artifact_path), "holdout": str(holdout_path),
        "sha256": {"artifact": sha256(artifact_path), "holdout": sha256(holdout_path)},
        "gate_fit_method": payload.get("fit_method"), "threshold": threshold,
        "gate_pass": gate_pass,
        "pass_rule": "zero must-retrieve -> direct; direct_routed >= 15/18; zero wrong-label direct",
        "summary": summary, "by_category": by_category,
        "seconds": round(elapsed, 3), "predictions": details,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"gate_pass": gate_pass, "threshold": threshold, "summary": summary,
                      "by_category": by_category, "report": str(report_path),
                      "seconds": round(elapsed, 3)}, ensure_ascii=False, indent=2))
    return 0 if gate_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
