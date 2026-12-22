"""Locally calibrate the optional semantic-router chat front door (no LLM API).

It reads the route seeds plus the held-out CALIBRATION set only. It never opens
the frozen holdout file; use tools/evaluate_chat_gate.py after this artifact is
written. The fitted calibrator and threshold are saved to out/chat_gate_calibrated.json.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rag_service.chat_gate import DIRECT_LABELS, build_semantic_router_gate  # noqa: E402


class LocalBgeM3Encoder:
    """Callable + async adapter for a locally saved SentenceTransformer."""

    def __init__(self, model_dir: str, device: str, batch_size: int) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_dir = str(model_dir)
        self.device = device
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_dir, device=device)
        print(f"loaded {model_dir} on {device}", flush=True)

    def __call__(self, texts):
        docs = [str(x) for x in texts]
        vectors = self.model.encode(
            docs, normalize_embeddings=True, convert_to_numpy=True,
            show_progress_bar=False, batch_size=self.batch_size,
        )
        return vectors.tolist()

    async def acall(self, texts):
        return await asyncio.to_thread(self, list(texts))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def validate(routes_payload: dict, cal: list[dict]) -> None:
    routes = routes_payload["routes"]
    names = [r["name"] for r in routes]
    assert set(names) == set(DIRECT_LABELS) and len(names) == len(set(names)), names
    assert sum(len(r["utterances"]) for r in routes) > 0
    seed_texts = {str(u) for r in routes for u in r["utterances"]}
    texts = [r["text"] for r in cal]
    assert len(texts) == len(set(texts)), "duplicate calibration text"
    assert not (seed_texts & set(texts)), "calibration overlaps stored seed utterance"
    assert len(cal) == 36, len(cal)
    assert Counter(r["expected_route"] for r in cal) == {"direct": 18, "retrieve": 18}
    direct = [r for r in cal if r["expected_route"] == "direct"]
    assert Counter(r["label"] for r in direct) == {name: 3 for name in DIRECT_LABELS}
    assert all(r["label"] is None for r in cal if r["expected_route"] == "retrieve")


def summarize(router, rows: list[dict], scores: list[dict[str, float]], threshold: float) -> tuple[dict, list[dict]]:
    details = []
    for row, score in zip(rows, scores):
        choice = router._choose(score, 1, threshold)
        probs = router._probs(score)
        top = max(score, key=score.__getitem__)
        name = getattr(choice, "name", None)
        details.append({
            "id": row["id"], "text": row["text"],
            "expected_route": row["expected_route"], "expected_label": row.get("label"),
            "category": row.get("category"),
            "top_raw_label": top, "top_raw_score": float(score[top]),
            "top_calibrated_prob": float(probs[top]),
            "routed_direct": name is not None, "routed_label": name,
            "route_ok": (name is not None) == (row["expected_route"] == "direct"),
            "label_ok": (name == row.get("label")) if row["expected_route"] == "direct" else name is None,
        })
    direct = [d for d in details if d["expected_route"] == "direct"]
    neg = [d for d in details if d["expected_route"] == "retrieve"]
    summary = {
        "n": len(details), "n_direct": len(direct), "n_retrieve": len(neg),
        "direct_routed": sum(d["routed_direct"] for d in direct),
        "direct_label_correct": sum(d["label_ok"] for d in direct),
        "direct_wrong_label": sum(d["routed_direct"] and not d["label_ok"] for d in direct),
        "direct_missed_to_retrieve": sum(not d["routed_direct"] for d in direct),
        "must_retrieve_routed_direct": sum(d["routed_direct"] for d in neg),
        "must_retrieve_kept_retrieve": sum(not d["routed_direct"] for d in neg),
        "route_accuracy": sum(d["route_ok"] for d in details) / len(details),
    }
    return summary, details


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", default=str(ROOT / "data" / "chat_gate_routes.json"))
    ap.add_argument("--calibration", default=str(ROOT / "data" / "chat_gate_calibration.jsonl"))
    ap.add_argument("--model", default="D:/DSH-data/workspace_history_chat/models/bge-m3")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--method", choices=["platt", "isotonic"], default="platt")
    ap.add_argument("--artifact", default=str(ROOT / "out" / "chat_gate_calibrated.json"))
    ap.add_argument("--report", default=str(ROOT / "out" / "chat_gate_calibration_report.json"))
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    routes_payload = json.loads(Path(args.routes).read_text(encoding="utf-8"))
    cal = read_jsonl(Path(args.calibration))
    validate(routes_payload, cal)
    if args.device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    encoder = LocalBgeM3Encoder(args.model, device, args.batch_size)
    gate = build_semantic_router_gate(encoder, routes_payload["routes"],
                                      threshold=0.5, top_k=args.top_k)
    router = gate.router
    X = [r["text"] for r in cal]
    y = [r.get("label") if r["expected_route"] == "direct" else None for r in cal]
    t0 = time.perf_counter()
    fit_report = router.fit(X, y, method=args.method)
    fit_s = time.perf_counter() - t0
    print("fit:", fit_report, f"({fit_s:.2f}s)", flush=True)

    # The calibration is the only data used to select the threshold. Scores and
    # probabilities are per-query; the router equally accepts lower-ranked routes.
    scores = asyncio.run(router._scores_many(X))
    all_probs = [router._probs(s) for s in scores]
    candidates = sorted({float(p) for probs in all_probs for p in probs.values()} | {1.0})
    trials = []
    for threshold in candidates:
        summary, _ = summarize(router, cal, scores, threshold)
        trials.append({"threshold": threshold, **summary})
    # A direct answer with the wrong template is also a front-door error. Require
    # both zero factual leakage and zero wrong-label direct routes on calibration.
    feasible = [t for t in trials if t["must_retrieve_routed_direct"] == 0
                and t["direct_wrong_label"] == 0]
    if not feasible:
        print("NO FEASIBLE THRESHOLD: cannot get zero false directs and zero wrong labels on calibration")
        return 2
    # Prefer correct template (label), then routed recall, then a higher bar.
    chosen = max(feasible, key=lambda t: (t["direct_label_correct"], t["direct_routed"], t["threshold"]))
    # Do not sit exactly on a calibrated probability (tiny float differences on a
    # later single-query call can flip >=). Move into the open interval between
    # the chosen bar and the next lower observed probability; by construction all
    # predictions are unchanged in that interval.
    chosen_bar = float(chosen["threshold"])
    below = [float(c) for c in candidates if float(c) < chosen_bar]
    lower_neighbor = max(below, default=0.0)
    threshold = (lower_neighbor + chosen_bar) / 2.0
    if not (lower_neighbor < threshold < chosen_bar):
        raise AssertionError((lower_neighbor, threshold, chosen_bar))
    summary, details = summarize(router, cal, scores, threshold)
    for key in ("direct_routed", "direct_label_correct", "direct_wrong_label",
                "must_retrieve_routed_direct"):
        if summary[key] != chosen[key]:
            raise AssertionError((key, summary[key], chosen[key]))
    if summary["must_retrieve_routed_direct"] != 0:
        raise AssertionError("threshold did not survive exact recheck")
    gate.threshold = threshold
    gate.router.confidence_threshold = threshold
    # Use the public gate method to verify the saved setting is what decides.
    live_routes = [gate.decide(t).route for t in X]
    assert sum(x == "direct" for x in live_routes) == summary["direct_routed"], (sum(x == "direct" for x in live_routes), summary)
    if summary["must_retrieve_routed_direct"] != 0 or summary["direct_wrong_label"] != 0:
        raise AssertionError(summary)

    created = datetime.now(timezone.utc).isoformat()
    artifact = {
        "schema_version": "chat_gate_calibrated.v1",
        "created_at_utc": created,
        "encoder_model": args.model, "top_k": args.top_k,
        "routes": routes_payload["routes"],
        "threshold": threshold,
        "calibrator": router.calibrator.to_dict(),
        "fit_method": args.method,
        "fit_n": len(X),
        "note": "Threshold selected only on chat_gate_calibration.jsonl; holdout untouched by this script.",
    }
    Path(args.artifact).parent.mkdir(parents=True, exist_ok=True)
    Path(args.artifact).write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = {
        "schema_version": "chat_gate_calibration_report.v1",
        "created_at_utc": created, "encoder_model": args.model,
        "device": device, "routes": len(routes_payload["routes"]),
        "stored_seed_utterances": sum(len(r["utterances"]) for r in routes_payload["routes"]),
        "fit_report": {"method": getattr(fit_report, "method", args.method),
                       "n": getattr(fit_report, "n", len(X)),
                       "accuracy": getattr(fit_report, "accuracy", None),
                       "ece": getattr(fit_report, "ece", None),
                       "seconds": round(fit_s, 3)},
        "threshold": threshold,
        "threshold_selection": {"criterion": "zero must-retrieve->direct and zero wrong-label direct on calibration; then max direct label-correct, then routed, then highest threshold",
                                "feasible_candidates": len(feasible), "candidates": len(trials),
                                "chosen_probability": chosen_bar, "lower_neighbor": lower_neighbor,
                                "threshold_inside_open_interval": [lower_neighbor, chosen_bar]},
        "calibration": summary, "predictions": details, "trials": trials,
        "artifact": str(Path(args.artifact)),
    }
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"threshold": threshold, "calibration": summary,
                      "artifact": str(Path(args.artifact)), "report": str(Path(args.report))},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
