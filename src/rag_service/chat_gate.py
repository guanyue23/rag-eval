"""Fail-safe front-door gate for the chat gateway.

The gate only answers ONE question: may this turn be handled by a fixed
small-talk template instead of retrieval? It never answers a factual question,
never cites sources, never selects a collection and never emits clarify.

Default = retrieve only. Direct is allowed only for the six whitelisted labels
below and only when a calibrated local router returns a high-confidence choice.
If semantic-router is not installed/calibrated, no direct path is enabled.

This module does not import semantic_router at module import time.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable

from rag_service.chat_schemas import GateDecision

DIRECT_LABELS = frozenset({"greeting", "thanks", "goodbye", "identity", "capabilities", "recap"})

_TEMPLATES = {
    "greeting": "你好，可以问我三份资料里的问题。",
    "thanks": "不客气。",
    "goodbye": "再见，有新问题再来问我。",
    "identity": "我是这个本地资料库的检索助手，只依据资料回答问题。",
    "capabilities": "我可以检索《深度学习入门》、异构技术资料和 MultiHop-新闻资料，并用引用回答你的问题。",
}


def retrieve_decision(label: str = "retrieve", *, fallback: bool = True,
                      confidence: float | None = None,
                      threshold: float | None = None) -> GateDecision:
    return GateDecision(route="retrieve", label=label, confidence=confidence,
                        threshold=threshold, fallback=fallback)


class RetrieveOnlyGate:
    """Default fail-safe gate: direct is disabled until a calibrated gate is wired."""
    mode = "retrieve_only"

    def decide(self, question: str) -> GateDecision:
        return retrieve_decision("gate_disabled", fallback=True)


def direct_answer(label: str, turns: list[dict] | None = None) -> str | None:
    """Return a no-LLM template for a whitelisted small-talk label, else None.

    recap is a state fact (previous USER message), not a model-generated answer.
    """
    if label not in DIRECT_LABELS:
        return None
    if label == "recap":
        for turn in reversed(list(turns or [])):
            response = turn.get("response")
            q = turn.get("question") or (
                response.get("question") if isinstance(response, dict) else None
            ) or turn.get("message")
            if q:
                return f"你上一条消息是：{q}"
        return "你还没有问过资料问题。"
    return _TEMPLATES.get(label)


class SemanticRouterGate:
    """Adapter for semantic-router 1.4 IndexedRouter (optional dependency).

    Contract of router(query, limit=1, threshold=threshold, return_utterances=False):
    a RouteChoice with name (None on miss), confidence and calibrated fields.
    Never enables direct for an uncalibrated router or when no threshold exists.
    """
    mode = "semantic_router"

    def __init__(self, router: Any, *, threshold: float | None = None,
                 allowed_labels: Iterable[str] | None = None) -> None:
        self.router = router
        self.threshold = threshold if threshold is not None else getattr(router, "confidence_threshold", None)
        self.allowed_labels = frozenset(allowed_labels or DIRECT_LABELS)

    def decide(self, question: str) -> GateDecision:
        if not bool(getattr(self.router, "calibrated", False)):
            return retrieve_decision("gate_not_calibrated", fallback=True)
        if self.threshold is None:
            return retrieve_decision("gate_no_threshold", fallback=True)
        try:
            choice = self.router(question, limit=1, threshold=self.threshold)
        except Exception:
            return retrieve_decision("gate_error", fallback=True)
        name = getattr(choice, "name", None)
        conf = getattr(choice, "confidence", None)
        conf = None if conf is None else float(conf)
        calibrated = bool(getattr(choice, "calibrated", False))
        if name in self.allowed_labels and calibrated and conf is not None and conf >= self.threshold:
            return GateDecision(route="direct", label=str(name), confidence=conf,
                                threshold=float(self.threshold), fallback=False)
        if not calibrated:
            return retrieve_decision("gate_not_calibrated", fallback=True,
                                     confidence=conf, threshold=float(self.threshold))
        if name is None:
            return retrieve_decision("no_route", fallback=True,
                                     confidence=conf, threshold=float(self.threshold))
        if name not in self.allowed_labels:
            # A known, calibrated non-whitelisted route is a normal retrieve decision.
            return retrieve_decision(str(name), fallback=False,
                                     confidence=conf, threshold=float(self.threshold))
        # Whitelisted label did not clear the bar -> fail safe.
        return retrieve_decision(str(name), fallback=True,
                                 confidence=conf, threshold=float(self.threshold))


def build_semantic_router_gate(encoder: Any, routes: list[dict], *,
                               threshold: float, top_k: int = 5) -> SemanticRouterGate:
    """Optional convenience builder; imports semantic-router lazily.

    Each route dict: {"name": one of DIRECT_LABELS, "utterances": [str,...]}.
    The caller must fit/calibrate the returned gate.router (or load a saved
    calibrated router) before direct can ever fire. This helper does not download
    models or call an LLM.
    """
    from semantic_router import IndexedRouter, Route  # optional dependency

    rs = [Route(name=str(r["name"]), utterances=list(r.get("utterances") or []),
                description=r.get("description"), metadata=r.get("metadata") or {})
          for r in routes]
    router = IndexedRouter(encoder=encoder, routes=rs, top_k=top_k,
                           confidence_threshold=threshold)
    return SemanticRouterGate(router, threshold=threshold)


def load_calibrated_gate(artifact_path: str | Path, encoder: Any) -> SemanticRouterGate:
    """Rebuild a frozen calibrated gate from the JSON written by the local
    calibration script.  This only loads fitted parameters; it never fits on the
    query and never calls an LLM.  The threshold is frozen before holdout.
    """
    from semantic_router.calibration import Calibrator  # optional dependency

    payload = json.loads(Path(artifact_path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != "chat_gate_calibrated.v1":
        raise ValueError("unsupported chat gate artifact schema")
    threshold = float(payload["threshold"])
    gate = build_semantic_router_gate(
        encoder, payload["routes"], threshold=threshold,
        top_k=int(payload.get("top_k", 5)),
    )
    gate.router.calibrator = Calibrator.from_dict(payload["calibrator"])
    gate.router.confidence_threshold = threshold
    if not bool(getattr(gate.router, "calibrated", False)):
        raise ValueError("loaded router is not calibrated")
    return gate
