"""FastAPI service layer around the v2 MultiHop LangGraph (P0/P1 demo, not an eval run).

Endpoints:
  POST /api/ask                      start a question (review=false -> final answer)
  POST /api/ask/{thread_id}/resume   resolve a human_review interrupt
  GET  /health                       liveness + whether the runtime has been loaded

Checkpoints are stored in SQLite so an interrupted thread survives a process restart.
Importing this module does NOT load the embedding/reranker models or call the LLM.
"""
from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Request
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from .runtime import build_default_runtime
from .schemas import AskRequest, AskResponse, EvidenceItem, HealthResponse, ResumeRequest

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT_DB = ROOT / "out" / "rag_service_checkpoints.sqlite3"
LOGGER = logging.getLogger("rag_service")


def _thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _service_question(thread_id: str, question: str) -> dict:
    """Placeholder gold fields are only required by the graph record schema.

    The service does not have gold facts and does not return coverage metrics. The graph
    decisions depend only on the question, evidence, LLM judgments and queries.
    """
    return {
        "qid": thread_id,
        "query": question,
        "question_type": "service",
        "answer": "",
        "evidence_list": [],
    }


def create_app(
    runtime: Any | None = None,
    runtime_factory: Callable[[], Any] | None = None,
    checkpoint_db: str | Path | None = None,
    max_rounds: int | None = None,
):
    """Build the FastAPI app. Tests inject a fake runtime and a temp SQLite path."""
    from mh_agent_loop_v2_langgraph import build_graph, make_initial_state

    _factory = runtime_factory or build_default_runtime
    _db_path = Path(
        checkpoint_db
        if checkpoint_db is not None
        else os.environ.get("RAG_SERVICE_CHECKPOINT_DB", str(DEFAULT_CHECKPOINT_DB))
    )
    _max_rounds = max_rounds if max_rounds is not None else int(os.environ.get("RAG_SERVICE_MAX_ROUNDS", "2"))
    if _max_rounds < 0:
        raise ValueError("max_rounds must be >= 0")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        _db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(_db_path), check_same_thread=False)
        saver = SqliteSaver(conn)
        setup = getattr(saver, "setup", None)
        if callable(setup):
            setup()
        app.state.db_conn = conn
        app.state.saver = saver
        app.state.runtime = runtime
        app.state.runtime_lock = threading.Lock()
        app.state.graph_lock = threading.Lock()
        app.state.graph = _compile(runtime, saver) if runtime is not None else None
        try:
            yield
        finally:
            conn.close()

    app = FastAPI(
        title="rag-eval RAG service",
        version="0.1.0",
        description="Minimal FastAPI layer over the frozen MultiHop v2 LangGraph: retrieval, answer, trace, HITL resume.",
        lifespan=lifespan,
    )

    def _compile(rt: Any, saver: SqliteSaver):
        return build_graph(
            rt.ask, rt.search, rt.text_by_id, rt.sections,
            max_rounds=_max_rounds, checkpointer=saver,
        )

    def _ensure_graph(request: Request):
        state = request.app.state
        if state.graph is not None:
            return state.graph
        with state.runtime_lock:
            if state.graph is None:
                try:
                    rt = _factory()
                    graph = _compile(rt, state.saver)
                except Exception as exc:  # noqa: BLE001 - report missing model/key to caller
                    LOGGER.exception("could not load the RAG runtime")
                    raise HTTPException(
                        status_code=503,
                        detail=f"RAG runtime unavailable: {type(exc).__name__}: {exc}",
                    ) from exc
                state.runtime = rt
                state.graph = graph
        return state.graph

    def _snapshot_response(
        graph, config: dict, thread_id: str, question_fallback: str, started: float
    ) -> AskResponse:
        snap = graph.get_state(config)
        values = snap.values or {}
        evidence = [
            EvidenceItem(
                cid=str(e.get("cid", "")),
                title=str(e.get("title") or ""),
                text=str(e.get("text") or ""),
                round=int(e.get("round", 0) or 0),
            )
            for e in (values.get("ev") or [])
        ]
        trace = list(values.get("trace") or [])
        queries = list(values.get("queries") or [])
        usage = dict(values.get("usage") or {})
        question = str(values.get("question", question_fallback))
        base = dict(
            thread_id=thread_id,
            qid=str(values.get("qid", thread_id)),
            question=question,
            evidence=evidence,
            trace=trace,
            queries=queries,
            usage=usage,
        )
        if snap.interrupts:
            value = snap.interrupts[0].value
            review = value if isinstance(value, dict) else {"value": value}
            return AskResponse(
                status="needs_review", answer=None, stop_reason=None, review=review,
                elapsed_ms=int((time.perf_counter() - started) * 1000), **base,
            )
        record = values.get("record") or {}
        return AskResponse(
            status="completed",
            answer=str(record.get("answer", values.get("answer_text", ""))),
            stop_reason=record.get("stop_reason") or values.get("stop_reason"),
            review=None,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            **base,
        )

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        return HealthResponse(
            status="ok",
            service="rag-eval",
            runtime_loaded=getattr(request.app.state, "runtime", None) is not None,
            checkpointer="langgraph-checkpoint-sqlite",
            max_rounds=_max_rounds,
        )

    @app.post("/api/ask", response_model=AskResponse)
    def ask(payload: AskRequest, request: Request) -> AskResponse:
        started = time.perf_counter()
        state = request.app.state
        graph = _ensure_graph(request)
        thread_id = payload.thread_id or f"ask-{uuid.uuid4().hex[:20]}"
        config = _thread_config(thread_id)
        with state.graph_lock:
            prior = graph.get_state(config)
            if prior.values:
                raise HTTPException(409, f"thread_id already exists: {thread_id}")
            rt = state.runtime
            try:
                top_ids = rt.search(payload.question, 5)
                initial = make_initial_state(
                    _service_question(thread_id, payload.question),
                    top_ids, rt.text_by_id, rt.sections,
                    review_enabled=payload.review,
                )
                graph.invoke(initial, config)
            except HTTPException:
                raise
            except Exception as exc:  # noqa: BLE001 - boundary for HTTP error detail
                LOGGER.exception("ask failed for thread %s", thread_id)
                raise HTTPException(
                    status_code=502,
                    detail=f"ask failed: {type(exc).__name__}: {exc}",
                ) from exc
            return _snapshot_response(graph, config, thread_id, payload.question, started)

    @app.post("/api/ask/{thread_id}/resume", response_model=AskResponse)
    def resume(thread_id: str, payload: ResumeRequest, request: Request) -> AskResponse:
        started = time.perf_counter()
        state = request.app.state
        graph = _ensure_graph(request)
        config = _thread_config(thread_id)
        with state.graph_lock:
            snap = graph.get_state(config)
            if not snap.values:
                raise HTTPException(404, f"thread not found: {thread_id}")
            if not snap.interrupts:
                raise HTTPException(409, f"thread has no pending review: {thread_id}")
            decision: dict[str, Any] = {"action": payload.action}
            if payload.query is not None:
                decision["query"] = payload.query
            try:
                graph.invoke(Command(resume=decision), config)
            except HTTPException:
                raise
            except Exception as exc:  # noqa: BLE001
                LOGGER.exception("resume failed for thread %s", thread_id)
                raise HTTPException(
                    status_code=502,
                    detail=f"resume failed: {type(exc).__name__}: {exc}",
                ) from exc
            return _snapshot_response(graph, config, thread_id, "", started)

    return app


app = create_app()
