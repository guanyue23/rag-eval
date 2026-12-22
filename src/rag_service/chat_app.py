"""Independent FastAPI chat gateway (chat.v1): memory + gate + cross-collection research.

This app is separate from the existing MultiHop /api/ask app. It uses its own
SQLite file and port (default 8001). It does not migrate or alter old threads.
The retrieval runtime is loaded only when a node actually needs a model.
"""
from __future__ import annotations

import logging
import os
import sqlite3
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, Path as FPath, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from langgraph.checkpoint.sqlite import SqliteSaver

from rag_service.chat_agent import (
    ChatMeter, ChatUpstreamError, DEFAULT_MAX_COST_CNY, DEFAULT_MAX_HISTORY_CHARS,
    DEFAULT_MAX_HISTORY_TURNS, DEFAULT_MAX_ROUNDS, build_chat_graph,
)
from rag_service.chat_gate import RetrieveOnlyGate
from rag_service.chat_schemas import (
    ChatErrorResponse, ChatRequest, ChatResponse, ErrorInfo, ID_PATTERN, zero_usage,
)
from rag_service.cross_budget import BudgetExceeded, CostBudget

LOGGER = logging.getLogger("rag_service.chat_app")
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT_DB = ROOT / "out" / "chat_checkpoints.sqlite3"
CHAT_UI_PATH = Path(__file__).resolve().parent / "static" / "chat_ui.html"


class ChatHttpError(Exception):
    def __init__(self, status_code: int, code: str, message: str, *,
                 thread_id: str | None = None, turn_id: str | None = None,
                 retryable: bool = False, usage: dict | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = str(message)
        self.thread_id = thread_id
        self.turn_id = turn_id
        self.retryable = retryable
        self.usage = usage if usage is not None else zero_usage().model_dump(mode="json")


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def _env_float(name: str, default: str) -> float:
    return float(os.environ.get(name, default))


def create_chat_app(
    runtime: Any | None = None,
    runtime_factory: Callable[[], Any] | None = None,
    gate: Any | None = None,
    checkpoint_db: str | Path | None = None,
    max_rounds: int | None = None,
    max_cost_cny: float | str | None = None,
    max_history_turns: int | None = None,
    max_history_chars: int | None = None,
):
    """Build the independent chat app. Tests can inject fake runtime/gate/SQLite."""
    if runtime_factory is None:
        if runtime is None:
            from rag_service.cross_retrieval import build_default_runtime
            runtime_factory = build_default_runtime
    _factory = runtime_factory
    _db_path = Path(checkpoint_db if checkpoint_db is not None else
                    os.environ.get("RAG_CHAT_CHECKPOINT_DB", str(DEFAULT_CHECKPOINT_DB)))
    _max_rounds = int(max_rounds if max_rounds is not None else
                      _env_int("RAG_CHAT_MAX_ROUNDS", DEFAULT_MAX_ROUNDS))
    _max_history_turns = int(max_history_turns if max_history_turns is not None else
                             _env_int("RAG_CHAT_HISTORY_MAX_TURNS", DEFAULT_MAX_HISTORY_TURNS))
    _max_history_chars = int(max_history_chars if max_history_chars is not None else
                             _env_int("RAG_CHAT_HISTORY_MAX_CHARS", DEFAULT_MAX_HISTORY_CHARS))
    _max_cost = str(max_cost_cny if max_cost_cny is not None else
                    os.environ.get("RAG_CHAT_MAX_COST_CNY", DEFAULT_MAX_COST_CNY))
    if _max_rounds < 1:
        raise ValueError("max_rounds must be >= 1")
    if _max_history_turns < 0 or _max_history_chars < 0:
        raise ValueError("history limits must be >= 0")
    if CostBudget(_max_cost).limit <= 0:
        raise ValueError("max_cost_cny must be positive")
    _gate = gate if gate is not None else RetrieveOnlyGate()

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
        app.state.thread_locks = {}
        app.state.thread_locks_guard = threading.Lock()
        app.state.graph = build_chat_graph(
            _gate, max_rounds=_max_rounds, max_history_turns=_max_history_turns,
            max_history_chars=_max_history_chars, checkpointer=saver)
        try:
            yield
        finally:
            conn.close()

    app = FastAPI(
        title="rag-eval chat gateway", version="0.1.0",
        description="chat.v1: thread memory + retrieval gate over the existing cross-collection research graph.",
        lifespan=lifespan,
    )

    def _error_response(status_code: int, code: str, message: str, *,
                        thread_id: str | None = None, turn_id: str | None = None,
                        retryable: bool = False, usage: dict | None = None) -> JSONResponse:
        body = ChatErrorResponse(
            thread_id=thread_id, turn_id=turn_id,
            error=ErrorInfo(code=code, message=message, retryable=retryable),
            usage=usage if usage is not None else zero_usage(),
        )
        return JSONResponse(status_code=status_code, content=body.model_dump(mode="json"))

    @app.exception_handler(ChatHttpError)
    async def _chat_http_error(request: Request, exc: ChatHttpError):
        return _error_response(exc.status_code, exc.code, exc.message,
                               thread_id=exc.thread_id, turn_id=exc.turn_id,
                               retryable=exc.retryable, usage=exc.usage)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        body = exc.body if isinstance(exc.body, dict) else {}
        thread_id = body.get("thread_id") if isinstance(body.get("thread_id"), str) else None
        turn_id = body.get("turn_id") if isinstance(body.get("turn_id"), str) else None
        if thread_id is None and isinstance(request.path_params.get("thread_id"), str):
            thread_id = request.path_params["thread_id"]
        errors = exc.errors()
        first = errors[0] if errors else {}
        loc = ".".join(str(x) for x in first.get("loc", []) if x != "body")
        msg = (loc + ": " if loc else "") + str(first.get("msg", "invalid request"))
        return _error_response(422, "invalid_request", msg[:1000], thread_id=thread_id, turn_id=turn_id)

    def _thread_lock(state: Any, thread_id: str):
        with state.thread_locks_guard:
            lock = state.thread_locks.get(thread_id)
            if lock is None:
                lock = threading.Lock()
                state.thread_locks[thread_id] = lock
            return lock

    def _ensure_runtime(state: Any, thread_id: str, turn_id: str):
        if state.runtime is not None:
            return state.runtime
        with state.runtime_lock:
            if state.runtime is None:
                try:
                    if _factory is None:
                        raise RuntimeError("no runtime configured")
                    state.runtime = _factory()
                except Exception as exc:  # noqa: BLE001 - report loading failure to caller
                    LOGGER.exception("could not load chat runtime")
                    raise ChatHttpError(503, "runtime_unavailable",
                                        f"chat runtime unavailable: {type(exc).__name__}: {exc}",
                                        thread_id=thread_id, turn_id=turn_id) from exc
        return state.runtime

    def _thread_config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    @app.get("/", include_in_schema=False)
    @app.get("/chat", include_in_schema=False)
    def chat_ui():
        """Local manual-test page. It calls only the same-origin /api/chat routes."""
        if not CHAT_UI_PATH.is_file():
            raise ChatHttpError(404, "ui_not_found", "chat_ui.html is missing")
        return FileResponse(CHAT_UI_PATH, media_type="text/html; charset=utf-8",
                            headers={"Cache-Control": "no-store"})

    @app.get("/health")
    def health(request: Request):
        st = request.app.state
        mode = str(getattr(_gate, "mode", "custom"))
        router = getattr(_gate, "router", None)
        return {
            "status": "ok", "service": "rag-eval-chat", "schema_version": "chat.v1",
            "runtime_loaded": st.runtime is not None,
            "checkpointer": "langgraph-checkpoint-sqlite",
            "max_rounds": _max_rounds, "gate_mode": mode,
            "direct_enabled": bool(getattr(router, "calibrated", False)) if router is not None else False,
            "history_max_turns": _max_history_turns, "history_max_chars": _max_history_chars,
            "max_cost_cny": _max_cost,
        }

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(payload: ChatRequest, request: Request):
        st = request.app.state
        explicit_thread = payload.thread_id is not None
        thread_id = payload.thread_id or ("chat-" + uuid.uuid4().hex[:20])
        turn_id = payload.turn_id or ("t" + uuid.uuid4().hex[:20])
        tlock = _thread_lock(st, thread_id)
        if not tlock.acquire(blocking=False):
            raise ChatHttpError(409, "thread_busy", "this thread already has a turn in progress; retry later",
                                thread_id=thread_id, turn_id=turn_id, retryable=True)
        try:
            with st.graph_lock:
                graph = st.graph
                prior = graph.get_state(_thread_config(thread_id)).values or {}
                prior_turns = list(prior.get("turns") or [])
                for old in prior_turns:
                    if str(old.get("turn_id") or "") != turn_id:
                        continue
                    if str(old.get("message") or "") == payload.message:
                        return ChatResponse.model_validate(old.get("response"))
                    raise ChatHttpError(409, "turn_id_conflict",
                                        "this turn_id already exists in the thread with a different message",
                                        thread_id=thread_id, turn_id=turn_id)
                if explicit_thread and not prior:
                    raise ChatHttpError(404, "thread_not_found",
                                        "thread_id does not exist; omit thread_id to start a new thread",
                                        thread_id=thread_id, turn_id=turn_id)
                budget = CostBudget(_max_cost)
                meter = ChatMeter(None, budget, runtime_loader=lambda: _ensure_runtime(st, thread_id, turn_id))
                config = {"configurable": {"thread_id": thread_id, "chat_meter": meter}}
                inp = {"current": {"thread_id": thread_id, "turn_id": turn_id,
                                   "message": payload.message}}
                try:
                    out = graph.invoke(inp, config)
                except ChatHttpError as exc:
                    exc.usage = meter.usage_payload()
                    raise
                except BudgetExceeded as exc:
                    raise ChatHttpError(429, "budget_exhausted", str(exc),
                                        thread_id=thread_id, turn_id=turn_id,
                                        usage=meter.usage_payload()) from exc
                except ChatUpstreamError as exc:
                    raise ChatHttpError(502, "upstream_error", str(exc)[:800],
                                        thread_id=thread_id, turn_id=turn_id,
                                        usage=meter.usage_payload()) from exc
                except Exception as exc:  # noqa: BLE001 - API returns structured error
                    LOGGER.exception("chat turn failed unexpectedly")
                    raise ChatHttpError(502, "upstream_error",
                                        f"chat turn failed: {type(exc).__name__}: {exc}"[:800],
                                        thread_id=thread_id, turn_id=turn_id,
                                        usage=meter.usage_payload()) from exc
                return ChatResponse.model_validate(out.get("response"))
        finally:
            tlock.release()

    @app.get("/api/chat/{thread_id}")
    def read_thread(thread_id: str = FPath(..., pattern=ID_PATTERN), request: Request = None):
        st = request.app.state
        with st.graph_lock:
            values = st.graph.get_state(_thread_config(thread_id)).values or {}
        if not values:
            raise ChatHttpError(404, "thread_not_found", "thread not found", thread_id=thread_id)
        return {"schema_version": "chat.v1", "thread_id": thread_id,
                "turns": [old.get("response") for old in (values.get("turns") or [])]}

    return app


app = create_chat_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("RAG_CHAT_PORT", "8001")))
