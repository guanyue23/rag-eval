"""Pydantic contracts for the chat gateway (chat.v1).

No imports here load models, touch SQLite, or call an LLM API.
The gateway adds user-facing memory and a fail-safe front door; the original
cross-collection research record is embedded unchanged in ChatResponse.research.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "chat.v1"
ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str
    thread_id: str | None = Field(default=None, pattern=ID_PATTERN)
    turn_id: str | None = Field(default=None, pattern=ID_PATTERN)

    @field_validator("message", mode="before")
    @classmethod
    def _trim_message(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip()
            if not (1 <= len(value) <= 4000):
                raise ValueError("message must contain 1..4000 characters after trimming")
        return value


class TokenUsage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    calls: int = Field(default=0, ge=0)


class TotalUsage(TokenUsage):
    # Budget-price estimate (six decimals), NOT an invoice.
    estimated_cny: str = "0.000000"


class ChatUsage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resolver: TokenUsage
    research: TokenUsage | None = None
    total: TotalUsage


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cid: str
    title: str
    section: str


class Resolution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["passthrough", "resolved", "clarify"]
    used_turn_ids: list[str] = Field(default_factory=list)


class GateDecision(BaseModel):
    """The only routes a retrieval gate may emit. Clarify belongs to resolver."""
    model_config = ConfigDict(extra="forbid")

    route: Literal["retrieve", "direct"]
    label: str
    confidence: float | None = None
    threshold: float | None = None
    fallback: bool = True


class GateObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    route: Literal["retrieve", "direct"]
    label: str
    confidence: float | None = None
    threshold: float | None = None
    fallback: bool


class ChatFrontdoor(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resolution: Resolution
    gate: GateObservation | None = None


class ChatResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["chat.v1"] = SCHEMA_VERSION
    thread_id: str
    turn_id: str
    status: Literal["completed", "needs_clarification"]
    route: Literal["retrieve", "direct", "clarify"]
    question: str
    resolved_question: str | None = None
    answer: str | None = None
    clarification: str | None = None
    abstain: bool = False
    citations: list[Citation] = Field(default_factory=list)
    research: dict[str, Any] | None = None
    frontdoor: ChatFrontdoor
    usage: ChatUsage
    elapsed_ms: int = Field(ge=0)

    @model_validator(mode="after")
    def _check_route_shape(self):
        if self.route == "clarify":
            if self.status != "needs_clarification":
                raise ValueError("clarify must have needs_clarification status")
            if not self.clarification or self.resolved_question is not None or self.answer is not None:
                raise ValueError("clarify must have clarification and no answer/resolved_question")
            if self.research is not None or self.abstain or self.citations:
                raise ValueError("clarify must not contain retrieval results")
            if self.frontdoor.gate is not None:
                raise ValueError("gate must not run after a clarifying resolver")
        elif self.route == "direct":
            if self.status != "completed" or not self.answer or self.clarification is not None:
                raise ValueError("direct must have a completed template answer")
            if self.research is not None or self.abstain or self.citations:
                raise ValueError("direct must not contain retrieval results")
            if not self.resolved_question or self.frontdoor.gate is None:
                raise ValueError("direct requires a resolved question and gate observation")
        else:
            if self.status != "completed" or self.research is None or self.clarification is not None:
                raise ValueError("retrieve must contain a research record and no clarification")
            if not self.resolved_question or self.frontdoor.gate is None:
                raise ValueError("retrieve requires a resolved question and gate observation")
        return self


class ErrorInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    message: str
    retryable: bool = False


class ChatErrorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["chat.v1"] = SCHEMA_VERSION
    thread_id: str | None = None
    turn_id: str | None = None
    error: ErrorInfo
    usage: ChatUsage


def zero_usage() -> ChatUsage:
    return ChatUsage(
        resolver=TokenUsage(), research=None,
        total=TotalUsage(estimated_cny="0.000000"),
    )
