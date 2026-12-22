"""Pydantic request/response schemas for the FastAPI service layer."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AskRequest(BaseModel):
    """Start one question. `review=true` enables the interrupt-based evidence review."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = Field(
        default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$",
        description="Optional caller-supplied id. Omit to get a generated thread id.",
    )
    review: bool = Field(
        default=False,
        description="If true, pause after each gap_check and wait for /resume.",
    )

    @field_validator("question")
    @classmethod
    def _question_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class ResumeRequest(BaseModel):
    """Resume one interrupted human_review node."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["continue", "edit_query", "stop"]
    query: str | None = Field(default=None, max_length=2000)

    @model_validator(mode="after")
    def _check_query_for_action(self) -> "ResumeRequest":
        if self.action == "edit_query":
            if not (self.query and self.query.strip()):
                raise ValueError("edit_query requires a non-empty query")
            self.query = self.query.strip()
        elif self.query is not None:
            raise ValueError("query is only allowed with action=edit_query")
        return self


class EvidenceItem(BaseModel):
    """One evidence chunk passed to the answer model."""

    cid: str
    title: str = ""
    text: str
    round: int = 0


class AskResponse(BaseModel):
    """Either a final answer or the review payload needed to resume."""

    status: Literal["completed", "needs_review"]
    thread_id: str
    qid: str
    question: str
    answer: str | None = None
    stop_reason: str | None = None
    evidence: list[EvidenceItem] = Field(default_factory=list)
    trace: list[dict[str, Any]] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)
    usage: dict[str, Any] = Field(default_factory=dict)
    review: dict[str, Any] | None = None
    elapsed_ms: int = 0


class HealthResponse(BaseModel):
    status: str
    service: str
    runtime_loaded: bool
    checkpointer: str
    max_rounds: int
