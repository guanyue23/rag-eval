"""OpenAI-style function-calling schemas and a deterministic local tool dispatcher.

The schemas can be passed as the `tools=` argument to a chat-completions call.
`dispatch_tool_call` executes one model-requested call against the same MultiHop
index used by the service (search_kb -> previews; get_evidence -> full chunk).
It makes no LLM call itself.
"""
from __future__ import annotations

import json
from typing import Any

SEARCH_KB_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_kb",
        "description": "Search the multi-hop knowledge corpus. Returns ranked child-chunk previews with cid, title, preview and chars.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language search query."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5,
                           "description": "Number of chunks to return (1-10, default 5)."},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}

GET_EVIDENCE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_evidence",
        "description": "Fetch the full text of one chunk by its cid (as returned by search_kb).",
        "parameters": {
            "type": "object",
            "properties": {
                "cid": {"type": "string", "description": "Chunk id from search_kb."},
            },
            "required": ["cid"],
            "additionalProperties": False,
        },
    },
}

FUNCTION_TOOLS: list[dict[str, Any]] = [SEARCH_KB_TOOL, GET_EVIDENCE_TOOL]


def get_function_tool_schemas() -> list[dict[str, Any]]:
    """Return a fresh copy so a caller cannot mutate the shared constants."""
    return [json.loads(json.dumps(tool)) for tool in FUNCTION_TOOLS]


class RagTools:
    """Sync wrappers around a runtime: search_kb returns previews, get_evidence full text."""

    PREVIEW_CHARS = 500

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime

    def search_kb(self, query: str, top_k: int = 5) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ValueError("top_k must be an integer in 1..10")
        if not 1 <= top_k <= 10:
            raise ValueError("top_k must be in 1..10")
        q = query.strip()
        ids = self.runtime.search(q, top_n=top_k)
        hits = []
        for rank, cid in enumerate(ids, start=1):
            c = str(cid)
            text = str(self.runtime.text_by_id.get(c, ""))
            hits.append({
                "rank": rank,
                "cid": c,
                "title": str(self.runtime.sections.get(c, "")),
                "chars": len(text),
                "preview": text[:self.PREVIEW_CHARS],
            })
        return {"query": q, "top_k": top_k, "hits": hits}

    def get_evidence(self, cid: str) -> dict[str, Any]:
        if not isinstance(cid, str) or not cid.strip():
            raise ValueError("cid must be a non-empty string")
        c = cid.strip()
        if c not in self.runtime.text_by_id:
            return {"found": False, "cid": c, "error": "not_found"}
        text = str(self.runtime.text_by_id[c])
        return {"found": True, "cid": c, "title": str(self.runtime.sections.get(c, "")),
                "chars": len(text), "text": text}


def dispatch_tool_call(name: str, arguments: str | dict[str, Any] | None, toolset: RagTools) -> str:
    """Execute one function call and return JSON text for a `role=tool` message.

    Raises ValueError on an unknown tool or malformed arguments; the caller can catch it
    and send an error result to the model if desired.
    """
    if name == "search_kb":
        allowed = {"query", "top_k"}
    elif name == "get_evidence":
        allowed = {"cid"}
    else:
        raise ValueError(f"unknown tool: {name!r}")
    if isinstance(arguments, str):
        data = json.loads(arguments) if arguments.strip() else {}
    elif arguments is None:
        data = {}
    elif isinstance(arguments, dict):
        data = arguments
    else:
        raise ValueError("arguments must be a JSON string or object")
    if not isinstance(data, dict):
        raise ValueError("tool arguments must be a JSON object")
    unexpected = set(data) - allowed
    if unexpected:
        raise ValueError(f"unexpected arguments for {name}: {sorted(unexpected)}")
    if name == "search_kb":
        result = toolset.search_kb(**data)
    else:
        result = toolset.get_evidence(**data)
    return json.dumps(result, ensure_ascii=False)
