"""Mock-only checks for the MCP stdio-facing server object. No model, no LLM API."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for p in (str(SRC), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from test_rag_service_mock import FakeRuntime, GAP_DONE, TEXTS  # noqa: E402
from rag_service.mcp_server import create_mcp_server  # noqa: E402


def _payload(result) -> dict:
    assert result.is_error is False, result
    block = result.content[0]
    assert block.type == "text"
    return json.loads(block.text)


async def run() -> None:
    made: list[FakeRuntime] = []

    def factory():
        rt = FakeRuntime([GAP_DONE])
        made.append(rt)
        return rt

    server = create_mcp_server(runtime_factory=factory)
    # Creating the server or listing tools must not construct the real runtime.
    assert made == []
    tools = await server.list_tools()
    assert made == []
    names = [t.name for t in tools]
    assert names == ["search_kb", "get_evidence"], names
    by_name = {t.name: t for t in tools}
    search_schema = by_name["search_kb"].input_schema
    assert {"query", "top_k"} <= set(search_schema["properties"])
    assert "query" in search_schema["required"]
    assert "cid" in by_name["get_evidence"].input_schema["properties"]
    assert (by_name["search_kb"].description or "").startswith("Search the multi-hop knowledge corpus")

    result = await server.call_tool("search_kb", {"query": "alpha", "top_k": 2})
    assert made and len(made) == 1  # runtime is built lazily on the first tool call
    body = _payload(result)
    assert body["top_k"] == 2 and len(body["hits"]) == 2
    assert body["hits"][0]["cid"] == "c1" and body["hits"][0]["preview"] == TEXTS["c1"]
    assert made[0].search_calls == [("alpha", 2)]

    body = _payload(await server.call_tool("get_evidence", {"cid": "c3"}))
    assert body["found"] is True and body["text"] == TEXTS["c3"]
    body = _payload(await server.call_tool("get_evidence", {"cid": "no-such"}))
    assert body["found"] is False and body["error"] == "not_found"
    # The same lazy runtime instance serves subsequent calls.
    assert len(made) == 1 and len(made[0].search_calls) == 1
    print("PASS MCP: list_tools schema, lazy runtime, search_kb and get_evidence calls")


if __name__ == "__main__":
    asyncio.run(run())
    print("ALL RAG SERVICE MCP MOCK TESTS PASSED")