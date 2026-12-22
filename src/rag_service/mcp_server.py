"""MCP stdio server for the two read-only RAG tools.

It exposes the same Function Calling schemas as `rag_service.tools`:
  - search_kb(query, top_k=5) -> ranked chunk previews
  - get_evidence(cid)         -> full chunk text

Run from the repository root with the minimind Python (it has torch/jieba; rag_service adds the project .venv for mcp==2.3.0):
    $env:PYTHONPATH="src"; & 'D:\anaconda\envs\minimind\python.exe' -m rag_service.mcp_server

No model is loaded and no LLM API is called at import or server-start time. The real
MultiHop runtime is created lazily on the first tool request.
"""
from __future__ import annotations

import threading
from typing import Any, Callable

from .runtime import build_default_runtime
from .tools import FUNCTION_TOOLS, RagTools, dispatch_tool_call

_TOOL_BY_NAME = {t["function"]["name"]: t["function"] for t in FUNCTION_TOOLS}


def create_mcp_server(
    runtime: Any | None = None,
    *,
    runtime_factory: Callable[[], Any] | None = None,
):
    """Create an MCP server for the two read-only RAG tools.

    `runtime` is injectable for mock tests. With neither argument, a production
    MultiHopRuntime is built on the first tool call, not at construction time.
    """
    try:
        from mcp.server.mcpserver import MCPServer
    except ImportError as exc:  # mcp 2.x; the 1.x FastMCP path is intentionally not pinned here
        raise RuntimeError(
            "MCP support requires mcp==2.3.0; install requirements-service.txt"
        ) from exc

    server = MCPServer(
        name="rag-eval-tools",
        instructions=(
            "Read-only tools over the MultiHop-RAG chunk index. "
            "Call search_kb to find chunk ids and previews, then get_evidence for the full text of a chunk."
        ),
    )
    holder: dict[str, Any] = {"tools": RagTools(runtime) if runtime is not None else None}
    lock = threading.Lock()

    def get_tools() -> RagTools:
        if holder["tools"] is None:
            with lock:
                if holder["tools"] is None:
                    try:
                        rt = (runtime_factory or build_default_runtime)()
                    except Exception as exc:
                        raise RuntimeError(f"RAG runtime unavailable: {exc}") from exc
                    holder["tools"] = RagTools(rt)
        return holder["tools"]

    def search_kb(query: str, top_k: int = 5) -> str:
        """Search the MultiHop-RAG chunk index; return ranked chunk ids with previews."""
        return dispatch_tool_call(
            "search_kb", {"query": query, "top_k": top_k}, get_tools()
        )

    def get_evidence(cid: str) -> str:
        """Fetch the full text of a chunk id returned by search_kb."""
        return dispatch_tool_call("get_evidence", {"cid": cid}, get_tools())

    for func, name in ((search_kb, "search_kb"), (get_evidence, "get_evidence")):
        server.add_tool(
            func,
            name=name,
            description=_TOOL_BY_NAME[name]["description"],
            structured_output=False,
        )
    return server


def main() -> None:
    create_mcp_server().run(transport="stdio")


if __name__ == "__main__":
    main()