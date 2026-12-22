"""End-to-end stdio handshake test for the MCP server (no LLM API, no model load).

Run with the minimind Python (it has torch/jieba; rag_service adds the project .venv
to sys.path for mcp). The real child process is spawned via the MCP 2.3 client.
Only initialize + list_tools are called, so the lazy runtime is never constructed.
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
import rag_service  # noqa: E402,F401  (adds the project .venv paths for mcp)

from mcp import ClientSession  # noqa: E402
from mcp.client.stdio import StdioServerParameters, stdio_client  # noqa: E402


async def run() -> None:
    env = os.environ.copy()
    src = str(ROOT / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "rag_service.mcp_server"],
        cwd=str(ROOT),
        env=env,
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await asyncio.wait_for(session.initialize(), 30)
            listed = await asyncio.wait_for(session.list_tools(), 30)
            by_name = {t.name: t for t in listed.tools}
            assert set(by_name) == {"search_kb", "get_evidence"}, sorted(by_name)
            query_props = by_name["search_kb"].input_schema.get("properties", {})
            assert "query" in query_props and "top_k" in query_props
            assert "cid" in by_name["get_evidence"].input_schema.get("properties", {})
            print("MCP server:", init.server_info.name)
            print("PASS MCP stdio: initialize + list_tools ->", sorted(by_name))


if __name__ == "__main__":
    asyncio.run(run())
    print("MCP STDIO SMOKE PASSED (no LLM API)")
