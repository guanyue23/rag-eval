# 040 · P0/P1 工程化：FastAPI 服务层 + SQLite checkpointer/HITL + MCP / Function Calling

日期：2026-12-20 晚。用户批准（m00700）的是加 P0/P1 工程栈，**没有批准新的 LLM API 调用或评测**。本轮只写代码 + 本地 mock/健康检查，不加载真实模型、不调用 LLM API，**花费 ¥0**，不产生新实验数字。

## 结论
- P0：FastAPI 包住已有 MultiHop v2 LangGraph，提供 `/health`、`/api/ask`、`/api/ask/{thread_id}/resume`；请求/响应用 Pydantic schema，返回 answer / evidence / trace / queries / usage。
- P1：`build_graph(..., checkpointer=saver)` + `review_enabled=True` 在 gap_check 后 `interrupt()`；SQLite checkpointer 让 `needs_review` 跨进程重启后仍能用同一 `thread_id` resume。三条人工动作：continue / edit_query / stop。
- P1：两个只读工具 `search_kb`、`get_evidence` 同一套实现同时暴露为 OpenAI Function Calling schema 与 MCP stdio server。
- P0：补了 Dockerfile / docker-compose.yml / requirements-service.txt；**本机没有 docker CLI，未 build、未起容器**，只做了 YAML 与构建输入静态检查。
- 本地验证全过：服务 mock 4 组、MCP in-memory mock 1 组、MCP 真 stdio handshake、旧 LangGraph 10 个 mock 回归、默认 app `/health` TestClient 和真实 uvicorn 冒烟。真实 `/api/ask` 会加载 bge-m3 + reranker 并调 DeepSeek，**没有调**。

## 新增 / 修改的文件（项目根 D:/daima/python project/rag-eval）
- `src/mh_agent_loop_v2_langgraph.py`：`build_graph(ask, search, text_by_id, sections, max_rounds=2, checkpointer=None)`；`make_initial_state(..., review_enabled=False)`。加 human_review 节点与 interrupt。修 gap_check 的 `done=True` 分支清空 `pending_query`：否则上一轮 edit_query 的建议会在下一轮 review payload 中残留。默认 review=False 时控制流不变。
- `src/rag_service/schemas.py`：AskRequest / ResumeRequest / EvidenceItem / AskResponse / HealthResponse。
- `src/rag_service/app.py`：`create_app(runtime=None, runtime_factory=None, checkpoint_db=None, max_rounds=None)`，模块级 `app=create_app()`。lifespan 建 `SqliteSaver(sqlite3.connect(..., check_same_thread=False))` 并 setup()；runtime 和 graph 懒加载；`runtime_lock` 与 `graph_lock` 串行化共享状态。
- `src/rag_service/runtime.py`：`MultiHopRuntime` 复用冻结的 v2 配置（bge-m3 + BM25 hybrid RRF → top20 rerank → top5；同一个 chat 封装）；导入时不加载模型。
- `src/rag_service/tools.py`：`RagTools`、`FUNCTION_TOOLS`、`get_function_tool_schemas()`、`dispatch_tool_call(name, arguments, toolset)`；`search_kb(query, top_k=5)` 返回 rank/cid/title/chars/preview 的 JSON 字符串（预览 500 字）；`get_evidence(cid)` 返回 found/cid/title/chars/text。校验 query 非空、top_k 是 1..10 的整数（拒 bool）、未知字段/未知工具报错。
- `src/rag_service/mcp_server.py`：`create_mcp_server(runtime=None, *, runtime_factory=None)`；MCPServer 名 `rag-eval-tools`，工具名 `search_kb` / `get_evidence`，同 FUNCTION_TOOLS 的 description；runtime 在第一次真正调工具时才建，之前 list_tools 不加载任何东西。入口 `python -m rag_service.mcp_server`（用带 torch/jieba 的主环境 Python，PYTHONPATH=src）。
- `src/rag_service/__init__.py`：给主环境 Python 追加项目 `.venv/Lib/site-packages` 以便 import langgraph；还镜像 pywin32.pth 的 win32/win32\lib/Pythonwin 路径并 import pywin32_bootstrap，MCP 的 Windows stdio 才找得到 pywintypes。
- `tools/test_rag_service_mock.py`、`tools/test_rag_service_mcp_mock.py`、`tools/test_rag_service_mcp_stdio_smoke.py`：新增测试（都用注入 FakeRuntime 或只做 handshake，无 LLM）。
- 根目录 `Dockerfile`、`docker-compose.yml`、`.dockerignore`、`requirements-service.txt`。

## HTTP 接口
- `GET /health` → `{"status":"ok","service":"rag-eval","runtime_loaded":false,"checkpointer":"langgraph-checkpoint-sqlite","max_rounds":2}`。不会触发 runtime 加载。
- `POST /api/ask` body：`{"question": "...", "thread_id": "可选", "review": false}`。question 1..4000 字 strip 后非空；thread_id 1..64，仅 `[A-Za-z0-9_-]`；review 默认 false；schema 禁止额外字段。
  - `review=false`：同步跑完图，200 `status="completed"`，带 answer / stop_reason / evidence / trace / queries / usage / elapsed_ms。
  - `review=true`：在每个 gap_check 之后暂停，200 `status="needs_review"`、answer=null，`review` 给 round / gap_done / evidence(前300字预览) / proposed_query / missing / queries / actions=[continue, edit_query, stop]。
- `POST /api/ask/{thread_id}/resume` body：`{"action":"continue"}` 或 `{"action":"edit_query","query":"..."}` 或 `{"action":"stop"}`。edit_query 必须非空 query，其他 action 必须不带 query。
  - continue：若 gap_done 直接 answer，否则用 gap 给出的 proposed_query 搜索；edit_query：改用人工 query 搜一轮，再回到 gap_check 重新 review；stop：finalize 并写 `stop_reason="human_stop"`。
  - 重复用已存在 thread_id 发 /api/ask → 409；已完成的 thread 再 resume → 409；不存在 thread → 404；无 interrupt 状态也 409；payload 不合法 → 422；runtime 无法构造 → 503；图执行异常 → 502。
- 服务没有 gold facts：内部只给图占位的 qid/question_type 等，不暴露 Coverage / AllGold 指标；最终的 stop_reason / usage / trace 与图 record 一致可查。
- SQLite 默认 `out/rag_service_checkpoints.sqlite3`，可用 `RAG_SERVICE_CHECKPOINT_DB` 改；max_rounds 默认 2，可用 `RAG_SERVICE_MAX_ROUNDS` 改。

## 本地运行（真实 /api/ask 仍需用户批准）
```powershell
cd "D:\daima\python project\rag-eval"
$env:PYTHONPATH="src"
& "D:\anaconda\envs\minimind\python.exe" -m uvicorn rag_service.app:app --host 127.0.0.1 --port 8000
```
启动后只有 `/health` 是无模型、无花费的。首次 `/api/ask` 会加载 bge-m3/reranker 并调 DeepSeek，**本轮没有发过这个请求**。

## 本地已过测试（全 ¥0）
1. `tools/test_rag_service_mock.py`（主环境 Python）→ 4 组 PASS：正常 ask（gap→answer→claim→skeptic→done_verified）并验证 usage 保留和 409/404/422；HITL 关闭 app 后重开同一 SQLite → edit_query → 新证据 → 二次 review → continue → completed；stop → human_stop；Function Calling schema/search_kb/get_evidence 校验。
2. `tools/test_rag_service_mcp_mock.py` → list_tools 的 schema、runtime 懒加载（list_tools 后 factory 调用数 0，首次 call_tool 后 1 且复用）、search_kb 与 get_evidence 调用 PASS。
3. `tools/test_rag_service_mcp_stdio_smoke.py` → 真子进程 `mcp.client.stdio.stdio_client` 启动 `python -m rag_service.mcp_server`，initialize + list_tools 返回 server `rag-eval-tools` 和两个工具，input_schema 含 query/top_k、cid；没有调用需要 runtime 的工具。
4. `tools/test_mh_agent_loop_v2_langgraph_mock.py` → 原 10/10 PASS。
5. 默认 `app=create_app()` 的 TestClient：/health 200 runtime_loaded=false，空 question 422；再用真实 `uvicorn rag_service.app:app` 启在随机 localhost 端口，GET /health 200，然后 terminate，未加载 runtime。

## Docker / 依赖（未真实构建）
- `Dockerfile` 用 python:3.11-slim + CPU torch，装 requirements-service.txt，COPY src 与 `out/mh_chunks.jsonl`（11MB）/ `out/mh_embeddings.npy`（34MB），暴露 8000，/health HEALTHCHECK，CMD uvicorn。
- compose 一个 `rag-api` 服务；DEEPSEEK_API_KEY 从宿主机传入；bge-m3 与 bge-reranker-base 模型只读挂载；`rag_checkpoints` named volume 挂 /data；默认 `RAG_SERVICE_DEVICE=cpu`。运行时默认 bge-m3 路径在 README 环境里是 D:/DSH-data/workspace_history_chat/models/bge-m3，compose 要设 BGE_M3_HOST_DIR 或放 ./models/bge-m3。
- 已静态验证：YAML 可解析（services=[rag-api], volumes=[rag_checkpoints]）、两个 out 文件存在。`docker` 命令不存在 → 镜像未 build，容器未跑；不能写「Docker 已验证」。
- 依赖装进项目 `.venv`（fastapi 0.162.5、uvicorn 0.54.0、langgraph-checkpoint-sqlite 3.1.3、mcp 2.3.0 等）。本地测试用主环境 Python（fastapi 0.120.1），`rag_service/__init__.py` 追加 .venv 的 langgraph/mcp 路径；两套 fastapi 版本没形成 Docker 级别验证。

## 未做 / 待用户决定
- 真 `/api/ask`、真 MCP search/evidence（会加载模型；search 仅本地模型，但 answer/gap 会调 LLM）以及 300 题重跑：均未批准，未执行。
- Docker build 需先装 Docker 或换有 Docker 的机器；本轮只交文件。
- 下一步若要验证服务端真实链路：建议先报 1–5 题 smoke 的 token/费用/超时/验收，再等批准；不是继续评测，旧实验数字不变。
