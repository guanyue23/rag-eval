# 049 · Chat Gateway 落地：短时多轮 memory + 检索前门（零 API）

> 2026-12-21，用户 m03705 批准按 notes/048 实现。**LLM API 0 calls / 0 tokens / ¥0；没有新建题、没有跑真实评测；semantic-router 未安装、未校准。** 本文记录已写代码、已通过本地 mock/HTTP 冒烟的内容和未验证边界。

## 1. 已完成什么

- 新增独立 `rag_service.chat_app:app`（默认 8001），**不改**旧 v2 `/api/ask` HITL，也不改既有跨库 research graph。外层 ChatState 只保存用户可见问答（messages + 每轮 response）；SQLite checkpointer 独立于 `out/rag_service_checkpoints.sqlite3`。
- 多轮输入先经过 context_resolve：无历史直接 passthrough；有历史才调 LLM，返回 resolved/ready 或 clarify。clarify 直接返回 `needs_clarification`，不跑 gate、不检索。
- 检索前门只有 retrieve/direct；默认 `RetrieveOnlyGate` 永远 retrieve。提供 `SemanticRouterGate` 适配高置信白名单模板直答；未校准/无阈值/异常/非白名单一律回退 retrieve。当前默认服务未接语义 router，`direct_enabled=false`。
- retrieve 才把 `resolved_question` 交给原 LangGraph 跨库 research，返回原 record；顶层另有去重后的合法 citations。direct/clarify 的 research=null、citations=[]。
- 同一 per-turn `CostBudget` 同时包 context_resolve 和 research 调用。usage 分 resolver/research/total；`estimated_cny` 是预算价不是发票。默认 cap ¥0.10，调用前 reserve，拒付返回 429。
- runtime 延迟加载：health、无历史 direct、HTTP 校验不加载模型；有历史的 resolver 或 retrieve 才需要 runtime。加载失败是 503 runtime_unavailable。

## 2. 文件与接口

| 文件 | 内容 |
|---|---|
| `src/rag_service/chat_schemas.py` | ChatRequest/Response、Citation、GateObservation、ChatErrorResponse、chat.v1 校验 |
| `src/rag_service/chat_gate.py` | RetrieveOnlyGate、GateDecision、模板直答、SemanticRouterGate 可选适配 |
| `src/rag_service/chat_agent.py` | ChatState（messages + add_messages）、ChatMeter 共享预算、context_resolve、外层 LangGraph |
| `src/rag_service/chat_app.py` | FastAPI app、SQLite checkpointer lifespan、幂等/锁、HTTP 错误、/health、/api/chat、GET /api/chat/{thread_id} |
| `tools/test_chat_agent_mock.py` | FakeRuntime + 临时 SQLite + FastAPI TestClient，10 组本地断言；无真实 LLM/embedding/网络 |

### 2.1 HTTP 契约

- `GET /health`：service=`rag-eval-chat`、schema_version=`chat.v1`、runtime_loaded、max_rounds、gate_mode、direct_enabled、history_max_turns/chars、max_cost_cny、checkpointer。
- `POST /api/chat`：`{message, thread_id?, turn_id?}`。**新 thread 的首轮不要传 thread_id**；省略时服务生成 `chat-...` 并返回，后续用返回的 thread_id。显式带不存在的 thread_id 是 404 thread_not_found。
- `GET /api/chat/{thread_id}`：返回该线程已持久化的 turns；不知道 thread 404。
- 响应为 `schema_version, thread_id, turn_id, status, route, question, resolved_question, answer, clarification, abstain, citations, research, frontdoor, usage, elapsed_ms`。route=retrieve/direct/clarify 的形状在 Pydantic after-validator 检查。
- `usage`：`resolver{input_tokens,output_tokens,calls}`, `research`, `total{input_tokens,output_tokens,calls,estimated_cny:string 六位}`。直答无 model/search 调用时 total.calls=0；有历史直接答仍可能产生 resolver 调用。
- 错误 envelope `{schema_version,thread_id,turn_id,error{code,message,retryable},usage}`：422 invalid_request；404 thread_not_found；409 turn_id_conflict / thread_busy；429 budget_exhausted；502 upstream_error；503 runtime_unavailable。
- 幂等：同 thread 同 turn_id + 同 message 原样返回旧 response、不重调；同 turn_id 不同 message 409。thread_busy 不阻塞。新 thread 显式 id 的 404 是契约，不是 bug。

### 2.2 状态与并发

- ChatState.messages 持久化的是 HumanMessage(current user) 和 AIMessage(reply，clarify 时为澄清句)；turns 保存每轮 response。下一次仅以 messages 构建上下文窗口：最近 3 个完整轮次、合计 3000 字符，超出从最旧整轮丢，最新一对即使超长也保留。
- SQLite 默认 `out/chat_checkpoints.sqlite3`，可用 `RAG_CHAT_CHECKPOINT_DB` 改。当前实现用 app 级 graph_lock 串行化 graph invoke/get_state，避免同一 SqliteSaver 并发写；不是高并发服务基准。
- 配置 env：`RAG_CHAT_CHECKPOINT_DB`、`RAG_CHAT_MAX_ROUNDS`(3)、`RAG_CHAT_HISTORY_MAX_TURNS`(3)、`RAG_CHAT_HISTORY_MAX_CHARS`(3000)、`RAG_CHAT_MAX_COST_CNY`(0.10)、`RAG_CHAT_PORT`(8001)。

## 3. 本地验证证据（不是 LLM 准确率）

- `.venv` Python 3.10 + `PYTHONPATH=src`、`PYTHONDONTWRITEBYTECODE=1` 跑 `tools/test_chat_agent_mock.py`：**10 组 PASS**：默认 health/validation 不加载 runtime；retrieve→followup resolver→共享 usage；clarify/parse error 不 gate/search；direct/低置信/非法标签/gate 异常/recap；幂等/冲突/busy/自动 id；SQLite 跨 app 重启；共享预算中途拒绝；429 零调用；provider 失败 502 计入已用；history_window 与 fake SemanticRouterGate 合同；direct 不构造 runtime 与 runtime unavailable 503。
- 既有回归：`test_research_agent_mock.py` **12/12 PASS**，`test_cross_budget_mock.py` **17/17 PASS**；chat gateway 4 个源文件 + 测试文件内置 compile 语法检查通过。
- 实际子进程 `uvicorn rag_service.chat_app:app --host 127.0.0.1 --port <随机>` + `GET /health`：200，service=`rag-eval-chat`、runtime_loaded=false、gate_mode=`retrieve_only`、direct_enabled=false、max_rounds=3、history 3/3000、max_cost_cny=0.10。测试后进程已 terminate；临时 SQLite/临时脚本已清理。
- **本轮 API 调用 0，tokens 0，估算花费 ¥0**（本地 TestClient/uvicorn、FakeRuntime，无外部模型或检索）。

## 4. 本次实现中发现并修复的坑

1. 首次给新 thread 显式传 thread_id 被 404；按契约改成首轮省略、拿响应里的 chat-* 再续聊。不能把新会话伪装成已存在。
2. LangGraph 节点参数标成 Any 时运行报 `resolve() missing 1 required positional argument: config`；把 resolve/research_node/finalize 的 config 标为 RunnableConfig 后 LangGraph 正常注入，警告消失。
3. `direct_answer(recap)` 曾读取并不存在的 turn['question']；改为 response.question 或旧 message，仍只回答上一条 USER 消息。
4. 最初每个 /api/chat 都先加载完整 retrieval runtime，连无历史问候也加载；改成 ChatMeter.get_runtime 按需加载。无历史 direct 现在不构造 runtime，缺索引 retrieve 返回 503；有历史 resolver 也要 LLM，所以仍会加载（并在 usage 报分辨率调用）。

## 5. 还没有做的（不能写成已有结论）

- 没有发任何真实 `/api/chat` LLM 请求；默认 runtime 加载+跨库检索+resolver 联调、语义 router 安装/fit 校准/阈值选择、真实多轮 pilot 都没有跑。没有准确率、路由准确率、节省 token 或延迟提升数字。
- SemanticRouterGate 只过了 fake router 合同测试；默认 app 不启用它，`build_semantic_router_gate` 未在真实环境安装测试。没有把 semantic-router 写进 requirements 或声称已用。
- 没有实现 `tools/evaluate_chat.py` 或新的多轮 benchmark；旧 evaluator 若要复用 retrieve 轮需先将 `row.record = response.research` 并按 route 分流（见 notes/048）。
- 下一步：先用户审阅接口/实现；若要做小规模真实联调或 gate 校准，必须先另报题数/API 调用/预算上限/耗时/验收指标并获批准。
