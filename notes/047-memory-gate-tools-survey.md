# 047 · Memory + retrieval gate 现成工具调研（2026-12-21，m03467）

> 触发：用户 m03467 问「我们缺多轮语境 memory、也缺检索前判断无聊问题，先看有没有现成工具能直接用，也能给简历多一份技术栈」。
> 范围：只读调研 + 文档，**未安装任何包、未改运行代码、未建题、未跑评测、未调 LLM API；0 calls / 0 tokens / ¥0**。以下版本是 2026-12-21 的 PyPI/GitHub 快照，不是我们实测通过的版本。

## 1. 一句话结论

没有单个库能一键补齐两个缺口，但两个缺口各有对口轮子：
- **短期、同一 thread 的多轮上下文**：用已经装好的 **LangGraph 原生 messages state + checkpointer（thread_id）**。它只负责保存/恢复图状态；要补的 `context_resolve + clarify` 节点和 messages 字段仍要自己写。**不用新装 memory 库**。
- **检索前要不要检索**：**semantic-router 1.4.0** 可以做本地 embedding 的意图路由 + 置信度阈值，作为 `direct / retrieve` 的分诊候选。仍需用我们的 mixed traffic 题校准；不确定一律回退检索。**未安装、未实测，不能先宣布比现在的 LLM 前门好。**
- **LangMem / Mem0 不是这两个缺口的直接答案**。它们主要做跨会话长期记忆/个性化，通常还要 LLM 抽取和存储；不建议为了简历名头就接。

## 2. 对比表（能力、环境、是否对口）

| 候选 | 现成能做什么 | 当前环境 | 对准哪个缺口 | 建议 |
|---|---|---|---|---|
| **LangGraph thread memory**：`MessagesState` / `add_messages` + `SqliteSaver` / `InMemorySaver` | 按 `thread_id` 保存图 state；messages 可追加/按 id 替换；恢复同一 thread | **已装** langgraph 1.2.25、langgraph-checkpoint 4.3.2、langgraph-checkpoint-sqlite 3.1.3（项目 `.venv`） | 多轮对话存储机制 | **首选**。存的是状态，不是自动会指代消解；要自定义 resolver + clarify |
| **LangChain `create_history_aware_retriever`** | 有 chat_history 时 LLM 用 prompt 生成检索 query，再调 Retriever；没有历史就原样传 input | 已在 `.venv`：langchain-classic 1.0.8；需 LLM 与 prompt，Retriever 要适配 | query 改写小轮子 | 可选。只改写、不澄清；不是独立 memory 层，不解决历史存储 |
| **semantic-router 1.4.0** | 定义 `Route(name, utterances)`；`IndexedRouter` 按语义相似度选 route，给 confidence；`fit` 校准、设阈值，无 route 可返回 None | **未安装**；PyPI 1.4.0，Python >=3.10,<3.14（.venv 3.10.22 兼容）；15 个基础依赖 | 检索前门（闲聊/直接答 vs 要检索） | **可先做最小验证**。本地 embedding 路不用 LLM API；需中文样例校准 |
| **LangMem 0.0.30** | 长期记忆：热路径 `create_manage_memory_tool` / `create_search_memory_tool`，后台 memory manager 抽取/整合；接 LangGraph Long-term Store | **未安装**；MIT；需 LLM provider API key；依赖 langgraph / langchain / provider SDK / trustcall / langsmith | 跨会话长期记忆与个性化 | **不建议现在接**：错位且多 LLM 调用；以后做跨会话用户偏好才考虑 |
| **Mem0 (`mem0ai`) 2.2.1** | Memory layer：User/Session/Agent 多级；LLM 抽取，语义+BM25+entity 融合检索，时间推理；库/自托管/云 | **未安装**；Apache-2.0；基础依赖含 openai、qdrant-client、sqlalchemy 等 | 跨会话长期个性化记忆 | **不建议现在接**：重；官方 benchmark 数字是 managed platform，README 明说开源不含有些优化，不能当我们成绩 |

## 3. 为什么是这两个缺口（和现有代码对得上）

- 跨库 `src/rag_service/research_agent.py` 的 `ResearchState`（113-133）有 question / evidence / all_queries / trace 等，**没有 messages、history、resolved query**；`make_initial_state(question, qid, max_rounds)`（208 附近）只接单问。
- `build_research_graph(..., checkpointer=None)`（228-229）最后 `g.compile(checkpointer=checkpointer)`（422）。`tools/run_cross_research.py:155-156` 直接 `graph.invoke(make_initial_state(...))`，**没有 config/thread_id，也没传 saver** → 每次一问，跨问不保留对话。
- 现有 v2 / FastAPI 的 SQLite checkpointer + interrupt（notes/040）已经用于**人工审核**，不是用户侧多轮 memory；要复用的是机制，不是已接通的功能。
- 所以 LangGraph memory 的准确表述：**可以把它当短期记忆的持久化底座，再加 context_resolve**；checkpointer 自己不会替你判断指代。

### LangGraph 已装 API 的直接证据（.venv）
- `langgraph/graph/message.py:320-321`：`class MessagesState(TypedDict): messages: Annotated[list[AnyMessage], add_messages]`；`add_messages` 在同文件 65 行。
- `langgraph/checkpoint/sqlite/__init__.py:49-103`：`SqliteSaver(conn)`，docstring 的样例就是 `graph.compile(checkpointer=memory)` + `config={'configurable': {'thread_id': '1'}}`；同文件 56-57 行提醒它适合本地小规模同步用例，不适合多线程大规模。
- `langgraph/checkpoint/memory/__init__.py:34`：`InMemorySaver`；进程内，不持久化。
- 建议新 state 加 `messages: Annotated[list[AnyMessage], add_messages]`；每轮输入当前 user 问，节点读历史→resolve；answer 后把 user/assistant 文本写回。保留窗口/摘要（别把全部 evidence 都无限塞回）。

### semantic-router 的直接证据（GitHub README，保存于 workspace `_memory_tools_research/semantic-router-README.md`）
- 定位：fast decision layer，向量空间匹配 routes，也可选 DecisionRouter（hosted decision model）。**这是把 query 分诊成 direct/闲聊或检索的候选**，不是旧的「选哪种检索动作」LLM router。
- README 示例：`Route(name='chitchat', utterances=[...])`；`FastEmbedEncoder(name='BAAI/bge-small-en-v1.5')`；`IndexedRouter(encoder=encoder, routes=routes)`；`router('...').name`。
- 有置信度但默认 best route 总会赢：README 110-133 行用 `router.fit(X=[...], y=['politics']*6 + ['chitchat']*6 + [None]*6)` 校准，再 `router.confidence_threshold = 0.5`，无 route 过阈返回 None。**阈值、中文样例、错误代价都得我们标定**。
- 安装/版本：README 21-28 行，main 为 1.x；0.x v0 停 0.3.0 只修 bug；`pip install -qU "semantic-router>=1,<2"`。
- PyPI JSON（2026-12-21）：最新 1.4.0，requires_python `<3.14,>=3.10`；requires_dist 51 条（含 extras），基础依 15 个：aiohttp、aurelio-sdk、cohere、colorama、colorlog、mistralai、numpy、openai、pydantic、pyyaml、regex、tiktoken、tornado、urllib3、voyageai。**依赖不轻，未装**。
- 注意：README 例子用英文 encoder 只是演示；我们的 corpus 有中文，不能照抄该模型/阈值。要接已有 embedding 或多语言 encoder，先用小样例验。

### LangMem / Mem0 的区别（避免混用）
- **LangMem README**（`_memory_tools_research/langmem-README.md`）：定位让 agent 从交互中长期学习：抽取重要信息、prompt 优化、长期记忆；热路径工具/后台 manager，原生 LangGraph Store；需要 LLM API key。`InMemoryStore` 进程内存重启丢失，生产用 Postgres 等。→ 适合「跨会话记住用户偏好」，不是「这轮它指什么」；且加 LLM 新调用成本。
- **Mem0 README**（`_memory_tools_research/mem0-README.md`）：定位 Memory Layer / 个性化，多级 User/Session/Agent；2026-04 新算法自报 LoCoMo 71.4→92.5 等，但 55 行写明 benchmark 是 managed platform 含开源 SDK 没有的优化；不能当我们的指标。→ 长期记忆框架，接它需 LLM + 向量库，当前过重。
- GitHub 快照（2026-12-21）：semantic-router 4091★ / pushed 2026-12-08 / MIT；langmem 1826★ / 2026-12-14 / MIT；mem0 70762★ / 2026-12-16 / Apache-2.0。星多不等于我们的效果。

## 4. 最小接入草图（尚未实现、未获批准）

```
用户本轮问 + thread_id
  → LangGraph checkpointer 取该 thread 的 messages
  → context_resolve：用上一轮把「它/那个」改写成 standalone question；无法确定 → clarify
  → semantic-router 或现有一个前门：chitchat/直接答 → 不检索；知识题 → 现有 planner→检索→assess→answer
  → 把本轮 user/assistant 写回 messages，供下一轮
```

**关键：P0-A 与 P1-C 共用一个前门 owner，clarify 不要判两次；不确定回退 retrieve，不能为了省检索漏查金证据。**
拟验收（等用户批准再建题/跑）：多轮指代题的成功率、歧义题是否先反问、must-retrieve 题的漏检率、should-not-retrieve 题免检索率；先写验收再跑。真实 LLM 调用仍须先报规模 token/费用/耗时并等批准。

## 5. 文件/资料位置与边界

- 只读资料目录：`D:/DSH-data/workspace-history_chat/_memory_tools_research/`（semantic-router-README.md 172行、langmem-README.md 99行、mem0-README.md 270行、4 个 GitHub metadata JSON）。
- 源：https://github.com/aurelio-labs/semantic-router ；https://github.com/langchain-ai/langmem ；https://github.com/mem0ai/mem0 ；PyPI JSON `https://pypi.org/pypi/<pkg>/json`。
- 未安装 semantic-router/langmem/mem0，未改 requirements，未新增测试或评测数字，未调用 API。`tools.web_search` / `web_fetch` 本轮报 anysearch provider 未注册，改用 PowerShell 调 GitHub/PyPI 公开 API 只读。
