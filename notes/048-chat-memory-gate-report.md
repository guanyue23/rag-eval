# 048 · 多轮 Memory + 检索前门：完整添加报告

> 触发：用户 m03577（2026-12-21）：「还要考虑最后输入输出接口和这些匹配的问题，想好了给我一份完整的添加报告」。
> 本轮是设计报告：只读代码/文档，LLM API **0 calls / 0 tokens / ¥0**。未安装包、未改运行代码、未建题、未运行评测。下文标「拟/应/验收」的内容全是待批准方案，不是已经实现或测出的结果。
> 实现更新（2026-12-21 下午）：已按用户 m03705 落地零 API 版本，见 `notes/049-chat-gateway-implementation.md`；下文保留设计时态，不是已验收的实测。

## 0. 一句话结论

**不把多轮记忆塞进现有 ResearchState，也不改旧的 `/api/ask`；新增一层薄的 Chat Gateway：LangGraph messages + SQLite checkpointer 做 thread 存档，context_resolve 做指代消解/澄清，Semantic Router 做检索前门，最终把补全后的 standalone question 交给现有跨库 Research Agent。** 对外只新增一个 `POST /api/chat`，响应仍嵌原样 `record`，旧 35 题评测器可以继续评最终一轮。

最终形态：

```text
POST /api/chat {message, thread_id?, turn_id?}
        │
        ├─ SqliteSaver(thread_id) 取最近 user/assistant 消息
        ├─ context_resolve：ready(resolved_question) | clarify
        │        └─ clarify → 返回 needs_clarification
        ├─ gate：高置信纯闲聊 → direct
        │        其余/不确定 → retrieve
        ├─ retrieve → 现有 research graph（planner → Send → assess≤3 → answer → finalize）
        └─ finalize → 存 user/assistant 消息 + 返回结构化的 ChatResponse
```

**口诀：checkpointer 存档，context_resolve 补指代，gate 只挡该挡的检索，research 只做取证。**

---

## 1. 为什么必须是新接口：现状盘点

| 现有入口 | 实际用途 | 不能直接拿来做多轮 chat 的原因 |
|---|---|---|
| `src/rag_service/app.py` 的 `POST /api/ask`、`POST /api/ask/{thread_id}/resume` | v2 MultiHop 的 LangGraph + 人工审核(HITL)服务 | `thread_id` 已在时直接 409（app.py:185-188），不是可复用会话；只接 MultiHop 索引，不是跨库 Research Agent；interrupt/resume 是标准答案人工审核，不是用户澄清 |
| `tools/run_cross_research.py` | 35 题跨库 Agent 批跑结果 | 每 q 直接 `graph.invoke(make_initial_state(...))`，无 config/thread_id、无 checkpointer（runner 155-156）；是离线实验脚本不是常驻接口 |
| `src/ask.py` | 《深度学习入门》单书 CLI | 与跨库三资料链路和 FastAPI 服务层是两套入口，不改它 |
| `src/rag_service/research_agent.py` | 已有 planner/Send/merge/assess/answer/finalize | `ResearchState` 没有 messages，不处理用户多轮上下文；检索轮次不是对话轮次 |

因此新增 `src/rag_service/chat_app.py:app`（拟用 8001 端口），不动现有 v2 `/api/ask`。旧 v2 和新 chat 是**两个 FastAPI app、两个 SQLite 文件**：现有 `out/rag_service_checkpoints.sqlite3` 不承载对话；新的拟用 `out/chat_checkpoints.sqlite3`。旧 `run_cross_research.py` 和 35 题结果原封不动作为基线。

## 2. 最终对外输入：`POST /api/chat`

### 2.1 ChatRequest

| 字段 | 类型/约束 | 说明 |
|---|---|---|
| `message` | string，必填，trim 后 1..4000 字符 | 本轮用户原文。服务端只保存/使用 trim 后的文本 |
| `thread_id` | string，可选，1..64，`^[A-Za-z0-9_-]+$` | 首轮省略，由服务端生成并返回；之后带上同一值续聊。**不存在的显式 thread_id 返回 404，不悄悄新建**，避免拼错后丢上下文 |
| `turn_id` | string，可选，同样字符集，≤64 | 调用方幂等键。不传则由服务端生成。同 thread 内同一个 turn_id + 相同 message 重试 → 直接回存储的响应，不重调 LLM；同 turn_id 不同 message → 409 |

约束沿用现有 schema 的 `extra="forbid"`。刻意**不接受**客户端传 `history`、`resolved_question`、`evidence` 或 `route`：历史以服务端 thread 为准，防止客户端伪造旧证据/绕过 gate。

### 2.2 返回 ChatResponse

| 字段 | 类型 | 含义 |
|---|---|---|
| `schema_version` | `"chat.v1"` | 外部契约版本，字段变更时升版 |
| `thread_id` / `turn_id` | string | 回显服务端确定的 ID；下一次原样带回 |
| `status` | `completed` \| `needs_clarification` | 任务是否完成；澄清不是错误 |
| `route` | `retrieve` \| `direct` \| `clarify` | 三个且只有三个最终通道 |
| `question` | string | 本轮用户原文（trim） |
| `resolved_question` | string \| null | 补全后的独立问题；clarify 时为 null |
| `answer` | string \| null | 最终答复；clarify 时 null |
| `clarification` | string \| null | 要问用户的澄清问题；非 clarify 时 null。只由 context_resolve 产生 |
| `abstain` | bool | 仅 retrieve 且 research 的 INSUFFICIENT 为 true；其他 false |
| `citations` | `[{cid,title,section}]` | 从 research.answer 中**合法且实际被引用**的 `[collection:id]` 派生；direct/clarify 为 `[]` |
| `research` | object \| null | **原样**现有多轮检索 record；direct/clarify 为 null |
| `frontdoor` | object | 本次 context_resolve 和 gate 的可观测结果，见下 |
| `usage` | object | 本轮 resolver + research 的合计及分项 token/调用数/预算价估计，见 §5.1 |
| `elapsed_ms` | number | 本轮服务端总耗时 |

`frontdoor` 的形状（只放决策依据，不放隐藏提示词或思维链）：

```json
{
  "resolution": {"action": "passthrough|resolved|clarify", "used_turn_ids": ["t1"]},
  "gate": {"route": "retrieve|direct", "label": "smalltalk", "confidence": 0.91,
           "threshold": 0.85, "fallback": false}
}
```

- `action=passthrough`：本 thread 没有可见历史，按设计跳过 resolver 的 LLM 调用，直接把原句交 gate。
- `action=resolved`：resolver 判定已经能独立成问；`used_turn_ids` 是它实际参考的过去轮次 ID。
- `action=clarify`：`gate` 为 null。
- `gate.fallback=true`：拟在 router 异常/低置信时按失败安全回退 `retrieve`。

### 2.3 两个成功响应的骨架

**retrieve**（第二轮补全指代）：

```json
{"schema_version":"chat.v1","thread_id":"chat-001","turn_id":"t2",
 "status":"completed","route":"retrieve",
 "question":"那 Xavier 呢？",
 "resolved_question":"Xavier 初始化和 He 初始化分别适用于什么激活函数？",
 "answer":"……[book:…]","clarification":null,"abstain":false,
 "citations":[{"cid":"book:…","title":"《深度学习入门》","section":"6.2.3 …"}],
 "research":{ "qid":"chat-001:t2", "question":"Xavier 初始化和 He 初始化分别适用于什么激活函数？",
              "answer":"……[book:…]", "evidence":[], "trace":[], "usage":{}, "citations":{} },
 "frontdoor":{"resolution":{"action":"resolved","used_turn_ids":["t1"]},
              "gate":{"route":"retrieve","label":"retrieve","confidence":0.93,"threshold":0.85,"fallback":false}},
 "usage":{"resolver":{"input_tokens":0,"output_tokens":0,"calls":0},
          "research":{"input_tokens":0,"output_tokens":0,"calls":0},
          "total":{"input_tokens":0,"output_tokens":0,"calls":0,"estimated_cny":"0.000000"}},
 "elapsed_ms":1234}
```

> 上面省略号/0 是**字段骨架**，不是实测值。实际 `research` 必须原样取自图返回的 record，不能裁成这几个键。

**clarify**（与 retrieve 同 200）：

```json
{"schema_version":"chat.v1","thread_id":"chat-001","turn_id":"t2","status":"needs_clarification",
 "route":"clarify","question":"那它呢？","resolved_question":null,
 "answer":null,"clarification":"你指上一段说的 Xavier 还是 He 初始化？",
 "abstain":false,"citations":[],"research":null,
 "frontdoor":{"resolution":{"action":"clarify","used_turn_ids":[]},"gate":null},
 "usage":{"resolver":{"input_tokens":0,"output_tokens":0,"calls":0},"research":null,"total":{"input_tokens":0,"output_tokens":0,"calls":0,"estimated_cny":"0.000000"}},
 "elapsed_ms":321}
```

**direct**：`status=completed, route=direct, citations=[], research=null`；`answer` 是模板/状态事实（如「你好，可以问我三份资料里的问题」「不客气」「你上一个问题是……」「我是这个本地资料库的检索助手」）。不经过 LLM，不声称资料事实。

### 2.4 错误、幂等与状态边界

| HTTP | error.code | 何时 | 是否已可能花 token |
|---|---|---|---|
| 422 | `invalid_request` | Pydantic 校验失败（空 message、非法 ID 等） | 否 |
| 404 | `thread_not_found` | 请求显式 thread_id 但 SQLite 中没有 | 否 |
| 409 | `turn_id_conflict` | 同 thread+turn_id 已存在，message 却不同 | 否 |
| 409 | `thread_busy` | 同 thread 有一轮仍在执行（`retryable: true`） | 否（本轮） |
| 429 | `budget_exhausted` | 本轮预算在发起下一调用前被 CostBudget 拒绝 | 本轮已用部分可能非零；返回 usage |
| 502 | `upstream_error` | resolver/research 的模型调用发生未恢复异常 | 可能已花；必须返回 usage |
| 503 | `runtime_unavailable` | 索引/模型还没加载完或未配置 | 否 |

错误体建议统一为 `{"schema_version":"chat.v1","thread_id":...,"turn_id":...,"error":{"code":...,"message":...,"retryable":bool},"usage":{...}}`；422 也应由同一 exception handler 包装，不返回半截 ChatResponse。解析不到模型 JSON 不算 500：resolver 解析失败按 §4.1 降级为澄清，gate 异常按 §4.2 回退检索。

- **澄清不是 interrupt**：用户不是在「恢复被挂起的运行」，而是下一轮照常发一个新 `POST /api/chat {thread_id, message}`；旧 `/api/ask/{id}/resume` 完全不用于用户对话。
- **thread_id ≠ 旧 thread_id**：旧 `/api/ask` 仍一次性，旧 SQLite 不迁移、不混用。
- **同一 turn_id 的网络重试安全**：完成过的轮次检查存储的 turn_id + 原文后直接返回旧响应；不能把「HTTP 重试」变成再调一次 LLM。
- 同 thread 并发先用一个 app 级锁（与旧 app 同一保守做法的思路）并返回 thread_busy；不承诺多 worker 并发。SQLite checkpointer 只保证节点边界持久化，**不保证进程在模型调用中途被杀后恰好只扣一次费**：当前节点可能重跑，这要和 LLM 的 usage 账一起如实记录。
- 无鉴权/无账号，这是本地 demo；thread_id 相当于访问凭证，不能直接暴露到公网。

---

## 3. 状态如何与 LangGraph 的 checkpointer 匹配

### 3.1 新外层状态：只存用户可见消息，不存证据库

拟新增 `ChatState`：

```python
class ChatState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # 唯一给 resolver 看的历史
    turns: list[dict]          # 每轮 turn_id/status/route/response 的索引，用于幂等/GET
    current: dict              # 本轮 input: thread_id, turn_id, message
    resolved_question: str
    resolution: dict
    gate: dict | None
    clarification: str | None
    research: dict | None
    response: dict | None
```

- 用已装的 **LangGraph `add_messages` reducer + SqliteSaver checkpointer**，不是另起 message 数据库。compile 时 `checkpointer=SqliteSaver.from_conn_string("out/chat_checkpoints.sqlite3")`；每次 `invoke(..., config={"configurable":{"thread_id":thread_id}})`，进程重启后同 thread 仍能取回历史。
- `messages` 只存本轮用户原文（HumanMessage）和最终面向用户的 reply（AIMessage）：answer **或** clarification。**不存** system prompt、researcher 的 evidence 列表、trace、检索 query、assessor 推理或隐藏 CoT。
- `research` 完整 record 仍保存在 `turns`/响应中供审计和评测；但**不回灌到 resolver 的 messages**。这样上下文只随对话轮数增长，不会被 35 条 evidence 撑爆或污染下一问。
- `context_resolve` 读取 `messages` 的最近窗口，不读 `all_queries`；`all_queries` 是检索子查询，不是用户上一句。
- 每轮 `begin_turn` 重置 `current/resolved_question/resolution/gate/research/clarification/response` 等瞬时字段，避免上一轮的 gate/research 残留被复制到本轮。

### 3.2 历史窗口

| 配置 | 建议初值 | 规则 |
|---|---|---|
| `RAG_CHAT_HISTORY_MAX_TURNS` | 3 | 最近 3 个**完整** user/assistant 轮次（包括澄清对）；按时间顺序放入 resolver prompt |
| `RAG_CHAT_HISTORY_MAX_CHARS` | 3000 | 最近窗口的总字符上限；超过从最旧整轮丢掉，不裁当前问题（当前问题已独立限制 4000） |
| `RAG_CHAT_CHECKPOINT_DB` | `out/chat_checkpoints.sqlite3` | 持久化；与 v2 `out/rag_service_checkpoints.sqlite3` 不同文件 |
| `RAG_CHAT_MAX_ROUNDS` | 3 | 沿用现有跨库图 `max_rounds`，不是会话轮数 |

不额外调 LLM 做历史摘要（那会是另一个调用和费用），先做规则窗口。旧用户纠正要优先：resolver 的提示规则明确「当前 user 原话优先于旧 assistant 的答案」。要删除某个 thread 的 P0 没设计；P1 再考虑 `DELETE` 和过期。

---

## 4. 两个新增节点 + 既有核心的边界

### 4.1 context_resolve

- **调用时机**：只在本 thread 有可见历史时调用 LLM。首轮 `action=passthrough`，resolved_question=question，0 个新增 LLM 调用。这样首轮没有额外的延迟/token 成本。
- **输入**：最近窗口的 `[轮次ID] user: ...` / `[轮次ID] assistant: ...` 文本，加本轮 `message`。不含检索证据、工具查询、系统提示全文或旧 trace。
- **唯一工作**：把「它」「那 Xavier 呢」「上面第二个呢」还原成可独立检索的问题；或发现两种以上合理解释时向用户澄清。不回答知识题，不生成检索子查询，不决定路由。
- **输出 JSON：**

```json
{"action":"ready","resolved_question":"Xavier 初始化和 He 初始化分别适用于什么激活函数？","used_turn_ids":["t1"]}
{"action":"clarify","clarification":"你指上一段说的 Xavier 还是 He 初始化？","used_turn_ids":[]}
```

- prompt 的硬约束（拟）：(1) 只可用窗口里出现的信息，不靠外部知识补；(2) 当前 user 原话优先，旧的 assistant 回答错了也要服从用户纠正；(3) 本身已是独立问题的，尽量原样返回，不改意图、不加约束；(4) 没有唯一指代对象，或必须靠猜参数/型号/对象，则 clarify，一次只问一个具体问题；(5) 不回答、不列检索词；(6) 只输出一个 JSON 对象。
- 两行小例：T1 问「He 初始化适用于 ReLU 吗？」→ T2「那 Xavier 呢？」→「Xavier 初始化适用于 ReLU 吗？」；T1 同时提 Xavier 和 He → T2「那它有什么缺点？」→ clarify「你指 Xavier 初始化还是 He 初始化？」。独立问句「He 初始化的公式是什么？」→ 原样 ready。
- JSON 非法/空字段：不继续检索；返回 `needs_clarification`，clarification 用中性固定句（如「请把刚才的问题写成完整一句，我再检索」），记录 resolver parse error。原因：错补全比多问一次严重。
- 用户只说「嗯」「然后呢」等没有可恢复的意图 → clarify，不检索。

### 4.2 检索前门 gate：只决定是否允许 direct，绝不回答资料问题

**候选组件：semantic-router 1.4.0（本地 embedding 意图路由）。目前未安装，安装/接入仍需你批准；本节是设计不是已跑结果。** 已装 LangGraph 做存档与状态图，不用 LangMem/Mem0（它们是跨会话长期偏好记忆，不对症）。

- **输入**：`resolved_question`。**输出**：`GateDecision{route: retrieve|direct, label, confidence, threshold, fallback}`。
- **只有 `direct` 的白名单类别**：纯问候/告别/感谢、纯对话管理（如「刚才我问了什么」「你能做什么」）。只要问题里有一件需要资料才能答的事实（包括「顺便问一下……用什么初始化」），标签应是 retrieve。
- 推荐用 `Route` 的小样本 + 本地中文 encoder + `fit` 校准阈值；默认 best route 总会赢，所以必须用无类别样本/低置信校准，阈值不是常量 0.5，也不直接套英文 README 数。阈值在 **dev 校准集**上选，测试集不参与挑阈值；**没有校准/没有安装 → 不应启用 gate 的 direct 通道（服务启动时可拒绝），不能靠未校准 confidence 去 direct**；运行中 router 报错则走下面的 retrieve 回退。
- **失败安全**：没有可靠 route（`None`）、最高分在白名单但 confidence < threshold、encoder/库抛异常、路由标签不是 direct 白名单、direct 模板不存在 → 一律 `retrieve`，`fallback=true`。正常识别为需要检索的题则是 `retrieve, fallback=false`。direct 不是 LLM 自由回答，是固定模板或直接读上一条用户 message。
- **gate 不能输出 clarify**（澄清归 context_resolve 一个 owner），也不选择 book/hetero/news——那仍然是现有 planner 的职责。**不确定一律检索**是硬规则：这条路的错误要么多花一点 token，要么给用户多搜；反过来直接答资料题会损失正确性/引用。

### 4.3 retrieve 分支：原 Research Agent 一行核心语义都不改

新外壳只做这一句：

```text
初始状态 = make_initial_state(resolved_question, qid=f"{thread_id}:{turn_id}", max_rounds=3)
结果 = 现有 compiled research graph.invoke(初始状态)   # 不传 chat 的 thread checkpointer
```

- 现有 `ResearchState`、`build_research_graph`、planner/Send 并行/merge_evidence/assess/answer/finalize 均不改。**不要把 messages 加进 ResearchState，也不要把 checkpointer 直接传给内部 research graph**：外层 thread 状态和内层单题检索状态各自独立，避免两套 reducer/恢复语义打架。
- `resolved_question` 是唯一从 memory 进入检索侧的文本；`question` 原话只留在外壳响应。`record.question` 会是补全句，评测时以它为准；外层 `question` 仍保留用户原句。
- `record.qid` 由网关填入 `thread_id:turn_id`（必须符合现有 qid 使用方式）；不修改 record 的别的键。返回的 `research` 就是这个 dict 原样，不另算一份答案。
- 现有 20/15/35 题批量路径和 `evaluate_cross_research.py` 不变；本报告不重跑它们。

---

## 5. 跟现有输入输出、评测和预算怎样逐项匹配

| 对象 | 现在的契约 | 新层怎么匹配 | 验收/风险 |
|---|---|---|---|
| 旧 v2 `/api/ask` + resume | `AskRequest/AskResponse`、HITL `interrupt`、MultiHop 语言 `status=needs_review` | 不改任何行；新 `/api/chat` 独立 app/端口/DB；`needs_clarification` 只是聊天澄清，不能当旧 review | 旧 mock tests 和 /health 保持 PASS；别让两边的 status/thread 混用 |
| `ResearchState`/图 | 无 messages，单题 3 轮内闭环，record 固定 | 外层 ChatState 包裹，调用接口只传 `resolved_question/qid/max_rounds` | research 的 mock tests 不改；record 键完全一致 |
| `run_cross_research.py` | JSONL 逐题、无 checkpointer | 原文件不改；新 `tools/run_chat_eval.py` + 独立 JSONL | 旧 35 题基线可复现，不当成多轮评测 |
| `evaluate_cross_research.py` | 按 row.qid 找 `record`，评 regex/rubric/引用/evidence 的**最终轮** | 适配器把 ChatResponse.research 放回 row.record，保留 qid/category/question/required_collections/expected_abstain 等旧字段即可复评 retrieve 轮 | direct/clarify 没有 record，旧 evaluator 会当作未答；新评测须先看 route，不能把 direct 当 success |
| `CostBudget` + `make_budgeted_ask` | 一次批跑共享 budget，每次 reserve→ask→settle/abort；估算价 ¥2/M in + ¥8/M out，**不是发票** | **同一个 per-turn CostBudget 同时包 context_resolve 和 research 的 LLM 调用**；两处必须都计入，否则 resolver 会花预算外钱 | mock rejected 时不触网；response.usage 显示已花/估算；设 per-turn 硬上限，建议初值 `RAG_CHAT_MAX_COST_CNY=0.10`（待批准，不是实测） |
| 旧 `src/ask.py`/《深度学习入门》CLI | 单独工具入口 | 不改 | 不要把这个新聊天接口误称为它的一键替代 |
| Docker/compose | 当前只装 v2 MultiHop 索引的 8000 镜像 | 本报告只做接口设计；跨库三资料/模型当前不在镜像 | 不要把 `chat_app` Docker 写成已可启动；要另做跨库镜像/volume 才谈部署 |

### 5.1 `usage` 的最终形状（总账不能漏 resolver）

```json
"usage": {
  "resolver": {"input_tokens": 812, "output_tokens": 30, "calls": 1},
  "research": {"input_tokens": 1000, "output_tokens": 40, "calls": 3},
  "total": {"input_tokens": 1812, "output_tokens": 70, "calls": 4, "estimated_cny": "0.004184"}
}
```

- `research.usage` 里仍旧有原图的 in/out 分项；顶层 `usage.research` 是对该轮所有 research LLM 调用的聚合。`usage.resolver` 单列，防止把补全历史花掉的钱藏在 research 里。
- 数值是例子不是实测；`estimated_cny` 按现有 CostBudget 的六位小数和定价算，报告时标明「预算价，不是发票」。direct 且没有经过 resolver 时 calls=0、estimated_cny=0；有历史时即使最终 direct，resolver 若已经调用并花了 token 也必须显示。
- 若发生 502/429，错误体也要带 `usage`；没有花就不是编造 0 来掩掉。

### 5.2 评测适配（不改旧评测器）

对最终轮需要检索的对话，评测适配器产出：

```json
{"qid":"cr_ref_01","category":"serial_bridge","required_collections":["book","hetero"],
 "expected_abstain":false,"thread_id":"chat-001","turn_id":"t2","route":"retrieve",
 "record": ChatResponse.research}
```

然后原 `evaluate_cross_research.py` 读取的就是旧字段（qid/category/required_collections/expected_abstain/record）。`record` 必须保留原 evidence/answer/citations/usage。对 `route=direct`/`clarify` 的 turn，旧函数无法表达、也不应该判成「未引用失败」；新 `tools/evaluate_chat.py` 要先按 `route/status` 分流，另算：route accuracy、必须检索漏检、澄清准确性、merited clarification 的用户后续轮。多轮未结束的中间轮不混入最终 answer success 的分母。

---

## 6. 验证方案与验收（现在一条都未运行）

### 6.1 先做 0-API 契约与 mock 验证（实现后即可做，不需 LLM 费）

1. `ChatRequest/ChatResponse` 校验：空 message、超长、非法 thread/turn ID 422；extra 字段 422；三种成功状态字段一致。
2. 续聊：T1 无历史 passthrough → gate retrieve → record；T2 带同 thread 能看到 T1 的 user/assistant messages；不同 thread 看不到；用同一 SQLite 新建 app 实例仍能取回消息（checkpointer 持久化）。
3. 澄清：T1 同时提两个对象，T2「那它呢」→ context_resolve mock clarify → 断言 research 调用次数 0、response.research=null；T3 回答「Xavier」→ 进入下一轮正常。
4. gate：高置信 white-list → direct 模板，无 research 调用，citations=[]；低置信/None/异常 → retrieve 且 fallback 标记；「问候+资料问题」→ retrieve。
5. 引用：只保留 `[collection:id]` 合法且实际被引用的项；不合法引用仍按原 record 的 n_invalid 计算；不凭空生成 citations；INSUFFICIENT→abstain=true。
6. 幂等：同 thread+turn_id 同 message 重发返回同一响应、LLM 再调计数 0；同 turn_id 改字 409；并发同 thread 一个成功另一个 busy。
7. 预算：resolver 与 research 共用 CostBudget；超限在触网前 reject，不能只包住 research；usage 加总与预算 ledger 对得上。
8. 回归：现有 service mock、MCP mock、LangGraph 单测 10/10 仍过；旧 `/api/ask` 和 35 题结果不动。

### 6.2 先建小测例，再报批付费联调

本报告**没有建题**，因此现在也不能编出「准确率提升 X%」。实现后先建并冻结（只写文件，不需 LLM）才有资格谈规模：

| 集合 | 建议最小内容 | 主要测什么 |
|---|---|---|
| M | 约 12–20 段两轮，含指代/省略、同一句里两个候选需要 clarify、用户纠正旧回答、切新话题的控制句 | resolved_question 是否正确，clarify 是否该出 |
| G | 约 25–40 条单轮：纯问候/感谢/对话管理、问候夹资料题、纯资料事实、需要澄清的指代句 | must-retrieve 漏检、greedy direct、gate 延迟 |
| R | 现有跨库 35 题（已有基线：120 calls、input 242,691 + output 8,908、预算价 ¥0.556646） | 任何原本必须检索的题不得被 gate direct；最终 rubric/引用不无故回退 |
| S | 小样从 M 抽若干段，看最终轮是否过原 rubric | 只评最终实答，和没有 memory 的旧系统同题比较才有意义 |

**建议 go/no-go 门槛**（应在看测试结果前写死；数字用 dev 选阈值，test 只汇报）：

- **安全硬门槛**：held-out must-retrieve 集和旧 35 题 `gate=direct` 的次数必须为 0；原「资料不足就拒答」的 expected_abstain 测试不得变成硬答；retrieval 引用 n_invalid=0。
- **澄清**：故意设计的歧义题正确澄清率 ≥80%，clear 的独立问句误澄清率 ≤20%（「嗯/那它呢」另行记）。
- **多轮**：M 的 resolved_question 经标注 gold 判断正确 ≥80%；无历史/新 thread 的效果应与旧链一致（不泄露前一 thread）。
- **价值**：最终轮 success 相对「同模型、无 memory 的基线」提高，且报告样本数而不是只报百分比；没有提高就如实说「memory 在当前 n 下未证明收益」，不写简历数字。
- **成本/延迟**：必须同时报 resolver 新增 calls/tokens/估计费用、gate 节省的 research calls、平均耗时和 P95；有更高成功但费用过高也要显示 trade-off，不藏在表后。

> 这些是预定验收线，不是结果。任何真实 LLM 联调（包括小规模）之前仍要按铁律单独报：做什么、题数、token/费用上限、预计耗时、验收指标，并等你明确批准。本轮没有发起。

---

## 7. 文件计划（建议实现，不代表已写）

| 文件（拟） | 职责 |
|---|---|
| `src/rag_service/chat_schemas.py` | ChatRequest/ChatResponse/ErrorResponse/frontdoor、GateDecision/Resolution Pydantic 模型，version chat.v1 |
| `src/rag_service/chat_gate.py` | Semantic Router 适配 + 本地校准/阈值 + 白名单 direct + 失败回退；不在 gate 内做 clarify |
| `src/rag_service/chat_agent.py` | ChatState、context_resolve、begin_turn/finalize、build_chat_graph；把 resolved_question 交给现有 research graph |
| `src/rag_service/chat_app.py` | 新 FastAPI app: `/api/chat`（P0）；`/api/chat/{thread_id}` 可选只读；lifespan 加载跨库 runtime；SQLite checkpointer |
| `tools/test_chat_agent_mock.py` | §6.1 的 mock 契约/续聊/澄清/gate/幂等/预算测试 |
| `tools/run_chat_eval.py` + `tools/evaluate_chat.py`（拟） | 之后小样多轮/混合流量评测，复用旧 evaluate 对 retrieve 轮 |
| 更新 docs | 本报告 notes/048；README 添加链路章节；记忆 §4.19/AGENTS。原 `research_agent.py`/`run_cross_research.py`/旧 `app.py` 不改 |

依赖：LangGraph/checkpointer 在项目 `.venv` 已装；**semantic-router 1.4.0 还未装（15 个基础依赖）**，安装和验证接口是后续步骤，需你同意后再做。不能写成「已经用了 Semantic Router」。

推荐顺序：**① 本报告定稿 → ② 零 API 实现 + mock test → ③ 本地 gate 校准/冻题 → ④ 报批后小规模真调用**。没有 ⑤ 自动续跑；Docker 跨库镜像/长期 Mem0 都是别的未批准阶段。

---

## 8. 面试可用说法与容易吹过头的坑

- **能写进简历的时机**：只有实现且 mock/小样已验之后，才可写「用 LangGraph messages/SQLite checkpointer 做 thread 多轮上下文；新增 context_resolve 与 Semantic Router 检索前门，区分 direct/clarify/retrieve」。**现在没有可写的提升数字**；不要写「已接入 Semantic Router」「已提升准确率」。
- 30 秒讲法：现象是 `ResearchState` 没有 messages，旧 `/api/ask` 的 thread_id 重入 409，所以「那它呢」无法独立成问；做法是外层 Chat Gateway，checkpointer 只负责存/取，LLM resolver 只补指代，本地 router 只决定能否省检索，原 planner/assess 核心不改；接口以 ChatResponse 的 route/status 暴露，研究 record 原样可评；风险是 gate 错挡资料题所以不确定一律 retrieve。
- 坑 1：说成「checkpointer 就是长期 Memory」→ 不是，它只是把同一 thread 的消息/状态存下来；跨会话记住用户偏好是 Mem0/LangMem 的事，没做也不接。
- 坑 2：把 clarify 做成 LangGraph interrupt → 不是人工审核；新 user message 就是下一轮，旧 HITL `/resume` 没改。
- 坑 3：让 LLM gate 直接答资料题 → 不行。direct 只限白名单打招呼/对话管理，模板直答且无引用。
- 坑 4：把上一轮 evidence 全塞进 resolver → token 爆炸且可能拿旧证据乱补；messages 只存面向用户文本，resolved_question 才进检索。
- 坑 5：预算只包 research → 漏算 resolver。必须同一 per-turn CostBudget，且估算价不是发票。
- 坑 6：跨库/多轮效果与旧 35 题不是同一分布；旧 35 题只有单轮，不能用来证明多轮提升。评测要先按 route/status 分流。
- 坑 7：SQLite 单机 demo 不吹并发/多 worker/持久化事务保证；interrupt 的持久化和这里的 thread memory 也不是同一件事。

**JD 关联：** 这对应 JD 高频的 **Agent Memory / 上下文管理、Agent Loop/工作流、LangGraph 与 Prompt、RAG 全链、检索前门/安全性、FastAPI 服务化、评测/badcase 回归**。回答时重点讲清三层分别解决什么、为什么 fail-safe 回退检索，而不是堆术语。

---

## 9. 待你确认的最小决定

1. **新增** `POST /api/chat`（8001，ChatRequest/ChatResponse chat.v1）和独立 SQLite，不动旧 `/api/ask`；可以吗？
2. direct 只限高置信纯问候/感谢/对话管理，**所有资料问答仍走 retrieve，没把握一律检索**；可以吗？
3. 先按本报告做零 API 的代码和 mock 测试；真模型联调、semantic-router 安装、建题/校准都留到后续按铁律另行报批。
