# 046 · Agentic RAG 增项与现有环节的重叠复查（2026-12-21，m03361）

> 触发：用户 m03361「再检查一遍这些要增加的有没有和已有的环节重叠」。只读源码 + 写文档；**LLM API 0 calls / 0 tokens / ¥0**，未改运行代码，未建题，未重跑。
> 本文件更正 `notes/045-agentic-rag-stage-report.md` 中「dual 只是近义改写、缺候选术语 + 多路查询 + RRF」的失准说法，并把 045 的四个环节按真实既有实现去重。

## 1. 一句话结论

上一版列的 **P0-B 大半已在 `planner` / `dual`，P1-D 与 `assess` 完全同位置，P1-C 的 `clarify` 与 P0-A 重叠**。真正仍缺的行为只有：① 用户侧多轮上下文与澄清（**不是**现有 `human_review` 那种审核人确认）；② 检索前判断「要不要检索 / 直接答 / 拒绝」。术语候选与 `assess` 校准是**原地升级**，不应新增平行节点。

## 2. 先分清三条实际调用路径

| 路径 | 实际入口 | 已有什么 | 没有什么 |
|---|---|---|---|
| 旧单书中问答 | `src/ask.py:43-65` → `hybrid.route_candidates(..., route=True)` | 默认 route 只做 `is_number_query` → BM25，否则 hybrid；可选精排/节去重 | **默认 ask 不调用 LLM router 或 rewrite**；没有 assess |
| 旧90题评价链 | `src/hybrid.py:1091` 附近、`tools/eval_book_bge_m3_ab.py` | 三动作 LLM router（`single_bm25` / `dual` / `original`）、dual 改写 + 术语、RRF；旧 90 题表有数字 | 不接跨库 Agent；router 动作都仍检索 |
| 跨库 Research Agent | `src/rag_service/research_agent.py`，runner `tools/run_cross_research.py:142-156` | LLM planner → LangGraph Send 并行 → merge → assess 重查 ≤3 轮 → answer → finalize；单轮问题 | 没有 `messages` / 对话历史入参，没有用户澄清；runner 没传 checkpointer；没用旧 router/dual |

补充：现有 FastAPI（`src/rag_service/app.py:99-103`）和 SQLite checkpointer / `interrupt` 是 **MultiHop v2 图**的，不是跨库 Research Agent 的；v2 的 `human_review` 在 gap_check 后由审核人选 continue/edit_query/stop，**不是**向用户反问缺的指代。把机制拿去用要做适配，不是零成本已接通。

## 3. 逐项对照

| 原提议 | 已有的真实代码 | 重叠判断 | 复查后的动作 |
|---|---|---|---|
| **P0-A** `context_resolve + clarify` | 跨库 `ResearchState`（`research_agent.py:113-133`）无 messages/history/resolved；`_history_lines:202-205` 只是旧检索 query；`make_initial_state` 只有 question/qid/max_rounds；`run_cross_research.py:149-156` 每次一个 question。v2 的 `human_review` 是审核者，不是用户补充 | **缺**（行为不重叠） | 真新增。只复用中断/持久化机制；需另造跨库图状态（最近几轮对话、resolved query、missing slot）与澄清出口，不能宣布已有 |
| **P0-B** `query_plan` / 术语恢复 / 候选查询 | 跨库 `PLAN_SYSTEM`（48-62）已是 LLM JSON：输出 intent + 1–3 条按 collection 分的 subqueries；规则含复合题拆分、后续线索、用库内语言、保留术语、自包含 ≤300字。`planner:236-260`、`_clean_query_list:164-184`、`_make_plan_fallback:223-225`；`assess:314-353` 每次还生成 1–2 next_queries。旧 `decompose.py:21-60` 早做「A和B」拆两条，仅 `hybrid.py:615-641` 的旧评价分支用 | **大部分重叠**；拆解/多查询不是新功能 | 不新建 generic decomposition/multi-query 节点。若还有缺口，只升级现有 planner / dual：**带不确定度/置信度的 possible_terms 多候选，且真正接进跨库** |
| **P1-C** `retrieval_gate` | 三条路径的所有出口都仍去召回；跨库 planner fallback 也是三库各一条 query；`assess` 在检索后；`merge_evidence:306-311` 无证据仍 answer；answer prompt（98-99）只在没 evidence 时 INSUFFICIENT。v2 `mh_agent_loop_v2_langgraph.py:268-277 query_gate` 只是检查 pending_query 非空/重复/max，不是要不要检索的 gate | **缺**；但它的 clarify 出口与 P0-A 重叠 | 只保留一个前门判官/一次结构化调用统一输出 `action = retrieve \| direct \| clarify \| out_of_scope`；不要在 P0-A 和 P1-C 各判一次、互相冲突 |
| **P1-D** `evidence_grader + corrective retry` | 跨库 `assess`（69-90、314-353）已经是每轮 merge 后、answer 前看 question+全部 evidence → sufficient/missing/next_queries → 再搜，最多 3 轮；v2 还有 gap_check/claim_check/skeptic_check（另一条 MultiHop 图） | **完全同位置**，不能再加第二判官 | 只把现有 assess 的 schema/prompt/校准升级（逐子问题/claim 的 supported/partial/missing + 证据 id）；重试仍走现有的 next_queries → Send |

## 4. 关于 dual 的纠正（上一版报告写错）

- `src/rewrite.py:52-56` 的 `PROMPT_DUAL` 已输出 JSON：`sentence` + `terms`；不是「只改同义句、没有术语」。
- `src/hybrid.py:583-599` 的旧 90 题评价路径：第二路=改写句的向量召回 + terms 的 BM25；`build_candidates(..., bm25_query=d_terms or d_text)`，`fuse_ranked([candidates, pool2])` 与原句路做 **RRF**。所以「候选术语 + 多路查询 + RRF」这个组合已有，只是**术语不是带置信度/多候选，且没有接进跨库 Agent**。
- 证据：README:58（dual 说明）、:88-89（dual / dual+RD）、:119（dual-no-terms 对照）、:188-189（运行命令）。之前报告 045 里把它写成缺 RRF 属于范围判错，已在该文件加勘误指向本文件。
- `src/router.py:40-51` 的 LLM prompt 早已说「题面没给可检索术语、只靠含糊描述时要先猜术语改写成 dual」；`ACTIONS = single_bm25 / dual / original` 只决定怎样检索，不含 direct/拒答。且它只在旧评价路，**不在默认 `ask.py`**。

## 5. 去重后的改动清单（未实现，待定顺序）

1. **真正新增：用户侧语境 + 澄清**。输入当前问题 + 最近 N 轮对话；指代不明/缺约束 → 具体反问，不检索；用户补充后同一 thread resume。必须真接跨库图，现有 v2 checkpointer 只有机制可借。
2. **真正新增：检索前门**。一个拥有权的 LLM JSON 判 `retrieve/direct/clarify/out_of_scope`；书内事实题必须 retrieve+引用；问候/纯闲聊才 direct；超范围说有范围限制；不确定 fallback retrieve。clarify 只由这一个节点出。
3. **升级现有 `planner`，不是新节点**：保留 1–3 条 collection-specific 子查询；把术语需求做成带不确定性的 `possible_terms`，下游以向量改写句 + 术语 BM25/RRF 接进跨库。旧 dual 的 prompt/代码可借，但不调用两次 router。
4. **升级现有 `assess`，不是新节点**：逐子问题/claim 判 supported/partial/missing，报 false-pass/false-stop；仍由 suff/重试上限控制。
5. 一种减少重复调用的接线：把 1、2 和现有 planner 的查询生成合进**一次**前置结构化 LLM 调用，让现有 planner 节点被扩成前端节点（`action` 非 retrieve 就跳过 Send）；**不是**再在 planner 前塞一个独立 gate，再让 planner 重复判一次。若为了单因素消融拆开，也要先明确哪个节点拥有 clarify 与 query_plan 的最终决定权。
6. **不加**：通用 Decomposition 新节点、第二 evidence_grader、答案后逐句 claim-checker、HyDE / Step-back / HyPE。

## 6. 证据边界

- 只读代码与文档；无 LLM API、无模型加载/评测、无实验新数字。行号以 2026-12-21 中午的当前文件为准。
- 这不是说「已有 planner 一定好」：主20题 18 可答题全第1轮 sufficient，多轮反馈收益尚未受控证明；assess 有过度自信（v2 213 done_verified 只有 88 Coverage=1）。所以校准 assess 是升级动机，不是重复建设理由。
