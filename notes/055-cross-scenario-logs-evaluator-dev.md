# 055 · 全流程检索日志、8 类多轮开发集与逐环节评测（零 LLM API）

日期：2026-12-21 20:10（Asia/Shanghai）。状态：**代码、数据、evaluator 与本地验证已完成；尚未付费运行开发批，也没有最终验收批。本轮 LLM API 0 calls / 0 tokens / ¥0。**

## 1. 为什么做、规模怎么定

- 用户 m05579/m05582：这一组用来做项目最终验收；先拿 8 类、每类 3 个线程共 24 线程的 dev 小样定位问题，再出最终验收集：8 类 × 35 = 280 线程；最后接本地对话页让用户手测。总预算此前说 ≤¥10，但不能把一次批准挪给另一个批次。
- 旧两条 agent 输出只留最终 evidence 与每个检索事件的前 5 条 hit，拿不到精排前候选、精排后 top20、去重前 top-k。因此旧结果不能补算逐阶段指标；新运行才会写。
- 开发集是诊断集，不是最终成绩。24 线程、52 轮，其中 3 个明确澄清轮、6 个预期拒答轮、43 个应答题轮、3 个预期第 1 轮未覆盖完 gold 而下一轮补回的轮。

## 2. 本轮文件

- `src/rag_service/runtime.py:99`：`search_with_diagnostics(query, top_n)`；旧的 `search()` 行为仍是返回前 k 个 news 文档 id，供旧调用不变。
- `src/rag_service/cross_retrieval.py:59`：`SearchResults(list)` 仍是普通 list，额外带 `.diagnostics`；同时提供 book 路由、候选融合、精排、节去重后的各阶段 id。
- `src/rag_service/research_agent.py:132`：`RetrievalState.retrieval_events` 带 `operator.add`；`:298` 的 `retrieve_one` 把每条本地 subquery 的 `{collection, query, round, hits, error, diagnostics}` 放进事件；`:437` 的最终 record 带 `retrieval_events`。这条字段只用于评测与排查，**不送进 prompt**，不改变 planner、assess 或 answer 看到的文本。
- `tools/run_cross_scenarios.py`：逐轮 POST `/api/chat`，用共享的 CostBudget 硬上限，每轮 fsync 追加 JSONL，最后写带 evaluated summary；默认只验证，不建模型/客户端。
- `tools/evaluate_cross_scenarios.py`：离线逐轮、逐组评；见 §4。
- `tools/test_cross_scenario_dev_data.py`、`tools/test_cross_scenarios_eval.py`、`tools/test_retrieval_diagnostics.py`：本轮新增/补齐的零 API 检查。
- `data/cross_scenarios_v1_dev.jsonl`（24 线程/52 轮，sha256 `1acf4995536635f2bb5c475edbd4b32d2a1de8e7d029d3ab384118b52f0e0fff`，28896 B）；`data/cross_scenarios_v1_dev.design.json` 记录哈希、分组、评分口径、复用来源与边界。

## 3. 日志 schema

每个 `retrieval_events` 事件的 `diagnostics` 是新加的 v1 结构；`schema_version=1`。字段只含 id、排名、分数，不复制 chunk 正文。

- 顶层：`collection`、`route`、`top_k`、`n_pre_rerank`、`n_reranked`、`n_selected`。
- `pre_rerank[{pool_rank, raw_id, rrf, vector_rank, bm25_rank, vector_score, bm25_score, n_paths}]`：送进 Cross-Encoder 精排的候选并集；这是进入精排的候选池，不是整个资料库的全量。news 的 `vector_score`/`bm25_score` 可为空。
- `reranked[{rerank_rank, raw_id, pre_rank, rerank_score}]`：精排后的前 20（top20）。
- `selected[{rank, raw_id}]`：该 subquery 最终选到本轮 evidence 的 id；book 走完小节去重后最多 5，hetero/news 精排 top-k 后 5。

book 的顺序是：路由选候选 → 融合 → 精排 top20 → 小节去重 → 最终不超过 top_k；hetero 是路由/融合 → 精排 top20 → top_k；news 走原 MultiHopRuntime 找候选 → 精排 top20 → top_k。同文档不同检索可能返回同一 cid，合并 evidence 时按 cid 去重。**日志不改最终选中的证据顺序与内容。**（本题库其他方法未加的日志字段不补造。）

## 4. 逐环节 evaluator 怎么算

- 它读原始 `/api/chat` 结果 JSONL 和冻结数据集，不调模型。每个轮次输出 `base_pass`、`stage_pass`、`full_pass` 和分组聚合。
- `base_pass`：HTTP 200、route 与 status 符合预期；应答题通过确定性正则检查、非拒答且引用合法并有证据；预期拒答要求 `abstain=true` 且回答精确为 `INSUFFICIENT`；预期澄清要求有澄清文案、`research=null`、无引用、research 调用数为 0。
- 引用：从 answer 中的 `[collection:id]` 逐个抽出，检查都在该轮 evidence 的 cid 集合内，并与响应 citations 列表、research record 里的 n_refs/n_valid/n_unique 对得上；**只查存在性，不判语义支持。**
- `stage_pass`：拿到 `retrieval_events` 的 diagnostics 且 schema=1；检查 selected 的集合等于最终 evidence cid；事件 hits 的并集也等于最终 evidence；轮数一致；应答题 sufficient=true、stop_reason=sufficient、最终所有 gold cid 在 evidence；预期拒答题 sufficient=false、abstain=true、有检索有证据；预期 `expect_gap` 的轮次第 1 轮 gold coverage<1、轮数≥2、最终覆盖全部 gold。
- `full_pass`= `base_pass` 且（clarify 仍按上述规则，或 retrieve 的 `stage_pass`）。
- 逐阶段 gold coverage：`pre_rerank_coverage` 是精排前候选池覆盖的固定 gold cid 比例；`reranked_coverage` 是精排后 top20 的；`rerank_topk_coverage` 是精排后 top-k 的；`final_coverage` 是最终 evidence 的；`first_round_coverage` 是第 1 轮 selected 的。分母是该轮冻结的 gold_cids 条数。
- 同轮还记 `gold_hits_by_round`、`new_gold_by_round`、`multi_round`、`dedup_or_cut_gold`、`error_events`、`plan_coverage` 和 `missing_planned_collections`。
- 平均候选阶段 coverage 只对**应答题**算（43 轮）；预期拒答轮另看 `mean_abstain_final_context_coverage`。`base_pass` 与 `full_pass` 都输出轮与线程两个层级计数。

**边界**：answer 的正则 rubric 是事先写好的关键词/数值检查，不是语义裁判；gold_cids 是为了定位 stage 的固定证据，不枚举所有可能正确答案；对意图拒答题，gold 是参考上下文不是答案；这些题有部分来自已出过的旧题，不是盲测；每类 3 线程是 debug 样本，不能当最终准确率估计。

## 5. 本轮本地验证（全是本地）

| 检查 | 结果 |
|---|---|
| `tools/test_cross_scenario_dev_data.py` | PASS：24 线程/52 轮/8 组/哈希；clarify=3，abstain=6，gap_t1=3；无模型加载 |
| `tools/test_cross_scenarios_eval.py` | 26/26 assertions PASS |
| `tools/test_retrieval_diagnostics.py` | 4/4 PASS：各阶段、无正文、prompt 不含诊断、旧 plain-list search 空 diagnostics |
| `tools/test_cross_retrieval_smoke.py` | PASS：本地三库检索，加载 21.8s），无 LLM API |
| `tools/test_research_agent_mock.py` | 15/15 PASS |
| `tools/test_chat_agent_mock.py` | 项目 `.venv/Scripts/python.exe -B`：11 组 PASS |
| `tools/test_chat_pilot_helpers.py` | PASS |
| `tools/test_cross_budget_mock.py` | 17/17 PASS |
| `tools/run_cross_scenarios.py` 无 `--run` | exit0 VALIDATION ONLY：24 线程/52 轮；没有 results/summary/checkpoint 文件 |
| py_compile + git diff --check | exit0 |

**只读复核**：旧 v3 的真实 24 条 retrieve 响应，逐条从 answer 数出 inline 引用，与 record 的 n_refs 和 response.citations 去重集合一致，invalid=0。证明新 evaluator 的引用规则与已有真实响应字段一致，可拿来评判新运行；不是新模型的预测结果。

本轮曾修两处零 API 测试/评测器 bug：`abstain=True` 的测试 fixture 不该再挂答案正则；clarify 分支 `references_in_answer` 未初始化导致 UnboundLocalError。两处均修正且全套 26 assertions 通过。

## 6. 下一批：仅这 24 线程/52 轮的开发验证，仍需用户明确批准

- **做什么**：只跑 `data/cross_scenarios_v1_dev.jsonl` 的 8 类 × 3 线程 = 24 线程 / 52 轮，全部通过现有 `/api/chat` 网关走真实模型与本地模型。同配置：max_rounds=3、top_k=5、gate 用已校准 artifact；不重跑旧 35/旧 27 轮、不生成最终 280 题、不改 prompt/阈值。
- **预计规模和价格**：按旧 35（¥0.556646/35 条，均值 ¥0.015904/条）与 v3 27 轮（¥0.194420，均值 ¥0.0072/轮）的区间看，本轮 52 轮包含多轮补充/澄清/拒答，**预计约 ¥0.4–0.9**；整批共享 CostBudget 硬上限 **¥1.5**（代码默认 `--max-cost-cny 1.5`）。价目按 input¥2/百万 token、output¥8/百万 token 粗估，未计缓存、非发票。如果全用满估算上界，仍不足 ¥10 总预算的 15%。预算硬上限会阻止下一次调用并中止，不用超支换通过率。
- **预计耗时**：历史 v3 的 27 轮调用 wall57.9s、加载26.2s；旧35是140.6s、加载41s。本轮 52 轮、多轮检索上下更长，估约 2–5 分钟加模型加载约 40–60 秒（如无错误/HTTP 重试）。
- **验收**：先报本批是否 `run_clean`），再报 52 轮 base/full，8 组各线程和轮次通过，逐阶段 coverage、plan 选库覆盖、预期 3 个 gap 轮是否第2轮补回、3 个真歧义澄清、6 个拒答、错误/无效引用数、calls/input/output/token/预算价。**这些是开发诊断数字，不是最终验收成绩，也不能外推全用户准确率。** 失败保留记录并只做零 API 归因；修 bug 或重跑必须另行申报。
- **不混旧数据**：新输出五件套前缀 `out/cross_scenarios_v1_dev_`（results.jsonl、summary.json、checkpoints.sqlite3、-wal/-shm），runner 拒绝覆盖已有路径。旧 v3 和旧35 的结果不动。

## 7. 本轮花费

**LLM API 0 calls / 0 tokens / ¥0。** 只有本地模型检索 smoke 的 21.8 秒加载和本地测试。没有后台任务；没有付费调用；没有最终验收批结果。最终 8 类 × 35 = 280 线程留在开发批复盘以后另写独立新题、另报预算、另等批准。
