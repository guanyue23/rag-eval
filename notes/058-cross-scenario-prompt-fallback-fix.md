# 058 跨场景开发集剩余失败的零 API 修正：提示词与来源补搜（2026-12-21 20:41）

> 背景：用户 m06360「那就继续吧」。上批付费开发验证仍只记 ¥0.677548，本轮 LLM API0 次调用 / 0 token/ ¥0；没有新的模型回答，不能把本地测试或旧结果叫做新成绩。

## 1. 只读回看 checkpoint

- `out/cross_scenarios_v1_dev_checkpoints.sqlite3`：798 个检查点、3928 次写入。`dev_gap_02.t1` 的线程是 `chat-270cf23e24a14f92be96`，有 36 个状态。项目 `.venv` 的 sqlite 查询报 `sqlite3.OperationalError: unable to open database file`；用主 Python 的 sqlite3 读 BLOB，把 `.venv/Lib/site-packages` 临时加到 sys.path 后用 `SqliteSaver.serde.loads_typed` 能解开。
- `dev_gap_02.t1` 第 1 轮 plan 只发 1 条 news 查询：「Fortune TechCrunch Silicon Valley figure backing teen AI startup OpenAI board transparency controversy」。第 1 轮 assess 返回 `sufficient=false`、`n_model_next=1`，同时旧 `_source_fallback_queries`（来源补搜函数）把原问题发往 book、hetero；checkpoint 的 pending 只剩这两条，模型原本那条下一轮候选没有写入记录，文字无法还原。
- 第 2 轮 book、hetero 检索没给到 gold。第 2 轮 assess 后，模型自己写了 2 条 news 查询：「Silicon Valley investor backs teenager AI startup Fortune TechCrunch」「Sam Altman teen AI startup investment backing」。第 3 轮检索到 `news:d011_c001`，随后 sufficient=true。
- 这说明旧 fallback 挤掉了一个可能有用的模型候选、浪费了一轮；但没有重跑，不能证明去掉 fallback 后第 2 轮一定命中。旧记录只保存 `n_model_next` 计数，没有保存被覆盖的候选原文。

### 六条旧 `auto_source_fallback` 记录的 cue 核对

以下用图实际收到的 `research.question`，即 chat 改写后的 `resolved_question`，执行新 `_explicit_source_cues`（显式来源线索函数）。

| 轮次 | assess 轮 | 本轮之前已搜索库 | 显式来源线索 | 旧自动补搜库 | 新规则是否还补 |
| --- | ---: | --- | --- | --- | --- |
| dev_bridge_02.t1 | 2 | book, news | book, news | hetero | 否（未搜库中无显式线索） |
| dev_gap_01.t1 | 1 | news | news | book, hetero | 否 |
| dev_gap_02.t1 | 1 | news | news | book, hetero | 否 |
| dev_abstain_02.t1 | 1 | news | news | book, hetero | 否 |
| dev_gap_03.t2 | 1 | news | news | book, hetero | 否 |
| dev_abstain_01.t2 | 1 | book | book | hetero, news | 否 |

- 六条都被新的显式线索过滤掉，也就是在这份 dev 上不会再触发来源补搜。无显式线索的问句仍可能触发；`test_source_fallback_switches_to_untried_book` 保留这一合同。

## 2. 改了哪些运行代码（只改 `src/rag_service/research_agent.py` 及 mock 测试）

- `PLAN_SYSTEM`：题面显式点名书/章节或带日期新闻来源时，子查询要覆盖每个被点名且给出所需事实的来源；不要只因主要实体像新闻就漏掉它。
- `ASSESS_SYSTEM`：证据给出的公式和数字可计算出的结果也算支持，不要求结果逐字出现；但问题要精确数量、数值、日期或百分比时，`around 45` 一类近似值或相关值不够；缺精确值必须 `sufficient=false`。
- `ANSWER_SYSTEM`：出处名称和题面背景前提只当上下文，不当作还必须单独引用的待证事实；若证据支持所问事实就回答；可用证据明示的公式和数字做简单计算并引用该证据；改写措辞不同或没重复题面前提时不要输出 `INSUFFICIENT`；只有证据不支持所问答案才用 `INSUFFICIENT`。
- 新增 `_explicit_source_cues(question: str) -> set[str]`（约 270-280 行，纯本地正则表达式）：书名号/「第 N 章节」/教材等词→book；API、文档、函数、参数、默认等→hetero；TechCrunch、The Age、Fortune、新闻、报道、媒体等→news。`2015 年的 ResNet 错误率是多少，rsLoRA 又改了什么？` 返回空集。
- `_source_fallback_queries(question, all_queries, candidates, limit=MAX_NEXT_QUERIES)`（约 236-267 行）现在：如已有候选去未搜库→原样返回；若有显式 cues，把「未搜库」再限制为 cues 中点名的库，交集为空→原样返回模型候选；有可补的未搜库时，保留模型第一条候选，只用剩余槽位（最多 `limit - 1` 条）补一条或两条原问题查询，不再把补搜放到模型候选前面或挤掉首条。`limit` 默认 `MAX_NEXT_QUERIES` 为 2。
- `tools/test_research_agent_mock.py`（模拟接口测试）：更新补搜顺序预期；新增 `test_source_fallback_respects_explicit_source_and_keeps_model_query`、`test_source_cue_prompt_rules_are_present`、`test_explicit_news_source_suppresses_fallback_in_graph`。
- 未改：`top_k=5`（每库取回前 5 条）、`max_rounds=3`（最多 3 轮检索）、证据选择、评估器（evaluator）、runner、问题数据、旧回答与旧结果、阈值、模型或价格。

## 3. 本轮零 API 验证

- 主 Python `-B tools/test_research_agent_mock.py`：**RESEARCH AGENT MOCK TESTS PASSED: 18/18**（原 15 项 + 3 项）。`py_compile research_agent.py` 通过。
- 回归：`test_cross_scenario_dev_data.py` 通过（v1 数据 sha256 `1acf4995…0e0fff`）；`test_cross_scenarios_eval.py` 26 条断言通过；`test_cross_scenarios_v2_corrections.py` 通过；`test_retrieval_diagnostics.py` 4/4；`test_cross_budget_mock.py` 17/17；`test_chat_pilot_helpers.py` 通过；`test_chat_agent_mock.py` 在项目 `.venv` 的 Python 下 11 组通过（主环境没有 `langchain_core`，不是模型/代码错误；标准错误有预期内的 missing indextraceback）。
- 只读核对六个历史 fallback 轮次：`research.question` 的 cue 均与它们当时未搜库不相交，按新逻辑不会补搜；这是对旧记录的静态核对，不是新模型运行。
- 源代码 sha256：`src/rag_service/research_agent.py` `8f79ee92856b06ed5cd714e02c8f3b63380f46cb328e39ca8d2b19538bc7d946`；`tools/test_research_agent_mock.py` `49fd024d158bbfee08fae493f2f4d7fe0ad5b676c04527282373d5c53390a84f4`。

## 4. 尚未证明什么、下一批待用户批准

- 本轮只改代码并通过本地模拟测试，**没有新答案、没有新通过率**。上一轮原跑 ¥0.677548、离线同回答重评 44/52 仍是唯一 dev 数字；改后是否减少失败必须另批重跑才知道，不能把 mock 18/18 当作 agent 正确率。
- 下一步建议（尚未获得批准）：只重跑 `data/cross_scenarios_v1_dev_v2.jsonl` 的 24 线程 / 52 轮，同一 chat 入口、模型、gate、max_rounds=3、top_k=5；不重跑旧 35 / 旧 27，不跑最终 8×35=280。上批实测 191 次调用、input 292,634 + output 11,535 token、¥0.677548；提示词加长后预计本轮约 ¥0.7–1.1，共享硬上限仍设 **¥1.5**，2–5 分钟调用 + 约 40–60 秒加载。
- 验收：52/52 请求成功、24/24 线程读回一致、无效引用 0、无超预算；报告同 v2 数据下轮基础 / 阶段 / 完整通过数及分组、三条 gap 是否补到、拒答和 clarify 情况；和上一批 44/52 相比只作同数据改提示词前后观察，不是随机对照，不能外推。若低于上限不自动二次重跑，另报。
- 仍未处理：`dev_gap_03.t1` 的早停 / yes 正则过松 / 替代 gold 争议没有改；`top_k=6` 没做；最终 280 题还没写；本地手测页还没接。
