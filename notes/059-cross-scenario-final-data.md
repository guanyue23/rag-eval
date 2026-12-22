# 059 跨场景最终验收集：8 组 × 35 线程（零 API 准备；待明确批准）

> 2026-12-21。用户 m06623 要求不再重跑开发集、不再继续改提示词，直接准备最终验收批。本文只记录数据编写、运行脚本标记和本地校验；**LLM API0 次调用 / 0 token/ ¥0**。此前唯一真实跨场景开发批仍为 ¥0.677548；最终 280 批尚未调用模型、没有结果。

## 1. 冻结文件与范围

- 数据：`data/cross_scenarios_v1_final.jsonl`；331,749 字节；280 行线程 / 595 轮；UTF-8 JSONL；sha256 `4bf63a08e5d423b46b2fb098101f882b2971dad25c05d391b943c0741187766e`。
- 说明：`data/cross_scenarios_v1_final.design.json`；sha256 `9d4083e6a22d0f9088d5667d629fa4fd00f17a658c7095998f9edc2952574165`。
- 8 组各 35 线程；除 true_ambiguity 每条 3 轮外，其余每组每条 2 轮。线程编号与消息文本同开发集 `data/cross_scenarios_v1_dev_v2.jsonl` 交集均为 0。

| 组名（含义） | 线程 | 轮 | 期望 |
|---|---:|---:|---|
| clear_reference | 35 | 70 | 先讲一个对象，再追问其属性；两轮都完成检索并回答 |
| true_ambiguity | 35 | 105 | t1 列两个候选，t2 问单数指代、要求澄清且不检索，t3 用户指定对象后完成回答 |
| cross_turn_synthesis | 35 | 70 | t1 查原始数值，t2 用上一轮数值作指定计算或比较，再给引用 |
| parallel_two_source | 35 | 70 | 同一轮问两个相互独立的事实，需 book + hetero，或两库另有组合 |
| bridge_two_source | 35 | 70 | 一库事实给出中间对象，再去另一库查它的属性；t2 在 t1 延续所查实体 |
| three_source | 35 | 70 | 同一轮需教材、技术资料、新闻三库证据，答案用三条引用支撑 |
| gap_second_round | 35 | 70 | t1 标 expect_gap，t2 问上一轮答案对象的新事实 |
| insufficient_abstain | 35 | 70 | t1、t2 均 expected_abstain |

- 合计预期：clarify35 轮（仅 true_ambiguity 的 t2），abstain70 轮（仅 insufficient_abstain），answerable490 轮，expect_gap 35 轮（仅 gap_second_round 的 t1）。
- 字段沿用开发集：thread 有 thread_id / group / scenario / turns；turn 有 turn_id / message / expect。expect 含 status / route / expected_abstain / required_collections / gold_cids / checks；按组可有 anchor_any / clarification_any / expect_gap。
- `insufficient_abstain` 的 t1、t2 都是 status=completed、route=retrieve、expected_abstain=true、checks=[]，各留相关但未给出所问精确值的锚点证据块。没有「并简述」措辞；检查要 response.abstain 与 record 的 sufficient=false、abstain=true 且最终文本为精确 INSUFFICIENT。

## 2. 题目来源与必须写明的边界

- 非随机抽取；由本地三套语料块和人工检查规则拼成新的多轮问题。部分事实关系、块编号或其组合已在开发集、旧 20/15 条试点、旧 90/135/2255 题库暴露过；**不宣称是盲测集，也不把本轮结果叫泛化准确率估计**。
- gap_second_round 的 35 个情形改编自旧 MultiHop 题库中此前 initial_coverage<1、final_coverage=1 的案例；部分带 Google 推断链。expect_gap 继承旧流程的标签，尚未证明当前跨库规划首轮仍会缺证，或第二轮一定能补到。最终报告必须逐条看实际首轮覆盖与补到情况。
- insufficient_abstain 是对本地已选段落的预期：题面问精确耗时、最终准确率百分数、参数量、融资额等，而锚点段没有给这些数字。尚未逐段证明所有三套资料的所有块都绝对没有这个数字；预期拒答标签可能被真实模型回答击败，这要算失败或待复核，不能先改数据。
- gold_cids 是固定标准证据块，不是所有可接受证据的穷举；尤其拒答轮的 gold 是相关上下文而不是答案证据。any_regex 只是确定性检查，引用检查只证明编号出现在本轮证据中；二者都不判断语义正确或引用是否真的支持句子。

## 3. 本地验证（没有加载模型、没有调用接口）

- 新 `tools/test_cross_scenario_final_data.py` 通过，输出 `FINAL SCENARIO DATA TESTS PASSED`。检查 sha256、280 线程 / 595 轮、8 组各 35、轮数与线程编号唯一、expect 字段及 route/status 一致、clarify 的字段/无 gold、gold 前缀属于要求的库且编号存在于三套输出块文件、全部正则能编译、35 clarify / 70 abstain / 35 expect_gap、gap 仅在 t1、clarify 仅在 t2、拒答检查无 「并简述」。
- 旧 `tools/test_cross_scenario_dev_data.py` 通过，开发集哈希未变；`py_compile` 通过。
- `tools/run_cross_scenarios.py` 新增 `--phase final`（标记最终批；默认仍为 dev），summary 记录 phase=final 和原文说明「Frozen final acceptance batch; one run, no prompt or threshold tuning」。其余调用逻辑、提示词、阈值、`top_k=5`、`max_rounds=3` 未改。本次用主 Python `-B` 做 validation-only，显式给 `--phase final --dataset data/cross_scenarios_v1_final.jsonl` 和最终输出路径（`out/cross_scenarios_v1_final_results.jsonl`、`out/cross_scenarios_v1_final_summary.json`、`out/cross_scenarios_v1_final_checkpoints.sqlite3`），加 `--max-cost-cny 9.0 --max-rounds 3 --top-k 5 --device cuda --gate-device cpu`；返回 0，打印 280/595、8 组各 35、max cost CNY 9.0 与 `VALIDATION ONLY: no API called. Pass --run to execute this frozen dataset.`。没有生成这几个最终输出文件。若不带最终输出路径，默认指向开发结果并因拒绝覆盖已有文件退出 2；该次尝试也没有调用接口或改数据。
- 在此之前开发批的回归仍有效：本批没有改 `evaluate_cross_scenarios.py`（评估器）或 `research_agent.py`（研究流程），仍用现有按轮基础/阶段/完整通过与阶段检索诊断。

## 4. 建议的最终验收口径与成本（尚未批准运行）

**范围的请求**：仅此 280 线程 / 595 轮一次，走 Chat Gateway 现有流程，使用和最近已跑开发批相同的模型、gate 与阈值；`--max-rounds 3 --top-k 5 --device cuda --gate-device cpu --max-cost-cny 9.0`。不重跑旧 35、旧 27、开发集；不自动续跑；运行后不再调提示词/阈值/题面。

**预计成本与时间**：用开发批实际每组每轮花费外推 70 轮。预计 input 约 3,374,470、output 约 132,283，合计约 3,506,753 token；按输入 ¥2/百万 token + 输出 ¥8/百万 token 粗估 **¥7.81**，给区间 **¥7.0–8.6**。建议硬上限（最多可花的预算价）**¥9.0**；此前开发批已花 ¥0.677548，两者合计封顶 ¥9.677548，仍在用户阶段预算 ¥10 内，余下至多 ¥0.322452 留给之后手测。预计串行 20–35 分钟，另加模型加载；是预算价估，不是发票，未计缓存折扣。

| 组（含义） | 相对开发批的花费外推 / ¥ |
|---|---:|
| clear_reference | 0.5399 |
| true_ambiguity | 0.6251 |
| cross_turn_synthesis | 0.5851 |
| parallel_two_source | 0.7930 |
| bridge_two_source | 0.8377 |
| three_source | 1.1700 |
| gap_second_round | 1.7285 |
| insufficient_abstain | 1.5279 |
| 合计 | 7.8072 |

**执行验收**：595/595 次 POST /api/chat（聊天接口）返回 HTTP 200（成功）；280/280 线程读回（GET 取回检查和原响应一致）一致；invalid_refs0；无预算 blocked/aborted；请求数与最终 usage/预算价/耗时照实报告。

**质量读数**：逐组与逐线程报 base_pass、stage_pass 与 full_pass。stage_pass 只对这 560 个 retrieve 轮统计，35 个 clarify 轮不适用；base/full 仍覆盖全部 595 轮。另报每组 clarify/abstain 命中、35 条 gap 的实际首轮 → 最终覆盖与是否第二轮补到、每题每轮的 pre-rerank→ top20→ top-k→ final 四段覆盖、平均轮数/调用数、各工具/阶段错误。**这些是确定性检查与固定 gold 覆盖，不是语义准确率；不预设质量分数一定过，也不挑题。**

## 5. 当前结论

零 API 的准备已完成并冻结；**尚未批准、尚未执行最终 280**。等用户明确批准上面这一次配置（数据哈希、595 轮、硬上限 ¥9.0）后只跑一次并即时报实际 usage 与费用；之后再做本地手测对话页（不计分）。
