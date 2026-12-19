# 031 · 懒展开 Agent 实验：先给 top5 子块，不够再申请父节（2026-12-19 晚）

状态：实验做完，**未替换默认链路**（默认仍是单轮 top5 父节）。脚本：`src/agent_lazy.py`。

## 问题

- 基线（单轮直接给 top5 子块所属的全部父节）：dev 81 题，平均 input **3,136** token / 题，平均 output 75.1，coverage 0.9321，all_gold 74/81，RAGAS .9428/.7695/.9054/.9383。
- 想法：先只给 5 个子块（约 1,543 字，基线父节约 10,114 字），让模型判断证据够不够；不够就调用 `expand_section(nums=[...])` 拿对应父节全文，再回答一次（最多两轮）。
- 目标：把平均 input 降 20% 到 ≤2,509，质量不掉。

## 实现（src/agent_lazy.py）

- 第 1 轮：system = generate.SYSTEM_PROMPT（8 条规则，编号 1–5） + 第 9 条展开规则；user = 5 个子块 + 问题；带 `tools=[TOOL_SPEC]`（function `expand_section`，参数 `nums: integer[1..5]`）。
- 有 tool_calls：把 assistant message 原样回填，把对应 (doc_id, section) 的父节全文用 `[6]（section）...` 挂成 role=tool 内容，再追加 user 一句「直接回答，不要再调用工具」→ 第 2 轮不再给 tools。最多展开一次。
- 无 tool_calls → 第 1 轮答案即最终。
- 记录：rounds / expanded_nums / expanded / total_in / total_out / usages / coverage / all_gold / final_context_chars / refused / citations / latency_ms。
- 坑：一次 tool_call 的 nums 里传多个编号时，最初为每个编号各发一条 role=tool 消息（同一个 tool_call_id 多条）→ DeepSeek 400 `Messages with role 'tool' must be a response to a preceding message with 'tool_calls'`（hr12、hr20）。改成同一 tool_call_id 只回一条、内容把多个父节拼起来后通过。
- 另：第一版跑了 79/81，两条报错后把报错记录删掉重跑那 2 条补回，最终 81/81 无 error。

## 三版提示词（只有 EXTRA_RULE 不同）

- **v1 宽松**：『这些片段已经足以回答问题，直接作答；证据不足才调用 expand_section』。输出 `out/agent_lazy_dev.jsonl`。
- **v2 严格**：『只有完全能依据 5 段作答才直接答；只要不确定/被截断/要求列举比较/打算说资料中未提及，就必须展开』。输出 `out/agent_lazy_dev_v2.jsonl`。
- **v3 中等**：v1 + 『准备输出资料中未提及，不要直接拒答，先展开』+『问某个小节讲了什么/有哪些/有哪几种，若片段只是一部分，先展开』。输出 `out/agent_lazy_dev_v3.jsonl`。**目前 src/agent_lazy.py 里的 EXTRA_RULE 是 v3**。

## dev 81 题：成本 / 覆盖（同一个 6288 块语料、同一批 top5 子块）

| 配置 | 展开题数 | 平均 input | 平均 output | coverage@5 | all_gold | 拒答 |
|---|---:|---:|---:|---:|---:|---:|
| 基线：单轮 top5 父节 | — | 3,136 | 75.1 | 0.9321 | 74/81 | 1 |
| v1 宽松 gate | 11/81 | **1,505 (−52.0%)** | 84.7 | 0.7548 | 55/81 | 4 |
| v2 严格 gate | 74/81 | 3,815 (+21.7%) | 123.1 | 0.8951 | 71/81 | 2 |
| v3 中等 gate | 63/81 | 3,354 (+7.0%) | 119.5 | 0.8951 | 71/81 | 1 |

coverage@5 = top5 命中 gold chunk 的比例；all_gold = 全部 gold chunk 都被覆盖的题数。v2/v3 只测了覆盖和成本，没跑 RAGAS（成本已高于基线，直接淘汰）。

## v1 vs 基线的 RAGAS（dev 81，同一 judge=deepseek-chat，本地 bge-small 嵌入）

| 指标 | 基线 | v1 | Δ |
|---|---:|---:|---:|
| faithfulness | .9428 | .9072 | −.0356 |
| answer_relevancy | .7695 | .7403 | −.0292 |
| context_precision | .9054 | .7547 | −.1507 |
| context_recall | .9383 | .8728 | −.0655 |

（v1 的 retrieved_contexts = 初始 top5 子块 + 展开的父节块（去重）。）

## 读数

1. v1 省了 **52% input**（远好于 −20% 目标），但 coverage .7548、all_gold 55/81（基线 74/81），RAGAS 四项全掉 → 质量受损，**不是白捡的**。
2. 把 gate 收紧（v2/v3）→ 模型几乎全要展开，input 3,354–3,815 反而比基线高，coverage 也只有 .8951（仍低于 .9321）→ 没找到既省又稳的点。
3. 天花板：v1 有 24 道没展开且 coverage<1 的题（10 道展开题平均 input 3,070，未展开 1,259）。如果 gate 能精准只展开这 24 题，估算 81 题合计 121,917 + 24×(3,070−1,303) = 164,325 → 平均 **2,029（−35.3%）**，且 coverage 回基线 → 问题在『模型自己判断够不够』这个 gate，不在展开本身。
4. **决策：不用。** 默认链路保持单轮 top5 父节（coverage .9321）。懒展开留作负结果 / 下一步：把 gate 换成更可靠的信号（例如规则按题型、先答未完再补检、自检+重试）。

## 文件

- 代码：`src/agent_lazy.py`；`eval/build_agent_lazy_ragas_dataset.py`（把 dev 结果拼 RAGAS 输入：context=最终证据块 union）；`eval/run_ragas_agent_lazy_dev.py`（.venv 里跑 RAGAS；--out/--sum 写项目根再拷回 out，是因为 .venv 对 out 目录没写权限）。
- 数据：`eval/ragas_dataset_agent_lazy_dev.jsonl`；out/agent_lazy_dev{,_v2,_v3}.jsonl；out/ragas_agent_lazy_dev_scores.jsonl / _summary.json。
- `.gitignore` 忽略 out/（结果文件没进 git）。

## 复现

- 用 minimind 环境：`python src/agent_lazy.py --split dev --workers 4 --out out/agent_lazy_dev_v3.jsonl`（当前源码= v3 规则）。
- RAGAS：先 `python eval/build_agent_lazy_ragas_dataset.py`（写 dev 的 ragas 输入，必须对 v1 输出：它读 out/agent_lazy_dev.jsonl），再 `.venv\Scripts\python.exe eval\run_ragas_agent_lazy_dev.py --workers 4 --out _ragas_agent_lazy_dev_scores.jsonl --sum _ragas_agent_lazy_dev_summary.json`。
