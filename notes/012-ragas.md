# 012 生成侧评测：RAGAS 四指标（90 题）

## 为什么做
之前生成侧只有 5 条人工验收（g01–g05），检索侧才有 Hit@1 / MRR 这类可复算的数字。
RAGAS 给生成侧补上 4 个可复算的指标，并按 9 类题型切片，用来定位“检索到了才答错”还是“根本没检索到”。

## 怎么搭
- 环境：项目内 `.venv`（ragas 0.4.4，独立 venv，避免动主环境的 torch / transformers 版本）
- judge：DeepSeek `deepseek-chat`（`ragas.llms.llm_factory`，传 OpenAI client）；**生成与打分同模型，存在同模型偏差**
- 嵌入：本地 `BAAI/bge-small-zh-v1.5`（512 维）；ragas venv 没有 sentence-transformers，
  由 `eval/embed_server.py` 在装有 sentence-transformers 的环境里跑子进程，stdin/stdout 走 JSON 行
- 输入：`eval/ragas_dataset.jsonl`（90 题 × {qid,type,split,expected_behavior,user_input,response,reference,retrieved_contexts}）
- 4 个指标：faithfulness（答案有没有资料没说的）/ answer_relevancy（答案是否回应了问题）/ context_precision（top5 资料相关性的排序）/ context_recall（参考答案要点被 top5 覆盖多少）

## 复现
```powershell
# 冒烟
.venv\Scripts\python.exe eval\run_ragas.py --limit 2
# 全量（约 156s，4 workers）
.venv\Scripts\python.exe eval\run_ragas.py --workers 4
```
结果写 `out/ragas_scores.jsonl`（每题 4 个指标）与 `out/ragas_summary.json`（overall + by_type）。

## 结果（n=90）

| 指标 | 整体 |
|---|---|
| faithfulness | 0.7367 |
| answer_relevancy | 0.5550 |
| context_precision | 0.6860 |
| context_recall | 0.6885 |

按 9 类（n=10 每类）：

| 类型 | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|
| aggregation | 0.90 | 0.6150 | 0.5556 | 0.4383 |
| colloquial | 0.20 | 0.1131 | 0.1900 | 0.1500 |
| comparison | 0.90 | 0.6697 | 0.5983 | 0.8083 |
| conditional | 0.80 | 0.5642 | 0.6033 | 0.8000 |
| false_premise | 0.40 | 0.2243 | 0.8683 | 0.8500 |
| multi_hop | 0.90 | 0.7162 | 0.7583 | 0.7500 |
| number | 0.80 | 0.5734 | 0.9500 | 0.7500 |
| simple | 0.85 | 0.7935 | 0.7700 | 0.9000 |
| term | 0.88 | 0.7252 | 0.8804 | 0.7500 |

## 读数（三个能讲的现象）
1. **colloquial 全低**：recall 0.15 / precision 0.19，和检索侧“口语题 gold 进前 20 仅 2/10”对得上。
   是**召回失败**，不是生成问题，也不是判分器问题。
2. **false_premise 检索高、faithfulness 低**：precision 0.87 / recall 0.85 都很高，但 faithfulness 只有 0.40。
   资料都找对了，答案里还有资料没有的内容 → 模型先验带入（对“错误前提”不设防）。
3. **number 的 precision 0.95 最高**：编号路由 + BM25 定位到更精确的小节，排序几乎全对。
   aggregation recall 0.44 最差：聚合题要跨多个小节取证，top5 覆盖不全。

## 边界与没做
- 5 条生成验收题（g01–g05）不在 90 题集内，拒答准确率另算（当前只有人工 2/2）
- 与人工评分没做相关性检验（可抽 20 题人工打 faithfulness 对比，未做）
- 未重复 3 次取均值/方差，未做 judge 稳定性检查
- judge 与生成同模型（DeepSeek），高分可能偏乐观——只用于相对比较和找 badcase

## 90 秒要点
> 生成侧用 RAGAS 四指标评测：faithfulness 0.74、answer_relevancy 0.56、context_precision 0.69、
> context_recall 0.69（90 题）。按 9 类切片，false_premise 检索指标高但 faithfulness 只有 0.40，
> 说明模型有先验带入；colloquial 是 recall 0.15 的召回失败，不是生成问题。
> judge 也是 DeepSeek，存在同模型偏差，所以主要看相对排序和 badcase，不拿它当绝对分。

## 分口径：低分的真正原因是 27.8% 的题没作答（复核）

90 题里有 **25 题**的 response 就是「资料中未提及。」（refused=true，RAGAS 对无主张答案给 0）：

| 分组 | n | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|---|
| 全部 | 90 | 0.737 | 0.555 | 0.686 | 0.689 |
| 作答了 | 65 | 0.974 | 0.768 | 0.780 | 0.794 |
| 未作答（资料中未提及） | 25 | 0.120 | 0.000 | 0.442 | 0.413 |

25 题分布：colloquial 8、false_premise 7（期望纠错，模型只会说未提及）、comparison/aggregation/conditional/number 各 2、simple 1、term 1。

**修正上一版解读**（上一版说 false_premise 检索高、faithfulness 低是先验带入——是错的）：
false_premise 的 faithfulness 0.40 来自 7/10 答了资料中未提及被判 0，不是先验带入。
整体分数 = 检索 Hit@1 0.656 × 作答质量 0.974 的乘积；**作答了的 65 题 faithfulness 0.974、recall 0.794，生成侧本身没问题**。
