# 020 异构语料检索评测（30 题：api / faq / report 各 10）

日期：2026-12-18

## 1. 设置
- 语料：清洗后 6719 块（api 1426 / faq 1943 / report 3350，178 个文档）
- 题集：`eval/questions_hetero_30.jsonl`，30 题（10/10/10），gold 为 chunk id（唯一一题多 gold：hf10 有 2 个）
- 脚本：`src/eval_hetero.py`（vector / bm25 / hybrid）→ `out/eval_hetero.json`
- 精排：bge-reranker-base，对 hybrid 候选池 top20 重排取 top5 → `out/eval_hetero_rerank.json`（临时脚本 `_hetero_rerank.py`，指标与主 json 同口径）

## 2. 结果（n=30，Hit@5 分母 30）

| 配置 | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|---|---|---|---|---|
| 纯向量 | 0.300 | 0.467 | 0.500 | 0.379 |
| 纯 BM25 | 0.267 | 0.567 | 0.567 | 0.406 |
| 混合 RRF | 0.367 | 0.567 | 0.633 | 0.482 |
| 混合 RRF + 精排 | 0.600 | 0.800 | 0.800 | 0.694 |

按 doc_type（混合 RRF → +精排，Hit@1 / Hit@5）：
| 类型 | n | 混合 Hit@1 | 混合 Hit@5 | +精排 Hit@1 | +精排 Hit@5 |
|---|---|---|---|---|---|
| api | 10 | 0.50 | 0.60 | 0.50 | 0.70 |
| faq | 10 | 0.30 | 0.50 | 0.60 | 0.80 |
| report | 10 | 0.30 | 0.80 | 0.70 | 0.90 |

## 3. 读数
- 和书（698 块）比，异构 6719 块上的绝对分更低：混合 Hit@1 0.367（书 90 题 0.5667）。原因：池子大 10 倍、英文文档 + 中文问题（跨语种）、FAQ/API 大量近重复段落。
- **精排是最大单点提升**：Hit@1 0.367→0.600（+23.3pp），Hit@5 0.633→0.800。
- 25/30 的 gold 已在 hybrid 候选池（top20）里，只是排在 6–17 位；所以瓶颈是**排序**，不是召回 → 精排正好对症。
- 精排后仍 miss 6 题：ha09 ha10 hf04 hf09 hr05（gold 不在 hybrid 候选池内）+ ha02（在候选里，被精排挤掉）。

## 4. 边界 / 待办
- n=30，每类 10 → 1 题 = 10pp；只能看方向，不能写进简历。计划扩到 60 题（每类 20）再定稿。
- gold 是单个 chunk：有的答案写在相邻 chunk（如 hf04 的 top1 就是带“computational graph using detach()”的另一段，ha03 的另一个文档 chunk 也写了 all-linear）→ 存在假阴性，需复核把等价 chunk 补进 gold。
- ha02 问“bias 三种值”，gold 原文写的是 “only the LoRA bias parameters”，没有 `lora_only` 这个字面 → 问法/答案词要改。
- 未做：扩 60 题、按 doc_type 的分类型小表进 README、git commit。
