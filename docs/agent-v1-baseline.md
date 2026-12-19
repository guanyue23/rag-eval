# Agent v1 Baseline 冻结（2026-12-19）

> **2026-12-19 表头修复后注**：本文件是 6719 块时的冻结快照。表头修复后语料 6288 块、baseline 数字已变（m3+精排 Hit@1 .5926 / Hit@5 .8296 / MRR .6841），见 notes/029 与 README §15。

本轮目标：在现有 rag-eval 检索链路上加最小 Agent Loop（search_kb / read_section，最多 4 步），用同一套 135 题做「单轮 vs Agent」A/B。本文件记录开工前的冻结基线；A/B 期间不改数据、不改评测题、不调 test。

## 版本与数据

- git HEAD：`099297c`（Add hetero 135 top5 parent-context generation and RAGAS evaluation）
- 题集：`eval/questions_hetero_135.jsonl` · 135 题 · 9 题型 × 15 · api / faq / report 各 45
- 切分：dev 81 / test 54（仅 dev 调 prompt；test 只看一次）
- 语料：`out/hetero_chunks.jsonl` 6719 块 · 178 文档；`out/hetero_embeddings_bge-m3.npy` 6719×1024
- 检索配置：bge-m3 dense + BM25(k1=1.2, b=0.75) → RRF(k=60) → bge-reranker-base(20→5) → 节去重 → top5 child → 扩为所在父节（small-to-big）

## 单轮 baseline（135 题，top5 父节整段喂生成）

| 指标 | 全量 | dev 81 | test 54 |
|---|---:|---:|---:|
| chunk Hit@1 | 0.5926 | 0.5556 | 0.6481 |
| chunk Hit@5 | 0.8370 | 0.8025 | 0.8889 |
| chunk MRR@5 | 0.6878 | — | — |
| 父节级 Hit@5（section_hit@5） | **0.9704（131/135）** | 0.9506 | 1.0000 |
| expanded_coverage@5 | 0.9457 | — | — |
| all_gold_expanded@5 | 0.9259 | — | — |
| 平均父节数 | 2.59 | — | — |
| 平均上下文（dataset context_chars） | 10444 | — | — |

- 4 道未命中：ha11（semantic, api）、ha41（number, api）、hr17（comparison, report）、hr22（comparison, report）
- 生成：135/135 成功，refused=1（ha11），no_citation=0

## RAGAS（135 题，同上下文）

| 指标 | 全量 | dev 81 | test 54 |
|---|---:|---:|---:|
| faithfulness | 0.9602 | 0.9536 | 0.9702 |
| answer_relevancy | 0.7764 | 0.7766 | 0.7761 |
| context_precision | 0.9116 | 0.8900 | 0.9439 |
| context_recall | 0.9500 | 0.9270 | 0.9846 |

> hr08 faithfulness 因 judge max_tokens 截断为 null，重试 max_tokens=8192 补为 1.0；1 题拒答记 0；silver reference 为 gold chunks 自动生成。

## 冻结文件（sha256 前 16 位）

| 文件 | sha256[0:16] | bytes |
|---|---|---:|
| eval/questions_hetero_135.jsonl | 0875069c0f398df6 | 47213 |
| out/hetero_135_parent_dataset.jsonl | ba8c94edab293fa6 | 1559367 |
| out/hetero_135_parent_answers.jsonl | 3a036c569ccde5fe | 133994 |
| out/eval_hetero_135_parent_child.json | 3fda7165003c6a39 | 418002 |
| out/ragas_hetero_parent_summary.json | 4cf29781b75d0ec9 | 2726 |
| out/hetero_embeddings_bge-m3.npy | 105c827cfb34b651 | 27521152 |
| out/hetero_chunks.jsonl | b5a0c9a632a34bf1 | 5638750 |

## 纪律

1. A = 单轮 top5 父节（本文件）；B = Agent v1：第一轮上下文与 A 完全一致，才允许进入工具循环。
2. 主指标：最终证据 gold 覆盖 + 答案正确率（LLM judge 对照 silver reference）；辅：步数、tool calls、tokens、延迟。
3. 只调 dev；test 54 只在最后跑一次。
4. 单题最多 4 步；先 --limit 5 看 usage 再全量；没涨也如实写 notes。
