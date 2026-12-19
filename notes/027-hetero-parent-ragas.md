# 027 异构 135 题：top5 父节上下文 → DeepSeek 生成 → RAGAS 四指标

2026-12-19。接 026 的 small-to-big 落地：用 top5 子块所在父节的整节文本做上下文，让模型带 [n] 引用作答，再跑 RAGAS。

## 链路（5 个新脚本）

- `eval/build_hetero_parent_dataset.py` → `out/hetero_135_parent_dataset.jsonl`：读 135 题 + bge-m3 hybrid+rerank 的 top5 子块，按 (doc_id, section) 展开成父节（整节全部 chunk，按 chunk_index 拼接），contexts = 每个父节一段。字段 qid/split/type/doc_type/question/gold_chunks/top5/parent_sections[{doc_id,section,chars,chunks}]/contexts/n_parents/context_chars。
- `eval/gen_hetero_parent_answers.py` → `out/hetero_135_parent_answers.jsonl`：每个父节编号 `[i] （section）\n正文`；系统提示用 generate.SYSTEM_PROMPT（把 [1]–[5] 改成 [1]–[n]），deepseek-chat、temperature=0、max_tokens=600、ThreadPool 4；support --limit/--dry-run，已写 qid 自动跳过（续跑 append）。
- `eval/gen_hetero_references.py` → `out/hetero_135_references.jsonl`：只用 gold_chunks 文本让 DeepSeek 生成 ≤120 字的中文参考答案（silver，不是人工标注）；有错误前提要纠正，资料不足说不足。
- `eval/build_hetero_parent_ragas_dataset.py` → `eval/ragas_dataset_hetero_parent.jsonl`（135 行，字段 user_input/response/retrieved_contexts/reference/citations/n_parents/context_chars）。
- `eval/run_ragas_hetero_parent.py`：设 run_ragas.DS_PATH / OUT_PATH / SUM_PATH 后调 main；输出 `out/ragas_hetero_parent_scores.jsonl`、`out/ragas_hetero_parent_summary.json`。

## 生成侧

- 135/135 全成功（errors 0），1 题拒答（ha11 →「资料中未提及。」），no_citation 0。
- answer 平均 155 字，max 514；usage：输入 410,696 token / 输出 10,489 token。
- 上下文：平均 2.59 个父节 / 10,444 字；min 1,292，中位 8,578，max 57,574（hr32）。
- 4 个父节级 miss：ha11、ha41、hr17、hr22；其中只有 ha11 拒答（答不出来是应得的分）。

## RAGAS（n=135，judge=deepseek-chat，嵌入=bge-small-zh-v1.5）

| 指标 | 值 |
|---|---:|
| faithfulness | 0.960 |
| answer_relevancy | 0.776 |
| context_precision | 0.912 |
| context_recall | 0.950 |

### 按 doc_type

| doc_type | n | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---:|---:|---:|---:|---:|
| api | 45 | 0.935 | 0.731 | 0.848 | 0.939 |
| faq | 45 | 0.976 | 0.793 | 0.963 | 0.944 |
| report | 45 | 0.970 | 0.805 | 0.924 | 0.967 |

### 按 split

| split | n | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---:|---:|---:|---:|---:|
| dev | 81 | 0.954 | 0.777 | 0.890 | 0.927 |
| test | 54 | 0.970 | 0.776 | 0.944 | 0.985 |

### 按题型（9 类，各 15 题）

| 题型 | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---:|---:|---:|---:|
| term | 1.000 | 0.768 | 0.924 | 1.000 |
| semantic | 0.909 | 0.726 | 0.843 | 0.867 |
| number | 1.000 | 0.531 | 0.900 | 0.933 |
| comparison | 1.000 | 0.861 | 0.933 | 0.922 |
| aggregation | 1.000 | 0.847 | 0.828 | 0.933 |
| conditional | 0.970 | 0.799 | 0.922 | 0.978 |
| multi_hop | 0.969 | 0.828 | 1.000 | 0.950 |
| colloquial | 0.987 | 0.793 | 0.876 | 0.967 |
| false_premise | 0.807 | 0.833 | 0.978 | 1.000 |

## 边界与注意事项

- 1 题拒答（ha11）在 RAGAS 中四指标记 0（它的 4 个指标都是 0）。
- hr08 的 faithfulness 第一次跑为 null：judge 输出被 max_tokens 截断（IncompleteOutputException）。把 llm_factory 的 max_tokens 提到 8192 重跑得 1.0，已回填 `out/ragas_hetero_parent_scores.jsonl` 与 summary（所以 overall faithfulness .9599→.9602）。
- 参考答案（reference）是由 gold chunk 文本自动生成的 silver，不是人工标注；context_recall 会偏向「gold 在上下文里」的题（131/135 父节级命中）。
- 这些数字不能与教材 90 题的 RAGAS 直接比：语料/题型/上下文（整节 ~1 万字 vs 5 个 chunk）都不同。
- context_precision 高与「上下文是整节、含多个相关 chunk」有关；不要解读为检索 Hit@1。
- number 题的 answer_relevancy 最低（.531），该指标是「从答案反推 3 个问题与原问题相似度」，对纯数字/参数列表答案不友好，不等于答错。
- false_premise 的 faithfulness .807 最低：纠正错误前提的句子不一定能在上下文里逐句找到支持。

## 复现（在 rag-eval 根目录）

```powershell
D:\anaconda\envs\minimind\python.exe eval/build_hetero_parent_dataset.py
D:\anaconda\envs\minimind\python.exe eval/gen_hetero_parent_answers.py --workers 4
D:\anaconda\envs\minimind\python.exe eval/gen_hetero_references.py --workers 4
D:\anaconda\envs\minimind\python.exe eval/build_hetero_parent_ragas_dataset.py
.\.venv\Scripts\python.exe eval/run_ragas_hetero_parent.py --workers 4
```

注意：.venv 的 python 写不了 `out/`，所以 RAGAS 的 `--out/--sum` 要指到可写位置（这次先写项目根 `_ragas_hetero_parent_scores.jsonl`，再由 node fs 复制进 `out/`）。