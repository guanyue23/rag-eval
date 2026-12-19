# 030 表头修复后：生成侧 + RAGAS 重跑（2026-12-19 晚）

触发：用户 `开始`。在 6288 块新索引/新 gold 上重跑 top5 父节上下文 → 生成 → RAGAS。

## 流程
1. `eval/build_hetero_parent_dataset.py` → out/hetero_135_parent_dataset.jsonl，135 行；context min 1292 / median 8462 / avg 10114 / max 30353 字（父节层统计 median 8417 / avg 10051 / max 30183）。
2. `eval/gen_hetero_parent_answers.py --workers 4` → out/hetero_135_parent_answers.jsonl，135/135，refused 1（ha11），no_citation 0，答案均 153 字（旧 155）；97/135 答案文字变了。
3. `eval/gen_hetero_references.py --workers 4` → out/hetero_135_references.jsonl，135 条（由新 gold 生成 silver reference）。
4. `eval/build_hetero_parent_ragas_dataset.py` → eval/ragas_dataset_hetero_parent.jsonl 135 行。
5. `.venv\Scripts\python.exe eval\run_ragas_hetero_parent.py --workers 4 --out <hyphen workspace> --sum <hyphen workspace>`。

## 坑
- run_code 默认 120s 会杀掉 RAGAS；要设 top-level timeout 600000。
- .venv 的 python 对 `D:/DSH-data/workspace_history_chat`（下划线）与项目 out/ 都 PermissionError；能写 `D:/DSH-data/workspace-history_chat`（连字符）。--out/--sum 写连字符路径，再由 node fs 复制回 out/。
- hr08 的 faithfulness 首次为 null（judge max_tokens 截断）；用 llm_factory(..., max_tokens=8192) 重试得 1.0 并回填 scores + 重算 summary（overall faithfulness .9463→.9467）。

## 结果（表头修复后，n=135）
| 指标 | 修复后 | 修复前 |
|---|---:|---:|
| faithfulness | .9467 | .9602 |
| answer_relevancy | .7694 | .7764 |
| context_precision | .9208 | .9116 |
| context_recall | .9568 | .9500 |

- 作答 134 题：.9538 / .7751 / .9277 / .9639；拒答 ha11 四指标 0。
- 按 split：dev 81 .9428/.7695/.9054/.9383；test 54 .9525/.7693/.9439/.9846。
- 按 doc_type：api .9151/.7289/.8481/.9444；faq .9713/.7965/.9852/.9519；report .9538/.7828/.9291/.9741。

按题型（n=15）：
| 题型 | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---:|---:|---:|---:|
| term | 1.0000 | .7883 | .9522 | 1.0000 |
| semantic | .9093 | .7272 | .9093 | .8667 |
| number | .9905 | .5292 | .9000 | .9667 |
| comparison | .9926 | .7985 | .9333 | .9444 |
| aggregation | .9867 | .8417 | .8278 | .9556 |
| conditional | .9700 | .8080 | .9222 | .9778 |
| multi_hop | .9331 | .8291 | .9889 | .9333 |
| colloquial | .9867 | .7624 | .8759 | .9667 |
| false_premise | .7517 | .8402 | .9778 | 1.0000 |

## 读法
- 修复后 context_precision / recall 略升（+0.9pp / +0.7pp），faithfulness / answer_relevancy 略降（-1.35pp / -0.70pp）。重跑答案 97/135 文字变了（上下文变了 + LLM 采样）；这些差异在 n=135 的噪声级别，不当作'更好/更差'的结论。
- 两个显著异常仍在：number 的 answer_relevancy .5292（反推问题指标对短数字答案不友好）、false_premise 的 faithfulness .7517。
- 旧版备份在 `D:/DSH-data/workspace_history_chat/tablefix_preregen_backup_20261219/`（dataset/answers/references/ragas dataset/scores/summary）。

## 仍未重跑
weighted RRF、英文题对照（6 组）等外围实验仍是 6719 块旧版；不能与新数字混比。