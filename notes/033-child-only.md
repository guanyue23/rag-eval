# 033 直接喂 top5 子块（child-only，不展开父节）对照 — 2026-12-19 夜

## 问题

gap loop 的 evidence 是父节（子块命中 → 展开整节）。用户问：不用父子块，直接把 top5 子块喂给 LLM 会怎样？

## 设置

- 用同一份 top5 子块排序（`out/hetero_135_parent_dataset.jsonl` 的 top5，来自 bge-m3 + BM25 → RRF → rerank 20→5）。
- context = 5 条 `[i] （section）\n 子块 360 字正文`；**不展开、不去重**。
- prompt 同 `generate.SYSTEM_PROMPT`（编号换成 [1]–[5]），temperature 0、max_tokens 600，deepseek-chat，全 135 题各一次。
- 代码 `eval/gen_hetero_child_answers.py`；输出 `out/hetero_135_child_answers.jsonl`（135 行）、`out/hetero_135_child_summary.json`。
- RAGAS：`eval/ragas_dataset_hetero_child.jsonl`、`eval/run_ragas_hetero_child.py` → `out/ragas_hetero_child_{scores,summary}.*`。

## 结果（n=135）

| 项 | 父节基线（单轮） | child-only | 差 |
|---|---:|---:|---:|
| gold_coverage | .9420 | .7323 | −21.0pp（相对 −22.3%）|
| all_gold | .9185 | .6444 | −27.4pp |
| 平均 context 字符 | 10,051 | 1,937 | −80.7% |
| input tokens 总 / 题均 | 392,743 / 2,909 | 109,013 / 808 | −72.2%（3.60×）|
| output tokens 总 / 题均 | 10,408 / 77.1 | 9,980 / 73.9 | −4.1% |
| 题均延迟（API）| 673 ms | 728 ms | +8.2%（没变快）|
| refused | 1 | 3 | — |
| faithfulness | .9467 | .9155 | −.0312 |
| answer_relevancy | .7694 | .7039 | −.0655 |
| context_precision | .9208 | .7713 | −.1495 |
| context_recall | .9568 | .8311 | −.1257 |

按 split（coverage / all_gold）：dev .9321 / .9136 → .6947 / .6049；test .9568 / .9259 → .7886 / .7037。

按类型 coverage（child；父节 expanded_coverage）：term .800 (1.0)、semantic .844 (.933)、number .590 (.933)、comparison .722 (.789)、aggregation .689 (1.0)、conditional .711 (.956)、multi_hop .744 (.933)、colloquial .722 (.967)、false_premise .767 (.967)。
按 doc_type（child）：api .761、faq .684、report .752。

## 结论

1. **省 token 但不省钱到值得**：input −72%（3.6× 省），但 coverage −21pp、all_gold −27pp，RAGAS 四项全部下降。
2. 掉最多的是 **number**（all_gold .933 → .267）：编号题改写后 gold 是**整节**（可能几十个 chunk），只给 5 个 360 字子块覆盖不了；这是 child-only 的结构性短板，不是写法差。
3. **延迟没降**（673→728ms，反涨 8%）：调用耗时主要是 API 往返，不是 input token；'成本'只能按 token。
4. 结论：**保留父子块**（small-to-big）。父节上下文 1 万字但便宜在 input 不太贵、精度高 21pp。

## 复现

```
python eval/gen_hetero_child_answers.py --workers 4
.venv\Scripts\python.exe eval\run_ragas_hetero_child.py --workers 4
```

注：.venv 的 RAGAS 输出需写项目根（`_ragas_hetero_child_*`）再 copy 到 out（对 workspace 写会 PermissionError）。
