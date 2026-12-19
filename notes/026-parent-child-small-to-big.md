# 026 父子块（small-to-big）落地：子块检索 → 父节做上下文

2026-12-19，bge-m3 + hybrid RRF + bge-reranker-base 的 135 题结果（number 改写后）。

## 做法

- 检索完全不变：仍用 360 字子块打分，子块级 Hit@1 .5926 / Hit@5 .8370 / MRR@5 .6878。
- 命中后展开：top5 子块 → 用 (doc_id, section) 找父节 → 取该节全部 chunk（按 chunk_index），同节去重 → 拼成 context。
- 父节必须用 (doc_id, section) 这个组合键；只用 section 名会撞（Abstract / Introduction 等重名）。
- 新增 `src/parent_child.py`：`parent_key` / `index_parents` / `expand_to_parents` / `expanded_ids`。
- 新增 `src/eval_hetero_parent_child.py`：读 `out/eval_hetero_135_bge-m3.json` 的 `results.hybrid_rerank`，写 `out/eval_hetero_135_parent_child.json`。

复现：`python src/eval_hetero_parent_child.py`

## 结果（135 题）

| 口径 | @1 | @3 | @5 |
|---|---:|---:|---:|
| chunk 级 Hit（原检索） | .5926 | .7630 | .8370 |
| 父节级 Hit（top-k 子块所在父节里含 gold） | .7852 | .9185 | .9704 |

- expanded_coverage@5 .9457；all_gold_expanded@5 .9259。
- 平均 2.59 个父节 / 35.7 块 / 10,377 字；中位 8,524 字；最大 57,238 字（hr32，4 个父节 172 块）。
- 按 doc_type 的父节级 Hit@5：api .9556 / faq 1.0000 / report .9556。
- 仍然 miss（父节级也盖不到 gold）：ha11、ha41、hr17、hr22。

## 边界

- 父节级 Hit@k 不是检索 Hit@k：它是「返回单位放大」后的证据覆盖率，两列必须分开报。
- 整节上下文偏长（平均 1 万字，max 5.7 万字）→ 进生成侧前要定预算（如只用 top-k 父节 / 截断）。
- 本题集之后才做生成侧；这里没有 response / RAGAS 分数。
