# 015 子块精排（--subchunk）A/B 实验

## 想回答什么
第 2 个失败（泛化语段挤掉真正要命中的块）：整块打分时，块里一句相关的句子会被其余无关文字"稀释"。
做法：精排前把每个候选块切成句子级子块（<=120 字），每个子块单独和 query 做交叉编码，块分取子块最高分。
（开关：--subchunk；实现：hybrid.py 的 split_subchunks + rerank_candidates(subchunk=True)）

## 结果（90 题，698 块）
| 配置 | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Cov@5 | AllGold@5 |
|---|---|---|---|---|---|---|
| A 路由无精排 | .567 | .778 | .844 | .677 | .833 | .822 |
| B 精排+节去重 | .656 | .800 | .856 | .728 | .844 | .833 |
| 子块精排+节去重 | .633 | .789 | .856 | .718 | .844 | .833 |

逐题：相对 B 变好 8 题（d03 3→1、d08 3→2、d27 2→1、d38 2→1、d39 2→1、d47 3→2、d81 2→1、d83 5→2），
变差 9 题（d01 1→3、d10 1→2、d23 1→2、d24 1→2、d33 1→3、d49 4→5、d51 1→4、d54 1→2、d56 3→5）。

分类型 Hit@1（B → 子块）：simple .80→.70、comparison .90→.80、number .90→.70、aggregation .60→.70、false_premise .40→.50，其余不变。

## 结论
没有净收益：Hit@1 -.022、MRR@5 -.011、Hit@5/Coverage/AllGold 不变。
8 好 9 坏，属于互相抵消的噪声（单题 1.1%）。
保留 dedup+rerank 默认；子块精排与父子块一样只留作对照实验，不默认开。

## 复现
python src/hybrid.py --questions eval/questions_v6.jsonl --route --rerank --dedup --subchunk --rerank-device cuda -o out/eval_v6_sub.json

## 边界
--subchunk 是我自己设计的（all-in-rag 没有），思路同 small-to-big / parent-document 的子块粒度变体；
每块 272 字平均切 2–4 个子块，精排耗时增加明显（约 3–4 倍）。
