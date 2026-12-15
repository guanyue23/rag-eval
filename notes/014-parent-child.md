# 014 父子块替代节去重（A/B 实验）

## 想回答什么
第 2 个失败（泛化语段挤掉真正要命中的块）和第 3 个失败（一个节命中、但节里选错块；多 gold 覆盖不足）
能不能靠"父子块"修掉？做法：按小节（父）分组，允许同一节最多 2 个子块进 top5（原来节去重是每节 1 块）。

## 做法
- hybrid.py 新增 parent_child_select(candidates, k=TOP_K_EVAL, per_section=2)：
  按候选顺序（已按分数降序）给每个父节保留最多 2 个子块，再按父节名次依次展开凑满 5 条。
- CLI：--parent-child / --pc-per-section 2，与 --dedup 互斥；--dedup 仍是默认。

## 结果（90 题，698 块）
| 配置 | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Cov@5 | AllGold@5 |
|---|---|---|---|---|---|---|
| A 基线（路由，无精排） | .567 | .778 | .844 | .677 | .833 | .822 |
| B 精排+节去重 | .656 | .800 | .856 | .728 | .844 | .833 |
| PC2 精排+父子块(2/节) | .656 | .756 | .811 | .707 | .794 | .778 |
| PC2 无精排 | .567 | .744 | .822 | .654 | .811 | .800 |

逐题：PC2 相对 B 变好 0 题、变差 12 题（d03/d08/d38/d39/d42/d45/d47/d56/d81/d82/d83/d87）；
top5 平均不同小节数：去重 4.62 vs 父子块 3.27。

## 结论
固定 5 个名额下，父子块=允许同一节占 2 个名额 → 小节多样性下降，Hit@3/Hit@5/Coverage 掉 2–4 个点，Hit@1 不变。
"节命中但块选错"没有被修掉。**保留节去重，父子块只作对照不默认开。**

## 复现
python src/hybrid.py --questions eval/questions_v6.jsonl --route --rerank --parent-child --pc-per-section 2 --device cuda -o out/eval_v6_pc2.json
python src/hybrid.py --questions eval/questions_v6.jsonl --route --rerank --dedup --device cuda -o out/eval_v6_pc_base_dedup.json

## 边界
- 90 题小样本，单题权重 1.1%；差异（2–4 点）≈ 2–4 题，方向上稳定（0 好 12 差），但不宜说"证明"。
- 父子块的经典用法是"小块检索、大块喂生成"（small-to-big），不是在固定 top5 里抢名额；这里没做 small-to-big。
