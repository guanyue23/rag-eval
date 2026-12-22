# 038 — MultiHop v2 verified<1 的 125 题：缺的是 gold chunk，不是 substring 误伤

日期：2026-12-20｜只读分析，无 LLM 调用，¥0｜数据：out/mh_b2_v2_sample.jsonl（300 条）

## 做法
- 从 v2 记录里的 `queries` 重放检索：bge-m3 + hybrid.build_candidates(rrf) + bge-reranker-base（top_in20→top_out5），初始证据同 baseline top5 child。
- 重建 300 题的 evidence ids，重放 coverage 与记录值 300/300 完全一致（0 mismatch）→ 重放可当 evidence ids 用。
- 产出（workspace）：`_v2_analysis/replay_evidence.jsonl`（300 行：qid, ev[chunk ids], replay_cov, record_cov, match）；脚本 `_v2_analysis/replay_evidence.py`。
- 分类脚本：main_classify.py / main_adjexpand.py（workspace 根）；全量结果 classify_result.json。

## 125 条 verified<1 的画像
- 122 early + 3 control；type：inference 61 / temporal 33 / comparison 31。
- coverage 分布：.5×48、.6667×28、.3333×16、.75×16、0×14、.25×3。n_facts：3×51、4×40、2×34；合计 381 个 gold fact，缺 192 个。
- queries：0→46 题、1→48、2→31；n_ev：5×46、10×37、9×10、14×7、11×7、12×6、8×4、15×4、7×2、13×2。
- 对 baseline：same 101 / better 16 / worse 8；avg coverage .3093 → .486。
- 0-query 子集 46 题：avg cov .442 = 初始 .442（round 0 就 verified done，一条 query 都没发）。
- 125 条里 gold_answer 字符串直接出现在 answer 里：120/125；all 300：275/300。
- done_verified 213 题里 cov==1 只有 88 题（41%）。

## 192 个缺失 fact 在哪（分类）
| 类别 | 数量 |
|---|---:|
| fact 所在 chunk 已在 evidence 里（substring 假阴性） | 0 |
| 同文档、别的 chunk | 120 |
| · 其中与已召回 chunk 相邻（chunk_index ±1） | 47 |
| · 其中非相邻 | 73 |
| 整个 gold 文档都不在 evidence 里 | 72 |

- squash 归一化（去标点/小写/空白）后再匹配仍是 0 → 不是大小写、标点、空白的字符串误伤。
- 例：q0016(cov .5) 缺 d521_c000 的 e-reader pioneer fact、d002_c007 的卖家引语；已覆盖 d001_c005、d520_c083（Wired invite-only）。
- 例：q0043(cov .6667) 缺 d529_c003，与已召回 d529_c004 同文档且相邻 chunk。
- 例：q0095(cov 0) gold d128_c002、d059_c015、d046_c004 都没进；evidence 是 d295 Independent ×5 + d059 CBSSports ×5 等。
- 例：q0476(cov 0) 缺 d497_c007、d201_c006，同文档已有别的 chunk 进 evidence。

## 结论
1. **不是 substring 误伤**：缺失的 192 个 fact 所在 chunk 全都不在 evidence 里（0 假阴性）。此前 4.6 把 q0043/q0016 当误伤的例子判错了。
2. **缺口是检索缺块**：120/192 是「同文档只召回了一部分 chunk」，其中 47 个离已召回 chunk 只差 ±1；72 个是整篇文章都没进。
3. **verified 与 coverage 口径不同**：verified 是「LLM 认为答得出」（120/125 答案含 gold），coverage 要求 gold fact 全在 evidence 文本中。不能把 125 条都算成「判官说错」。
4. **停止判官没被说服去多搜**：done_verified 213 里只有 88 题 cov=1；125 条里 46 条 0 次 query 就 verified done。更严的 quote/claim/skeptic 没有改变它们停机。

## 离线 oracle：把相邻 chunk 自动补上会怎样（不算实验结果）
| 组 | v2 coverage | +相邻 chunk | +同 doc 全块 | avg ev | ctx chars |
|---|---:|---:|---:|---:|---:|
| early (200) | .5392 | .6458 | .8204 | 9.5 → 21.8 | 8614 → 19550 |
| control (100) | .9650 | .9875 | .9925 | 7.4 → 16.4 | 6737 → 14821 |
| all (300) | .6811 | .7597 | .8778 | 8.8 → 20.0 | — |

- AllGold：early 22 → 50，control 94 → 97，all 116 → 147（+31 题）。
- 125 条 verified<1 中，补相邻 chunk 有 42 题 coverage 提升，24 题到 1。
- 只用已有检索结果做集合运算，没有调 LLM；是上限估计不是结果。代价：上下文平均 2.3×（字符），若进 answer 会加输入 token。
- 同 doc 全加是上界（.8778）；说明「同文档内漏 chunk」占大头。

## 下一步（待批准）
- 检索侧优先：相邻 chunk 自动补全（不加 LLM 就能算 coverage），或 top-k 放宽；再重跑 answer/判官才能看端到端。
- 停止判官 prompt 不要继续盲改（v2 的 +.0659 全来自多搜；没多搜的 122 题仅 +.004）。
