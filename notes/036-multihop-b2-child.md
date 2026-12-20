# 036 — 更正：B2-child = B0（child top5）+ 缺口驱动多轮（2026-12-20）

## 为什么有这篇
§20 / notes/035 里叫“B2”的那次实验，初始证据用的是 B1 的父节（top5 child → parent union → 4.43 父节 / 8,165 字）。
这不是原计划的 B2（B2 = B0 单轮 + agent，用**子块**喂）。用户指出后，给 `src/mh_agent_loop.py` 加 `--init child`
（默认仍是 parent，旧结果可复现），用 B0 精排 top5 **child 块**（5 块，4519 字符，不展开父节）作初始证据，重跑 2255 题。

## 结果（n=2255，max_rounds=2，deepseek-chat）
| 指标 | B0 精排 baseline（child top5） | B2-child | 差 |
|---|---:|---:|---:|
| Coverage@5 | .4919 | .6805 | +18.9pp |
| AllGold@5 | .2239 | .4106 | +18.7pp |
| 官方 QA 词重叠 accuracy | .5663 | .6834 | +11.7pp |
| 输出含 INSUFFICIENT | 572 | 139 | — |
| 平均 evidence 块 | 5 | 8.31 | — |
| input tokens / 题 | 1,271.4 | 5,805.9 | 4.57× |
| output tokens / 题 | 29.3 | 282.1 | 9.63× |
| 平均延迟 (gap + 作答) | — | 1,970.4 ms | — |

- gained 968 / lost 0；avg_gap_calls 1.90、avg_queries 0.93。
- stop_reasons: done 1773 / max_rounds 366 / no_new_evidence 71 / repeat_query 44 / no_query 1。
- 分类型 accuracy（baseline → B2-child）：inference .897→.966；comparison .400→.466；temporal .348→.607。
- usage_total：gap_in 8,498,257；gap_out 551,818；ans_in 4,592,889；ans_out 84,346。baseline usage: in 2,866,970；out 66,038。
- 对照 §20 的 B2-parent（B1 父节初始证据）：Coverage .7272 / AllGold .4590 / accuracy .7055 / input 9,014 每题 / 延迟 1,753.5ms。
  B2-parent 质量更高但 input 更贵；B2-child 是我们原计划叫 B2 的那条线（B0+agent）。

## 结论
- B0+agent 同样有正收益：coverage +18.9pp、accuracy +11.7pp、968 题变好 0 题变差；成本 4.57× input / 9.63× output / 1.97s 每题。
- 不是“把 B1 的结果当成 B0+agent 的结果”；两条线证据类型不同：child (1000 字/块 × 5) vs parent (整节/父块 × 4.43)。
- 之前 §20 的表头应理解为 B2-parent（= B1+agent）；真正的 B2-child 见本篇。

产物：out/mh_b2_child_full.jsonl、out/mh_b2_child_summary.json、out/mh_b2_child.log；
复现：python src/mh_agent_loop.py --workers 8 --max-rounds 2 --init child --with-baseline-answers --out out/mh_b2_child_full.jsonl --summary out/mh_b2_child_summary.json