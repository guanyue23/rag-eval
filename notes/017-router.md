# 017 动态路由（LLM 三动作）—— 结果与边界

日期：2026-12-16　｜　语料：全书 698 块　｜　评测：90 题（修订题集）

## 动机
此前是两条硬规则：编号题走 BM25 单路、口语题先改写成双路。规则是手写的、判断依据是"有没有 \d+\.\d+"，对 multi_hop 会误判。用 LLM 做一次三动作分类，期望比规则更准。

## 动作契约（src/router.py）
| 动作 | 含义 | 下游 |
|---|---|---|
| original | 原句检索 | 混合 route |
| dual | 双路（原句 + 改写句/术语） | fuse_ranked |
| single_bm25 | 只查一个小节 | BM25 单路，跳精排 |

只输出 JSON，解析失败回落 original；每题结果缓存 out/router_cache.json。

## 动作分布（90 题）
original 71 / dual 14 / single_bm25 5。
- dual：colloquial 10/10 + false_premise 2 + number 1 + simple 1
- single_bm25：aggregation 3 + number 2
- **multi_hop 第一版 10/10 误判为 single_bm25**；prompt 加"同时提到两个及以上编号或问区别/关系 → original"后 10/10 改判 original。

## 结果（修订题集，90 题）
| 配置 | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Cov@5 | AllGold@5 |
|---|---|---|---|---|---|---|
| A 混合 | 0.5667 | 0.7778 | 0.8444 | 0.6772 | 0.8333 | 0.8222 |
| DUAL | 0.5667 | 0.7778 | 0.8667 | 0.6867 | 0.8444 | 0.8222 |
| B 精排+去重 | 0.6556 | 0.8000 | 0.8556 | 0.7283 | 0.8444 | 0.8333 |
| DUAL+RD | 0.6667 | 0.8000 | 0.8556 | 0.7339 | 0.8444 | 0.8333 |
| 路由（无精排） | 0.5778 | 0.8000 | 0.8667 | 0.6933 | 0.8444 | 0.8222 |
| 路由+精排+去重 | **0.6778** | 0.8000 | 0.8556 | **0.7394** | 0.8444 | 0.8333 |

> 2026-12-21 更正：本表路由无精排 MRR 原抄作 0.6915；`out/eval_v6_router.json` summary=.6933333333 且逐题旧重放=.6933，现只更正文档（结果 JSON 未改）。
oracleMRR 0.7637，当前 0.7394，离上限 0.024。

## 结论与边界
1. 路由比"纯硬规则"好：无精排 +1 题、配精排 +2 题（Hit@1 0.6556→0.6778）。
2. 但与"无条件全双路 + 精排"比只多 1 题（0.6778 vs 0.6667），MRR +0.0055 —— **接近噪声**；路由的价值更多是"把三种策略统一成可解释动作"，而不是大幅涨点。
3. 主要误差：aggregation 3 题被判 single_bm25、number 2 题 single_bm25、false_premise 2 题 dual；simple 1 题误判 dual。
4. 成本：每题一次 LLM 判定（缓存后 0 次）；LLM 失败回落 original，不阻塞。

## 复现
```
python src/router.py --questions eval/questions_v6.jsonl --out out/router_results.jsonl --cache out/router_cache.json
python src/hybrid.py --questions eval/questions_v6.jsonl --router --out out/eval_v6_router.json
python src/hybrid.py --questions eval/questions_v6.jsonl --router --rerank --dedup --rerank-device cuda --out out/eval_v6_router_rd.json
```
