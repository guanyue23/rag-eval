# 021 异构语料评测 · 135 题（9 题型 × 3 文档类型）

日期：2026-12-18

## 1. 设置
- 语料：6719 块（api 1426 / faq 1943 / report 3350，178 docs）。三类文档 = PEFT+vLLM 文档 / PyTorch 常见 FAQ / 7 篇论文（LoRA、FlashAttention、LLaMA、Llama 2、QLoRA、PagedAttention、Mistral）。
- 题集：`eval/questions_hetero_135.jsonl`。135 题 = 9 题型 × 3 文档类型 × 5 题；每格 3 dev + 2 test → dev 81 / test 54。gold = chunk id，48 题多 gold，平均 1.44 个。
- 题型（汇报时必须带中文）：term（术语）、semantic（语义）、number（数字）、comparison（对比）、aggregation（聚合）、conditional（条件）、multi_hop（多跳）、colloquial（口语）、false_premise（错误前提）。
- 配置：纯向量（bge-small-zh-v1.5）、纯 BM25、混合 RRF（k=60，每路 top10，候选≤20）、混合+精排（bge-reranker-base，top20→top5）。
- 文件：`out/eval_hetero_135.json`、`out/eval_hetero_135_rerank.json`；打分口径同 90 题（Hit@1/3/5、MRR@5、Coverage@5、AllGold@5）。

## 2. 总体（n=135）
| 配置 | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Coverage@5 | AllGold@5 |
|---|---|---|---|---|---|---|
| 纯向量 | 0.2815 | 0.4222 | 0.4815 | 0.3578 | 0.4099 | 0.3481 |
| 纯 BM25 | 0.3037 | 0.5037 | 0.5852 | 0.4119 | 0.5123 | 0.4519 |
| 混合 RRF | 0.3185 | 0.5333 | 0.6222 | 0.4344 | 0.5519 | 0.4963 |
| 混合 RRF + 精排 | 0.4963 | 0.6741 | 0.7037 | 0.5860 | 0.6432 | 0.5926 |

## 3. 按文档类型（Hit@1 / Hit@5）
| doc_type | n | 纯向量 | 纯 BM25 | 混合 RRF | 混合+精排 |
|---|---|---|---|---|---|
| api | 45 | .3111/.4889 | .2667/.7111 | .3778/.6667 | .4889/.7333 |
| faq | 45 | .2667/.5111 | .2444/.5333 | .2889/.5556 | .5333/.7111 |
| report | 45 | .2667/.4444 | .4000/.5111 | .2889/.6444 | .4667/.6667 |

## 4. 按题型（Hit@1 / Hit@5，混合 → 混合+精排）
| 题型 | n | 混合 RRF | 混合+精排 |
|---|---|---|---|
| term 术语 | 15 | .2000/.4667 | .4667/.6667 |
| semantic 语义 | 15 | .1333/.4000 | .3333/.6000 |
| number 数字 | 15 | .6000/.8000 | .6667/.9333 |
| comparison 对比 | 15 | .5333/.8000 | .5333/.8667 |
| aggregation 聚合 | 15 | .2667/.5333 | .4667/.5333 |
| conditional 条件 | 15 | .2000/.7333 | .5333/.6667 |
| multi_hop 多跳 | 15 | .5333/.8000 | .6667/.8667 |
| colloquial 口语 | 15 | .2000/.5333 | .4000/.6000 |
| false_premise 错误前提 | 15 | .2000/.5333 | .4000/.6000 |

## 5. dev / test
| split | n | hybrid Hit@1 | hybrid Hit@5 | rerank Hit@1 | rerank Hit@5 |
|---|---|---|---|---|---|
| dev | 81 | .2840 | .6296 | .5062 | .7037 |
| test | 54 | .3704 | .6111 | .4815 | .7037 |

## 6. 读数
- 精排是最强单点：Hit@1 .3185→.4963（+17.8pp）、Hit@5 .6222→.7037（+8.1pp）、MRR .4344→.5860、Coverage .5519→.6432。
- 纯 BM25 的 Hit@1（.3037）略高于纯向量（.2815）；混合比 BM25 的 Hit@5 +3.7pp、MRR +2.2pp（不是压倒性）。
- 三类文档的精排收益不同：faq Hit@1 .2889→.5333、report .2889→.4667、api .3778→.4889。
- 精排后最强题型：number .6667/.9333、multi_hop .6667/.8667；最弱：semantic .3333/.6000、colloquial .4000/.6000、false_premise .4000/.6000。comparison 的 Hit@1 没涨（.5333），aggregation 的 Hit@5 没涨（.5333）——留作边界。
- 精排后 40/135 未命中（HIT@5=.7037）；按类型：aggregation 7、semantic 6、colloquial 6、false_premise 6、term 5、conditional 5、multi_hop 2、comparison 2、number 1。
- dev/test 的 Hit@5 打平（.7037），Hit@1 dev .5062 vs test .4815：分割没有明显崩。
- 边界：n=135，1 题=0.74pp；每题型 15 题（1 题 6.7pp）只能当方向；新 105 题为本轮编写（note 字段写了每题依据），gold 已校验存在。

## 7. 复现
```
cd D:/daima/python project/rag-eval
& 'D:/anaconda/envs/minimind/python.exe' src/eval_hetero.py --questions eval/questions_hetero_135.jsonl --out out/eval_hetero_135.json
# 精排：workspace/_hetero_rerank_135.py（hybrid.build_candidates → hybrid.rerank_candidates top20→top5）
```
