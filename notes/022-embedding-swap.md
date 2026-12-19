# 022 · 换向量模型 A/B：bge-small-zh-v1.5 → bge-m3（2026-12-19）

## 设置
- 语料/题集不动：6719 块 / 135 题；打分器、hybrid 参数不动：BM25 k1=1.2 b=0.75，RRF k=60，两路各 10 → top20，bge-reranker-base top20→5。
- 只换句向量：`BAAI/bge-m3`，560M，1024 维，`max_seq_length=512`，batch 8，L2 归一化。
- 产物：`out/hetero_embeddings_bge-m3.npy`（6719×1024）、`out/hetero_qvecs_bge-m3.npy`、`out/eval_hetero_135_bge-m3.json`；脚本 workspace `_hetero_embedding_swap.py`。

## 主表（同一 135 题）
| 配置 | 指标 | bge-small-zh-v1.5 | bge-m3 | 变化 |
|---|---|---:|---:|---:|
| vector | Hit@1 / Hit@5 / MRR@5 | .2815 / .4815 / .3578 | **.5037 / .7778 / .5968** | +22.2 / +29.6 / +23.9 pp |
| hybrid RRF | Hit@1 / Hit@5 / MRR@5 | .3185 / .6222 / .4344 | .4222 / .7481 / .5464 | +10.4 / +12.6 / +11.2 pp |
| hybrid+rerank | Hit@1 / Hit@3 / Hit@5 / MRR@5 | .4963 / .6741 / .7037 / .5860 | **.5704 / .7630 / .8444 / .6785** | +7.4 / +8.9 / +14.1 / +9.3 pp |
| hybrid+rerank | Coverage@5 / AllGold@5 | .6432 / .5926 | **.7852 / .7333** | +14.2 / +14.1 pp |

分 doc_type（hybrid+rerank Hit@1 / Hit@5）：api .4889/.7333 → **.6222/.8444**；faq .5333/.7111 → .5333/.7778；report .4667/.6667 → **.5556/.9111**。

分题型（hybrid+rerank Hit@1，base → m3）：aggregation .4667→.6000；colloquial .4000→.5333；semantic .3333→.6000；term .4667→.5333；false_premise .4000→.4667；number .6667→.6667；multi_hop .6667→.6667；conditional .5333→.5333；comparison .5333→.5333。

## 换 encoder 后的父子块（同 definition：按 doc 内 chunk_index 邻块 / 按 doc+section 整节）
| 返回单位 | Hit@5（bge-small）| Hit@5（bge-m3）|
|---|---:|---:|
| 子块 top5 | .7037 | .8444 |
| ±1 邻块 | .8148 | .9185 |
| ±2 邻块 | .8222 | .9407 |
| ±3 邻块 | .8444 | .9630 |
| 整节 section | .8741 | .9778 |

## 结论
1. 换 bge-m3 是迄今最大单点提升：vector-only Hit@1 +22.2pp，hybrid+rerank Hit@1 +7.4pp、Hit@5 +14.1pp、MRR +9.3pp。
2. 换 encoder 后，chunk 级 Hit@5 已达 .8444，整节父块天花板 .9778（+13.3pp，但平均上下文 11,791 字）；±1 邻块 .9185（3,512 字）、±3 .9630（6,631 字）。是否做父子块要先定返回预算。
3. **一个反直觉现象**：换成 bge-m3 后（不加精排时）hybrid（.4222/.7481）反而低于 vector-only（.5037/.7778）——等权 RRF 把 BM25 的排名混进来了。补测 vector-only top20→rerank：.5556/.7704/.8296/.6680（Hit@1/Hit@3/Hit@5/MRR），仍略低于 hybrid→rerank（.5704/.7630/.8444/.6785）——BM25 在「候选池多样性」层还有用，只是不该直接和强向量等权混排名。下一步可试加权 RRF；不要直接砍 BM25。`out/eval_hetero_135_bge-m3_vector_rerank.json`。
4. 复现命令：`python _hetero_embedding_swap.py --model-dir .../models/bge-m3 --name bge-m3 --max-seq 512 --batch 8`。
