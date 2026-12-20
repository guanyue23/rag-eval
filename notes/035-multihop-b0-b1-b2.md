# 035 — MultiHop-RAG：B0 单轮 → B1 父子块 → B2 缺口驱动多轮（2026-12-20）

数据：MultiHop-RAG（yixuantt/MultiHopRAG）609 篇新闻，2,556 题；剔除 301 条 null_query（evidence_list 为空），
可答 2,255 题 = inference_query 816 + comparison_query 856 + temporal_query 583。evidence fact 共 6,084 条（平均 2.38/题）。

## 切块 / 索引
- 切块 `src/mh_chunk.py`：MAX_CHARS=1000（句子边界）、OVERLAP=100 字符、前缀 "{title} | {source} | {published_at}"；
  产出 out/mh_chunks.jsonl **8,198 块**（min 80 / avg 899.7 / median 934 / max 1000），8,198 配 bge-m3（1024 维，max_seq 512）。
- 父块 `mh_parents.jsonl`：相邻子块累积 ≥2000 字切一段（PARENT_MAX 2500）→ **4,048 个父块**（avg 1823.1 / max 2499）。
- evidence fact 6,084/6,084 都能原样落在一个 chunk 内（gold 判定= fact 子串在 text 里）。
- BM25 `src/mh_bm25.py`：英文小写词 + 停用词，k1=1.2 b=0.75；hybrid=向量+BM25 RRF(k=60)；精排=bge-reranker-base 20→5。
- 注意：旧书的 number 题路由（\d+\.\d+）在本题集只命中 55/2556（2.2%，多是 GPT-3.5/1.67%），**本轮 --route 全关**。

## B0 单轮检索（2255 题，child 级）
| 配置 | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@5 | Coverage@5 | AllGold@5 | 平均上下文字符 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 纯向量 bge-m3 | .3206 | .5322 | .6683 | .8000 | .4433 | .3495 | .0936 | 4419 |
| 纯 BM25 | .4851 | .7135 | .7982 | .8945 | .6045 | .4593 | .1721 | 4516 |
| 混合 RRF | .4479 | .6603 | .7663 | .8958 | .5643 | .4356 | .1570 | 4484 |
| 混合 + 精排 | **.5459** | **.7348** | **.8058** | **.9082** | **.6448** | **.4919** | **.2239** | 4519 |

官方口径（retrieval_evaluate.py）精排：Hits@4 .7734 / Hits@10 .9082 / MAP@10 .3418 / MRR@10 .6585。

**问题**：
1. 向量明显弱于 BM25（Hit@1 .3206 vs .4851）→ 等权 RRF 融合反而比 BM25 差（.4479 < .4851）：RRF 只用人造名次，
   弱的一路会把强一路挤下去。精排后最好（.5459），后文以精排为主。
2. temporal_query 最弱：精排 Hit@1 .3568 / Hit@5 .6604 / Coverage .4019（inference .6140 / comparison .6098）。
3. 即使最好的精排，Coverage@5 只有 .4919、AllGold@5 .2239（只有 22.4% 的题 top5 覆盖全部 evidence）→ 多跳题的瓶颈是“证据不全”。

## B1 父子块（top5 child → 去重 parent union，不改排名）
平均 4.43 个父节、8,165 字符（B0 是 5 块 4,519 字符，1.8×）。
| 配置 | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Coverage@5 | AllGold@5 | 平均字符 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 向量 | .3805 | .6204 | .7472 | .5141 | .4009 | .1153 | 8247 |
| BM25 | .5330 | .7614 | .8404 | .6508 | .4941 | .1933 | 8317 |
| 混合 | .5002 | .7273 | .8337 | .6234 | .4854 | .1840 | 8213 |
| 混合+精排 | **.5951** | **.7925** | **.8647** | **.6982** | **.5343** | **.2475** | 8165 |

精排按题型：inference Hit@1 .6446 / 覆盖 .4531；comparison .6519 / .6398；temporal .4425 / .4929。

**问题**：父节把 Hit@1 +4.9pp、Coverage +4.2pp，但上下文 1.8× 后 Coverage 仍只有 .5343、AllGold .2475（即 55% 题仍缺 evidence）。
→ 说明多跳题缺的不是“把命中的块放大”，而是“换一条 query 去补没命中那几跳”。进入 B2。

## B2 缺口驱动多轮检索（src/mh_agent_loop.py）
初始证据 = B1 的 top5 child 的 parent union（同 B1）；每轮：
gap-check（deepseek-chat, temperature=0）把问题拆 1–4 个要点 → 逐条判 covered（必须能指出 [n] 原文）→
缺失要点合成 ≤25 词 query → hybrid(bge-m3+BM25 RRF) → 精排 top20→5 → child 的 parent 去重追加 → 再检；
max_rounds=2；停 = done / no_query / repeat_query / no_new_evidence / max_rounds / gap_parse_error。
最后用**全部 evidence** 生成简短答案（`ANSWER_SYSTEM`，与 baseline 用同一 prompt）。

| 指标 | B1 基线（初始证据） | B2 gap loop |
|---|---:|---:|
| Coverage | .5343 | **.7272** (+19.3pp) |
| AllGold | .2475 | **.4590** (+21.2pp) |
| 提升题数 / 退步题数 | — | 1003 / 0 |
| 平均 evidence 父节 | 4.43 | 7.15 |
| 平均 gap-check 次数 / query 数 | — | 1.83 / .89 |
| 平均 input tokens / 题 | 2087 | 9014 (4.32×) |
| 平均 output tokens / 题 | 29.9 | 272.3 (9.10×) |
| 平均延迟（含 gap + 最终作答） | 未同轮记录 | 1753.5 ms |
| 官方 QA 词重叠 accuracy（strict） | .5663 | **.7055** (+13.9pp) |
| 标点归一后词重叠 accuracy | .6780 | **.8563** |
| 输出 INSUFFICIENT 数 | 554 | 124 |

分类型（Coverage：初始→B2；accuracy strict：baseline→B2）：
- inference_query：.4531 → .6817；.9007 → .9669
- comparison_query：.6398 → .8055；.3808 → .4977
- temporal_query：.4928 → .6761；.3705 → .6449

停止原因：done 1788；max_rounds 289；no_new_evidence 127；repeat_query 49；gap_parse_error 2。
有 1389 题至少触发 1 次 query，其中 609 题触发了第 2 次 query。
Token 总量：基线 in 4.71M / out 0.067M；B2 gap in 12.88M / out 0.53M + ans in 7.44M / out 0.087M = in 20.33M / out 0.614M。

**结论**：B2 把“证据覆盖”和“答案正确率”都抬起来了（coverage +19.3pp、allgold +21.2pp、strict accuracy +13.9pp，
1003 题变好、0 题变差），说明 gap loop 在“多跳 + 基线证据不全”的数据上确实有用；代价是 input 4.32×、output 9.1×、延迟 1.75s/题，
且 1220/2255 题仍没覆盖全。可改进：max_rounds 2 → 1（reduce 289 道硬顶的浪费）、gap_parse_error 2 的 JSON 修格式重试、
把“queries 相同就停（49）”换成“换同义词重试”。没有跑 null_query 301 条（未计入 2255）。

产物：out/mh_chunks.jsonl / mh_parents.jsonl / mh_embeddings.npy / mh_qvecs.npy / mh_b0_results.json / mh_b0_predictions.json /
mh_b1_results.json / mh_b1_bytype.json / mh_b2_full.jsonl / mh_b2_summary.json；
src/mh_chunk.py / mh_bm25.py / mh_embed.py / mh_eval_b0.py / mh_eval_b1.py / mh_agent_loop.py。
复现：python src/mh_eval_b0.py → mh_eval_b1.py → mh_agent_loop.py --workers 8 --max-rounds 2 --with-baseline-answers

**还没做 / 待决定**：B3（B1+B2 叠加、换更强模型、调 RRF 权重 / 换 embedding）暂缓；简历要不要写这几组数字；
MultiHop 的精度数字不可与旧书/异构 135 题横比（题、语料、gold 口径都不同）。