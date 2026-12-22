# 044 · 把书的向量从 bge-small-zh-v1.5 换到 bge-m3：90 题同题 A/B（2026-12-21）

> 授权：用户 m02826「做」；批准范围是 698 块书索引重嵌 + 90 题单因素检索 A/B（本地、无 LLM API）+ 验收通过后只切跨资料 agent 的 book 分支。**未重跑 35 题跨库 agent 端到端，也未调任何 LLM API；本次 API 0 次、0 tokens、¥0。**

## 1. 结论

- 书 698 块用 `BAAI/bge-m3` 文档向量（1024 维，无 bge-small 的查询前缀）重建。旧 bge-small 索引、旧结果文件都原样保留。
- 六个 90 题检索配置，先重放旧 bge-small 的同一配置并核对 frozen summary + top5 ids + hit_rank 全部一致，再换 m3：**当前最优 路由+精排+去重 六项无下降**：Hit@1 .6778→.6778、Hit@3 .8000→.8000、Hit@5 .8556→.8556、MRR@5 .7394→.7413（+0.0019）、Coverage@5 .8444→.8444、AllGold@5 .8333→.8333。**默认推荐 B 也六项无下降**：Hit@1 .6556→.6667（+1/90）、MRR .7283→.7357（+0.0074），其余相同。
- 但**不是普遍提高**：无精排的 A / dual / router 三配置在 Coverage@5 / AllGold@5 有 -0.0056 到 -0.0222 的小回退；90 题中 1 题=1.11pp，Top1/MRR 的增益很小。因此只按预先写好的「当前最优配置六项不下降」验收条件切换 agent 的 book 分支；不宣称 m3 显著更好。
- 跨资料 agent 的 book 分支已切到 m3：`src/rag_service/cross_retrieval.py` 读 `out/book_embeddings_bge-m3.npy`，复用已有的 `self.encoder`（bge-m3）做 raw query、无 QUERY_PREFIX；同 698 块、同 route+RRF+rerank+节去重。legacy `ask.py` / 旧 90 题入口默认仍是 bge-small `out/embeddings.npy`，没有切换。

## 2. 做了什么

- 背景：异构 135 已换 bge-m3、book 还是 bge-small；跨库三库共享 reranker 但 book 仍是 512 维 bge-small，hetero/news 是 1024 维 bge-m3。未改 chunk 或切块。
- `tools/book_bge_m3_embeddings.py`：读 `out/chunks.jsonl` + `out/chunk_ids.json`，校验 698 条顺序和 id；SentenceTransformer(bge-m3, cuda), max_seq_length=512, batch=8, normalize_embeddings=True, float32；`HF_HUB_OFFLINE=1`，拒绝覆盖旧索引。
- 产出 `out/book_embeddings_bge-m3.npy`：698×1024 float32，L2 norm min .99999994 / max 1.00000012 / mean 1.0，vector sha256 `f8239e0986ea1449685cfd6b7d5fcc854338440c1c1cb6c1456f209041094c4f`。meta：`out/book_embeddings_bge-m3.meta.json`（含 chunks/old embed sha256、模型目录 `D:/DSH-data/workspace-history-chat/models/bge-m3`、耗时 14.173s、cuda_peak_mem_mb 2284.4）。
- `out/embeddings.npy`（旧 512d）sha256 `673324a2c9dcd5cb382c81d4a689a5cd96c5a61e2411eadc14c5656e424d2c8c` 未变。
- `tools/eval_book_bge_m3_ab.py`：只本地、cache-only 的 90 题对照。m3 query 用同一 SentenceTransformer，max_seq_length=512、normalize、batch_size=1 per unique text，**无 QUERY_PREFIX**；通过临时替换 `embed.encode_texts` 让 evaluate 内部 dual/sub 分支也走 m3，测完恢复。禁止 LLM：`router._client` / `generate.build_client` 被 ForbiddenAPI 替换，先断言 router regex 2 条固定 + 88 条 LLM 动作全部在 `out/router_cache.json`，`out/rewrite_cache_dual.json` 覆盖 90 题。API 调用计数 0。

## 3. 90 题单因素 A/B（同题、同 chunk、同 BM25/RRF/rerank/dedup，唯 embedding 不同）

每格均 `旧 bge-small → 新 bge-m3`，保留 4 位小数；6 个配置的旧重放逐项等于 frozen summary/top5 ids/hit_rank。

| 配置 | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Coverage@5 | AllGold@5 |
|---|---|---|---|---|---|---|
| A 路由+混合，无精排 | .5667→.6444 | .7778→.8111 | .8444→.8444 | .6772→.7269 | .8333→.8278 | .8222→.8111 |
| B 路由+混合+精排+去重（默认推荐） | .6556→.6667 | .8000→.8000 | .8556→.8556 | .7283→.7357 | .8444→.8444 | .8333→.8333 |
| DUAL 双路改写，无精排 | .5667→.6444 | .7778→.8000 | .8667→.8556 | .6867→.7313 | .8444→.8278 | .8222→.8000 |
| DUAL+精排+去重 | .6667→.6778 | .8000→.8000 | .8556→.8556 | .7339→.7413 | .8444→.8444 | .8333→.8333 |
| 路由 LLM 三动作，无精排 | .5778→.6333 | .8000→.8111 | .8667→.8667 | .6933→.7250 | .8444→.8389 | .8222→.8111 |
| 路由+精排+去重（当前最优） | .6778→.6778 | .8000→.8000 | .8556→.8556 | .7394→.7413 | .8444→.8444 | .8333→.8333 |

- 指标变动的题数（旧→新）：A Hit@1 8 升 1 降、B 1 升 0 降、DUAL 无精排 9 升 2 降、DUAL+RD 1 升 0 降、路由无精排 7 升 2 降、路由+RD 0 升 0 降。B 唯一 Hit@1 收益 d66；B 的 Hit@5 1 升 1 降，Coverage 不变。
- 分题型 B 的 Hit@1 只有 colloquial .1→.2，其余 8 类不变；A 的 simple .7→1.0、conditional .3→.4、colloquial .1→.3、false_premise .5→.6；DUAL+RD 的 number .8→.9；路由+RD 各题型 Hit@1 都不变。
- 验收字段在 `results/90q_m3_ab_summary.json`：`pass_nonregression=true`（criterion: current best config 六项不低旧值）。这是指定配置的非回退验收，**不是显著性检验，也不是所有配置都无回退**。
- 输出：`results/90q_m3_A_route_hybrid.json`、`90q_m3_B_rerank_dedup.json`、`90q_m3_dual_norerank.json`、`90q_m3_dual_rerank_dedup.json`、`out/eval_v6_m3_router.json`、`out/eval_v6_m3_router_rd.json`、`results/90q_m3_ab_summary.json`。旧 90q 文件未改。
- 时间：建嵌入 14.173s；整个 A/B（含六次旧重放+六次新）64.01s；per config 新耗时 A 2.39s / B 7.87s / DUAL 无精排 1.71s / DUAL+RD 11.31s / 路由无精排 .14s / 路由+RD 9.30s。没有调用 API。

## 4. 切跨库 agent 的 book 分支（验收后）

- `src/rag_service/cross_retrieval.py`：删掉 `embed.get_model()` 的第二个 bge-small 模型加载和 `embed.encode_texts(... is_query=True)`；`__init__` 从 `out/book_embeddings_bge-m3.npy` 载入并 assert shape=(698,1024)；`_search_book` 用共享的 `self.encoder`，raw query 无前缀，`batch_size=1, normalize_embeddings=True`，再接原 `route_candidates(route=True) → rerank top20→20 → dedup → top5`。更新模块/类 docstring。
- 未改：hetero/news 的检索，`research_agent.py` 图/提示、预算、旧 `ask.py`、旧 90 题 `hybrid.py` 默认索引、旧 results。跨库 three indices 仍是分开检索/不跨库融合；只是 book embedding 现在和另两库同为 bge-m3。
- 回归：`tools/test_cross_retrieval_smoke.py` 加断言 `book_embeddings.shape==(698,1024)`、`encoder.max_seq_length==512`、无 `book_embedder`；用冻结 B 中 d66 的 query 实测 top5 = `c0425,c0416,c0254,c0405,c0492`；三库各查 5 条 PASS。`test_research_agent_mock.py` 12/12 PASS、`test_cross_budget_mock.py` 17/17 PASS；4 个脚本 py_compile 过关。

## 5. 诚实边界 / 小更正 / 下一步

- 这是检索指标（90题），不是生成答案 accuracy；未重跑跨库 35 题，也未重跑 90 题生成/RAGAS，不能报任何端到端提升。
- m3 优势不全面，无精排配置 Coverage/AllGold 小幅下降；默认 B 和最优路由+RD 则六项不下降。样本 n=90，差异小（1 题 1.11pp），未做显著性检验，不能外推为普遍优于 bge-small。
- 发现旧文档抄写误差：README §5.1 与 notes/017 的路由无精排 MRR 写 .6915，但 `out/eval_v6_router.json` 的 summary 是 .6933333333，且本次旧重放逐题复算一致。只更正文档数字，不改任何结果 JSON；README §5.1 已改正。
- 下一步若要做：同 35 题跨库 agent 重跑（需要重新报费用/耗时/验收并获批准）；或对 90 题做生成侧对照。两者本轮都没做。