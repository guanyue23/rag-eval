# 007 两个开关落地 + holdout 单次结果
对应代码：`src/hybrid.py`（`--dedup` / `--decomp`）、`src/decompose.py`、`src/bm25.py`（`_metrics` 增加覆盖率）

## 1. 为什么加这两个开关

42 题诊断（见 006）暴露出两类失败，彼此独立：

| 现象 | 机制 | 对应开关 |
|---|---|---|
| 同一小节占掉 3–4 个名额（d11 的 6.2.3 占 4 条） | 精排按段落打分，同一节的相邻块分数天然接近 | `--dedup`：同一小节只保一条 |
| 对比题的综述段压过定义段（d09 里 6.1.4 从粗排第 4 掉到精排第 9） | 交叉编码器奖励“两个词同框”的段落 | `--decomp`：对比题拆成两条定义型子查询分别检索 |

设计上刻意分开：`--dedup` 只改“选择”，`--decomp` 只改“检索入口”，可以单独开、单独归因。

## 2. 实现要点

- `decompose.split_entities` 有四道守卫：题面含小节编号不拆、实体含“什么/怎么/关系/讲”不拆、实体超过 20 字不拆、切不出恰好两段不拆。守卫是为了不把“6.1.1 讲了什么和什么有关系”这类句子误判成实体对比。
- `--dedup` 时精排先保留 20 条（`top_out=rerank_in`），因为只留 5 条就没有“可腾的名额”了；这一步不改精排分数，只改取几条。
- `decomp_select` 对“子查询 × 候选池”逐对打分，每条子查询各保 1 条最高分，剩余名额按“该块在所有子查询里的最高分”填满。代价是打分次数从 20 次涨到 40 次（2 条子查询）。
- `bm25._metrics` 增加 `coverage@5`（top5 覆盖了该题 gold 的比例）与 `all_gold@5`（gold 是否全在 top5）。单 gold 题上两者退化为 Hit@5，因此对旧题集结论无影响；多 gold 题才能看出选择层质量。

## 3. 42 题四配置（项目代码复现，与便携副本逐位一致）

| 配置 | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Cov@5 | AllGold@5 |
|---|---|---|---|---|---|---|
| A 路由+精排 | 0.7381 | 0.9286 | 0.9524 | 0.8393 | 0.8262 | 0.7143 |
| B 节去重 | 0.7381 | 0.9762 | 1.0000 | 0.8540 | 0.8905 | 0.7857 |
| C 分解 | 0.7381 | 0.9286 | 0.9524 | 0.8393 | 0.8500 | 0.7619 |
| D 分解+去重 | 0.7381 | 0.9762 | 1.0000 | 0.8540 | 0.9024 | 0.8095 |

20 题集回归：0.8000 / 0.9000 / 0.9500 / 0.8542，与加开关前完全一致。

## 4. holdout（20 题，问法留出，只跑一次）

| 配置 | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Cov@5 | AllGold@5 |
|---|---|---|---|---|---|---|
| A | 0.8000 | 0.9500 | 0.9500 | 0.8500 | 0.8375 | 0.7500 |
| D | 0.8000 | 0.9500 | 0.9500 | 0.8583 | 0.9125 | 0.9000 |

分类型（A → D，Coverage@5）：comparison 0.667 → **1.000**；multi_hop 0.750 → **1.000**；其余类型不变。

**纪律声明**：
1. 这是“问法留出集”，不是“语料留出集”——小节仍来自第 6 章，42 题用过的小节这里也会出现。真正的语料留出要等扩库（全书第 1–8 章）。
2. gold 全部按书的目录人工核对，没有参考任何检索结果。
3. 只跑一次，跑完不调参、不改题。后续若改代码，本表不重跑，只在新语料上另开实验。

## 5. holdout 暴露的边界（比涨分更值得写）

| 题 | 现象 | 原因 |
|---|---|---|
| h16「训练集准得离谱、一换数据集就拉胯」 | 前五全错 | 整句无术语，向量抓不到“过拟合”，BM25 也没有词面重合 |
| h17「验证准确率卡住怎么调」 | 前五全错 | 同上 |
| h14 / h15 编号题 | Hit@1 = 0.5 | 编号题里带“到底/是不是”等疑问词，BM25 分词后编号权重被稀释 |
| h02「为什么不能拿测试集调参」 | Hit@1 未中 | 答案落在 6.5.1 段尾，粗排靠关键词进了前 3，精排把开头句更“像答案”的段落排前 |

一句话总结：**这套链路是“词面 + 语义”双路，用户只要不给术语、纯描述现象，两路会同时失效。** 这是方法边界，不是实现 bug；也是“方案什么时候会失灵”的直接答案。

## 6. 复现命令

```powershell
$PY="python"
$SRC="D:\daima\python project\rag-eval\src\hybrid.py"

# 42 题四配置
& $PY $SRC --route --rerank --rerank-device cuda --questions eval/questions_v3.jsonl --out out/v3_A.json
& $PY $SRC --route --rerank --dedup --rerank-device cuda --questions eval/questions_v3.jsonl --out out/v3_B.json
& $PY $SRC --route --rerank --decomp --rerank-device cuda --questions eval/questions_v3.jsonl --out out/v3_C.json
& $PY $SRC --route --rerank --dedup --decomp --rerank-device cuda --questions eval/questions_v3.jsonl --out out/v3_D.json

# holdout（只跑一次，跑完不要改题）
& $PY $SRC --route --rerank --dedup --decomp --rerank-device cuda --questions eval/questions_holdout.jsonl --out out/holdout_D.json
```

## 7. 后续方向

1. 扩库到全书（第 1–8 章，约 700–780 块），`TOP_K_CANDIDATES` 10 → 30，重跑四配置，看“干扰项 ×7”后各指标怎么变。
2. 针对 holdout 暴露的两类失效做定向实验（口语题加 query 改写、编号题改 BM25 权重），但**只在 dev 上调，最后在 holdout 上验一次**。
