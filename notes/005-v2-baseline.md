# 检索阶段基线（v2）

> 只记数字与结论，过程见 notes/ 其他文件与 git 历史。
> 语料：鱼书第 6 章，38 页 → 27 节 → 97 块（MAX 360 / NEW_AFTER 280 / OVERLAP 50）。

## 1. 训练集（eval/questions.jsonl，20 题，四类各 5）

| 方案 | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|---|---|---|---|---|
| vector（bge-small-zh-v1.5） | 0.60 | 0.80 | 0.85 | 0.7042 |
| bm25 | 0.80 | 0.90 | 0.95 | 0.8600 |
| hybrid-count | 0.75 | 0.95 | 0.95 | 0.8417 |
| **hybrid-rrf** | **0.80** | **0.95** | **0.95** | **0.8667** |

hybrid-rrf 分类：term .80/1.00/1.00/.8667；semantic .60/.80/.80/.7000；number 1.00/1.00/1.00/1.0000；compare .80/1.00/1.00/.9000。
hybrid-count 与更早的 eval_hybrid.json 完全一致 —— 证明这次只改了排序键，没动召回。

## 2. 留出集（eval/questions_holdout.jsonl，10 题，3/3/2/2）

| 方案 | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|---|---|---|---|---|
| hybrid-rrf | 0.4000 | 1.0000 | 1.0000 | 0.6833 |
| **bm25-only** | **0.7000** | 0.8000 | 1.0000 | **0.7783** |

hybrid-rrf 分类：term .3333/1/1/.6111；semantic .6667/1/1/.8333；number 0/1/1/.5000；compare .5/1/1/.7500。

逐题名次（gold 所在名次；BM25 → hybrid）：
h01 3→3（6.1.7 近义小节，两系统同错）；h02 1→2；h03 1→1；h04 4→2；h05 1→1；h06 1→1；
h07 1→2；h08 1→2；h09 5→2；h10 1→1。

## 3. 三个失败机制（结论，不是现象）

1. **RRF 并列裁决被文档顺序劫持**（h07/h08）
   - h07：c0022（6.1.5）与 c0028（6.1.8）同为 1/(60+1)=0.016393 —— 各在一路 rank1，另一路未进 top10。
   - h08：c0086（6.5.1）与 c0090（6.5.2）同为 0.016393。
   - 并列时排序键落到 `id` 升序，而 chunk id 按文档顺序编号 → 靠前小节系统性获胜。
   - 训练集 number 5 题全对属运气（并列块 id 恰好有利 / 两路都命中），不是能力。
2. **融合等权把无效的向量 rank1 当成有效投票**（h02/h07/h08）
   - 编号是纯符号，向量对该查询无信息，却仍拿到与 BM25 rank1 相同的 1/61。
3. **6.1 内部近义小节混淆**（h01/h04/h09）
   - “Adam / AdaGrad / 使用哪种更新方法 / Momentum” 段落用词结构高度相似，两系统都往 6.1.7 靠。

## 4. 余弦统计（out/embeddings.npy，97×512，已 L2 归一化）

| 指标 | 值 |
|---|---|
| 节内余弦均值 | 0.774 |
| 节间余弦均值（基线） | 0.624 |
| 动态范围 | ≈ 0.15 |
| 最近邻落在同一节的比例 | 70.1%（29.9% 的块最近邻在别节） |
| 块数 ≥2 的 22 节中“节内均值 < 最近外部块”的节数 | **19 个** |

典型：6.1.4 Momentum 节内 0.734，与 6.1.5(AdaGrad) 的最近外部相似度 **0.917** —— 在向量空间里，Momentum 的块与 AdaGrad 的块比与自己的同伴更像。

结论：向量“语义泛化”没发生，不是库小，而是三件事同时成立 ——
(a) 语料同质化（单章、单主题，节间基线 0.624，判别范围仅 0.15）；
(b) 题面与原文同词（题目由小节标题改写，10 题里 9 题 BM25 直接排第 1，向量无独占空间）；
(c) RRF 等权（无效 rank1 与有效 rank1 同权，并列靠 id 裁决）。

## 5. 由此确定的策略

- **编号类查询（query 含 `\d+\.\d+`，且去掉编号后剩余字符很少）走 BM25 单路**：h07/h08 在该路均为第 1 名（3.59 / 3.58）。
  - 状态：**尚未实现**；且属 post-hoc，要作为结论必须另写 5 条新编号题验证。
- **后续做 rerank（cross-encoder）而不是换 embedding**：需要模型能同时读到 query 与块内的“6.1.8”“Adam/AdaGrad”字面差异。
- **评测集要加“改述题”**（不共用原文词汇），否则永远测不出向量价值。

## 6. 技术债

- [ ] `src/hybrid.py` 的 diff 段硬编码了 q08/q11（上一轮诊断遗留），需改成通用逻辑或删除。
- [ ] `print_acceptance` 的断言按 20 题硬编码（n=20、四类各 5、number Hit@1==1.0、compare MRR≥0.87），换成 holdout 会全 FAIL，应参数化。
- [ ] 编号路由（见 §5）实现后，须用新留出集验证。
- [ ] 扩库到全书（p025–p313，预计 700–800 块）做“库规模消融”：题目与 gold 不动（编号全书唯一），零标注成本，约 2 小时；**排在生成/拒答/README 之后，条件是有 ≥2 小时空余**。

## 7. 复现命令

```powershell
$env:HF_HUB_OFFLINE="1"
python "D:\daima\python project\rag-eval\src\hybrid.py" --questions eval\questions.jsonl --fusion rrf
python "D:\daima\python project\rag-eval\src\hybrid.py" --questions eval\questions_holdout.jsonl --fusion rrf --out out\eval_holdout_rrf.json
```

产物：`out/eval_hybrid_rrf.json`（20 题）、`out/eval_holdout_rrf.json`（10 题）。
