# rag-eval：中文技术文档 RAG 的检索与生成评测闭环

把一本 314 页的中文深度学习教材切成 698 块，用 90 道题（9 种题型）对比
纯向量 / BM25 / 混合 RRF / 查询路由 / 交叉编码精排 / 节去重 / 双路改写，
再把 top-5 交给 DeepSeek 生成带引用编号、可拒答的答案，并用 RAGAS 做生成侧评测。
**重点是可复现的评测与失败归因，不回避被数据推翻的假设。**

> 分数均为 0–1，例如 0.656 = 65.6%（90 题里 59 题 top-1 命中）。

## 1. 数据与规模

> **数据不随仓库分发**：仓库只含代码、评测题集与结果 json。`data/raw/*.pdf`、`data/*.txt`、`out/`、`models/` 均被忽略。复现时请自备一份 PDF 放入 `data/raw/`，再按第 8 节重建索引。

| 项 | 量 |
|---|---|
| 原始 PDF | 314 页（整本） |
| 使用范围 | 第 1–8 章正文 p25–p313，289 页 |
| 清洗后正文 | 180,248 字符 / 2,147 段 / 205 个标题（8 章 + 197 节） |
| 切块 | 698 块，min 47 / avg 272.6 / max 394 字符；超 420 字 0 块 |
| 每章块数 | 1:48 / 2:34 / 3:101 / 4:115 / 5:104 / 6:97 / 7:84 / 8:115 |
| 检索评测集 | 90 题：dev 51 + test 39，9 种题型 × 10，平均 1.23 个 gold 小节，20 题多 gold |
| 其它题集 | 留出 20 题、生成验收 5 题、拒答 20 题 |

为什么是这本书：内容熟（感知机、反向传播、优化器、初始化、BN、CNN），能人工判断“检索到的段落到底对不对”，这是自动指标替代不了的。

## 2. 管道

**离线（一次）**

| 步 | 脚本 | 输入 → 输出 | 关键数字 |
|---|---|---|---|
| ① 裁页 | `tools/crop_pdf.py` | book.pdf → book_body.pdf | p25–p313，289 页 |
| ② 解析清洗 | `src/clean_merge.py` | pdf → doc_full.txt | 2,147 段，avg 84 字 |
| ③ 标题修复 | `src/fix_headings.py` | doc_full.txt | 239 → 205 个真标题 |
| ④ 结构切块 | `src/chunk.py` | doc_full.txt → chunks.jsonl | 698 块，avg 273，max 394 |
| ⑤ 向量化 | `src/embed.py --build` | chunks.jsonl → embeddings.npy | 698×512，L2 归一化 |
| ⑥ 稀疏索引 | `src/bm25.py` | chunks.jsonl → 内存索引 | jieba + BM25，k1=1.2，b=0.75 |

切块参数 `MAX_CHARS=360 / NEW_AFTER=280 / OVERLAP=50`：bge-small-zh-v1.5 输入上限 512 token，中文约 1 字 = 1 token，600 字的块会被**静默截断**，所以上限压到 360。

**在线（每问）**

`rewrite(可选) → route → 混合召回(RRF) → 精排(top20→5) → 节去重 → generate → answer`

两个设计决定：

- **解析与切块分开**：先把 PDF 变成带 Markdown 标题的纯文本（可肉眼检查），再切块；合在一起一旦 `elements=0` 不知道错在哪一步。
- **段落与块分开**：段落是“书里的自然段”（avg 84，不可控、无重叠），块是“检索单元”（360 硬上限、带小节名、50 字重叠）。

## 3. 检索栈与开关

| 模块 | 作用 | 开关 | 备注 |
|---|---|---|---|
| 编号路由 | 问“6.1.2 讲了什么”只走 BM25 | `--route` | 编号是字面匹配，向量反而弱 |
| 混合融合 | 向量 + BM25 用 RRF 融合 | 默认 | `RRF_K=60`，每路候选 10 |
| 交叉编码精排（cross-encoder） | 精排 top20 → top5 | `--rerank` | `bge-reranker-base`；78 ms/题（cuda） |
| 节去重（section dedup） | 每个小节最多 1 块进 top5 | `--dedup` | 腾出名次给其它小节，最稳的一招 |
| 双路改写（dual） | 原句一路；改写句（向量）+ 术语（BM25）一路 | `--dual` | 48–60 字改写 + ≤4 术语，走 `src/rewrite.py` |
| 子查询分解（decomp） | 对比题拆成两个单概念查询 | `--decomp` | **负结果**，不进默认 |
| 父子块（parent-child） | 精排后按小节合并，每节最多 2 块 | `--parent-child` | **负结果**，不如节去重 |
| 子块精排（subchunk） | 块内按句切 120 字子块，取最高分 | `--subchunk` | **负结果**，无净收益 |
| 网关（gate） | 判是否口语题 | `--rewrite-gate` | 关键词表 / 语义路由都不如无条件双路 |

## 4. 评测体系

**指标**（均已实现在 `src/hybrid.py` 与 `eval/eval.py`）

| 指标 | 含义 |
|---|---|
| Hit@1 / Hit@3 / Hit@5 | top-k 中是否含任一 gold 小节 |
| MRR@5 | 第一个 gold 的倒数排名均值（第 1 名=1，第 2 名=0.5） |
| Coverage@5 | top5 覆盖的 gold 小节数 / gold 总数（多 gold 题用） |
| AllGold@5 | top5 是否覆盖全部 gold 小节 |
| RAGAS 四指标 | 生成侧：faithfulness / answer_relevancy / context_precision / context_recall |

**9 种题型**（各 10 题）：simple、term、comparison、aggregation、conditional、number、colloquial、multi_hop、false_premise。

**评测纪律**：阈值先写在实验前（例如“留出集 Hit@1 ≥ 0.80 才保留精排开关”）；修题（gold 标错）后全部配置重跑并如实写“修订后数字下降”；留出集 20 题在调参期间不看。

## 5. 结果

### 5.1 90 题主结果（698 块，route + 精排在 B/DR 中开启）

| 配置 | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Cov@5 | AllGold@5 |
|---|---|---|---|---|---|---|
| A 路由 + 混合（无精排） | 0.5667 | 0.7778 | 0.8444 | 0.6772 | 0.8333 | 0.8222 |
| B A + 精排 + 节去重（默认推荐） | 0.6556 | 0.8000 | 0.8556 | 0.7283 | 0.8444 | 0.8333 |
| DUAL 双路改写，无精排 | 0.5667 | 0.7778 | 0.8667 | 0.6867 | 0.8444 | 0.8222 |
| DUAL + 精排 + 去重 | 0.6667 | 0.8000 | 0.8556 | 0.7339 | 0.8444 | 0.8333 |
| 路由 LLM 三动作，无精排 | 0.5778 | 0.8000 | 0.8667 | 0.6933 | 0.8444 | 0.8222 |
| 路由 + 精排 + 去重（当前最优） | **0.6778** | 0.8000 | 0.8556 | **0.7394** | 0.8444 | 0.8333 |

> 题集于 12/14 修订（d41 问法、d85 gold 段），以上九个数字均为修订后重跑；12/12 的旧数字（如 MRR 0.6865→0.7357）作废。
> 2026-12-21 文档更正：路由无精排的 MRR 原写 0.6915，但冻结的 `out/eval_v6_router.json` summary 为 0.6933333333333335（同题逐题旧重放也一致），现只改文档为 0.6933；结果 JSON 未改。

> `results/90q_*.json` 逐题可查（含 qid、top5、命中位次、类型）。

### 5.2 分题型 Hit@1

| 题型 | A | B | DUAL | DUAL+RD | 路由 | 路由+RD |
|---|---|---|---|---|---|---|
| simple | 0.70 | 0.80 | 0.70 | 0.80 | 0.70 | 0.80 |
| term | 0.50 | 0.90 | 0.40 | 0.90 | 0.50 | 0.90 |
| comparison | 0.80 | 0.90 | 0.80 | 0.90 | 0.80 | 0.90 |
| aggregation | 0.40 | 0.60 | 0.50 | 0.60 | 0.40 | 0.60 |
| conditional | 0.30 | 0.40 | 0.30 | 0.40 | 0.30 | 0.40 |
| number | 0.90 | 0.90 | 0.90 | 0.80 | 0.90 | 0.90 |
| colloquial | 0.10 | 0.10 | **0.30** | 0.20 | **0.30** | 0.20 |
| multi_hop | 0.90 | 0.90 | 0.80 | 1.00 | 0.80 | 1.00 |
| false_premise | 0.50 | 0.40 | 0.40 | 0.40 | 0.50 | 0.40 |

### 5.3 消融与负结果（90 题，均在 route+rerank+dedup 基础上）

> 下表为 12/12 旧题集上的变体对照（B 基线 MRR 0.7357）；题集修订后基线为 0.7283，变体未重跑，作相对比较用。

| 变体 | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Cov@5 | AllGold@5 | 结论 |
|---|---|---|---|---|---|---|---|
| B 基线 | 0.6556 | 0.8111 | 0.8667 | 0.7357 | 0.8556 | 0.8444 | — |
| dual 去术语（`--dual-no-terms`） | **0.6667** | 0.8111 | 0.8667 | **0.7394** | 0.8556 | 0.8444 | 口语 +2 题；number 掉 1 名 |
| 只改写句（不要原句） | 0.6444 | 0.7778 | 0.8444 | 0.7200 | 0.8148 | 0.7889 | 最差 |
| 父子块（`--parent-child`） | 0.6556 | 0.7556 | 0.8111 | 0.7067 | 0.7944 | 0.7778 | 不如节去重 |
| 子块精排（`--subchunk`） | 0.6333 | 0.7889 | 0.8556 | 0.7176 | 0.8444 | 0.8333 | 无净收益 |
| 网关：语义路由判定（90 题审计） | — | — | — | — | — | — | TP 3 / FP 15 / FN 7，不如无条件双路 |

## 6. 五条发现

1. **节去重是最稳的一招。** 42 题 696 块上 Hit@3 0.857→0.881、Hit@5 0.929→0.952、Coverage 0.823→0.865（B 对 A）；代价是同小节好块被截成 1 块。父子块想同时保留覆盖，实测反而全面下降。
2. **精排是最强单点（+0.089 Hit@1），但不是品类通吃。** term 0.50→0.90、aggregation 0.40→0.60；但 number 0.90→0.80、false_premise 0.50→0.40 会掉。原因：交叉编码（cross-encoder）给“两个名字同框的综述段”高分，给“单一定义段”低分（q19 6.1.7=0.71 vs 6.1.4=0.0197）。
3. **双路改写治“不精排时的病”，与精排不叠加。** DUAL 无精排比 A 高 0.011，口语类 0.10→0.30；再叠精排与 B 逐位相同。两者解决的是同一层问题：精排解决“排序”，改写解决“召回”。
4. **口语题的根因是召回，不是改写。** 10 道口语题里 8 道 gold 从未进过 top20；去掉术语的改写只救回 d62/d66/d69 三题（Hit@1 0.10→0.30），换来的代价是 number 掉 1 名。天花板在这里，不硬拗。
5. **一个“合规”的负结果**：查询分解（decomp）、父子块、子块、扩池（10→30）、语义路由网关都被数据否掉——每一项都有对照实验和数字，结论保留在开关后面而不是删掉重来。

**修订背景**：6 道题的 gold 曾标错（多标了一个无关小节），改正后 4 个配置的 Hit@5 都从 0.9524 降到 0.9048（旧数字被错误 gold 撑高），重跑后所有配置在同一口径下比较。

## 7. 生成与拒答

`src/generate.py`：top-5 → 拼成 `[n] （小节）\n正文` → DeepSeek（temperature=0，max_tokens=600）→ 解析 `[n]` → 判定拒答。

system prompt 8 条：只依据资料、每句标 `[n]`、资料不足只输出「资料中未提及」、≤200 字、有依据必须答、前提矛盾先纠正、部分覆盖只答有依据部分、只有完全无关才拒答。

| qid | 问题 | 期望 | 结果 |
|---|---|---|---|
| g01 | Momentum 是什么 | 作答 | PASS，引用 [1][3] 均在 6.1.4 |
| g02 | 6.5.2 讲了什么 | 作答 | PASS，引用均 6.5.2 |
| g03 | Adam 和 AdaGrad 的区别 | 作答 | PASS，引用落在 6.1.5 / 6.1.6 |
| g04 | 这本书的作者是谁 | 拒答 | PASS，「资料中未提及」 |
| g05 | 第 9 章讲了什么 | 拒答 | PASS，「资料中未提及」 |

引用为**人工逐句核对**，不是靠自动指标：`citation_coverage` 只能提示（某个编号只支撑最后一句时覆盖率天然很低）。已知缺陷：PDF 解析会丢公式，模型会忠实概括出“式（6.3）”这种无头无尾的引用。

**拒答集**（`eval/refuse_set.jsonl`）20 题，改后 20/20 仍拒答；20 道未召回/误拒题按“gold 是否在 top5”分三组归因：完全未召回 8 题、部分召回 1 题、完全召回 16 题（其中 4 题是公式解析丢失）。

### 7.1 生成侧自动评测（RAGAS，90 题）

judge = DeepSeek（deepseek-chat），嵌入 = 本地 bge-small-zh-v1.5，ragas 0.4.4 装在项目独立 venv。

| 指标 | 整体 | 最低的类 | 最高的类 |
|---|---|---|---|
| faithfulness | 0.8801 | colloquial 0.468 | term 1.000 |
| answer_relevancy | 0.6689 | colloquial 0.301 | term 0.820 |
| context_precision | 0.7057 | colloquial 0.203 | term 0.983 |
| context_recall | 0.6848 | colloquial 0.150 | simple 0.900 |

**修改前（prompt v1）**：faithfulness 0.7367 / answer_relevancy 0.5550 / context_precision 0.6860 / context_recall 0.6885，空答 25 题（27.8%）。修订 prompt 后空答降到 5 题（5.6%，全为 colloquial 且 gold 未召回）。注意 judge 与生成同模型，分数只用于相对比较和找 badcase，不当绝对分。

```powershell
.venv\Scripts\python.exe eval\run_ragas.py --limit 2    # 冒烟
.venv\Scripts\python.exe eval\run_ragas.py --workers 4  # 全量 90 题（约 156s）
```

## 8. 复现

```powershell
# 0. 环境：pip install -r requirements.txt（需要 torch 2.x + sentence-transformers；RAGAS 用 requirements-ragas.txt 建独立 venv）
$PY = "python"
cd "<repo>"

# 1. 语料：裁页 → 清洗 → 修标题 → 切块 → 向量化
& $PY tools\crop_pdf.py "data\raw\<book>.pdf" 25 313
& $PY src\clean_merge.py data\raw\book_body.pdf data\doc_full.txt
& $PY src\fix_headings.py data\doc_full.txt
& $PY src\chunk.py data\doc_full.txt out\chunks.jsonl
& $PY src\embed.py --build

# 2. 90 题四个配置
& $PY src\hybrid.py --questions eval\questions_v6.jsonl --route --rerank --dedup --rerank-device cuda --out results\90q_B.json
& $PY src\hybrid.py --questions eval\questions_v6.jsonl --out results\90q_A.json
& $PY src\hybrid.py --questions eval\questions_v6.jsonl --rewrite --rewrite-style dual --out results\90q_dual.json
& $PY src\hybrid.py --questions eval\questions_v6.jsonl --rewrite --rewrite-style dual --rerank --dedup --rerank-device cuda --out results\90q_dual_rd.json

# 路由（LLM 三动作）
& $PY src\router.py --questions eval\questions_v6.jsonl        # 写 out/router_cache.json
& $PY src\hybrid.py --questions eval\questions_v6.jsonl --router --rerank --dedup --rerank-device cuda --out results\90q_router_rd.json

# 3. 交互式问答（一次性加载索引与精排模型）
& $PY src\ask.py --debug
& $PY src\ask.py --no-llm

# 4. 生成侧 RAGAS
.venv\Scripts\python.exe eval\run_ragas.py --workers 4
```

## 9. 目录

```
rag-eval/
├─ src/        clean_merge.py  fix_headings.py  chunk.py  embed.py
│              bm25.py  hybrid.py  rewrite.py  decompose.py  generate.py  ask.py
├─ eval/       eval.py  questions_v6.jsonl  questions_holdout.jsonl  questions_gen.jsonl
│              refuse_set.jsonl  ragas_dataset.jsonl  references_v6.jsonl
│              run_ragas.py  embed_server.py  build_ragas_dataset.py
│              archive/（v1–v5 旧题集，供追溯）
├─ results/    90q_A_route_hybrid.json  90q_B_rerank_dedup.json
│              90q_dual_norerank.json   90q_dual_rerank_dedup.json
├─ tools/      crop_pdf.py  probe_pdf.py  peek.py  smoke_api.py
├─ docs/       架构总览.md  pipeline-v1.md
├─ notes/      002–016 实验笔记（每篇=现象→假设→实验→数字→边界）
├─ data/       raw/（PDF，不入库）  doc.txt
├─ out/        chunks.jsonl  embeddings.npy  ragas_*.json
└─ models/     bge-reranker-base/（不入库）
```

## 10. 已知局限与没做什么

- **公式与表格解析会丢**：PDF 是纯文本抽取，公式变“式（6.3）”孤立标签、表格错行；误拒归因里有 4 题因此。
- **compare 类精排有系统偏差**：交叉编码给“双名字同框的综述段”高分，单定义段低分。
- **口语类召回天花板**：8/10 gold 不在 top20；改写只救回 3/10。
- **题集没有真正 refuse 类**：false_premise 期望“纠正前提”而非拒答；拒答另有 20 题集。
- **样本量小**：90 题一题 1.1%，dev/test 有波动，只有 ≥10pt 的差异值得当结论。
- **非默认**：dual、精排、去重都是开关；默认配置是 B（route + rerank + dedup）。
- **异构语料 135 题已跑（见 §11）；无服务化（无 API/UI/Docker）、无量化部署**。
- **仅用 numpy 暴力检索**：698 块的规模下 numpy 点积就够，换向量库是负收益；规模到万级才需要。


## 11. 异构语料检索评测（135 题：9 题型 × 3 文档类型）

在教材 698 块之外新增清洗后的 **6288** 块异构语料（api 1396 / faq 1943 / report 2949，178 个文档：PEFT+vLLM 文档、PyTorch 相关 FAQ、7 篇 LoRA/FlashAttention/LLaMA/Llama 2/QLoRA/PagedAttention/Mistral 论文）。

> 2026-12-19 表头修复后（原 6719 块）。修复细节见 §15 与 notes/029。本节数字为修复后最终值。

题集 `eval/questions_hetero_135.jsonl`：135 题 = 9 题型 × 3 文档类型 × 5 题（每格 3 dev + 2 test → dev 81 / test 54，27 格全覆盖；gold = chunk id，48 题有多 gold）。题型：term、semantic、number、comparison、aggregation、conditional、multi_hop、colloquial、false_premise。

| 配置 | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Coverage@5 | AllGold@5 |
|---|---|---|---|---|---|---|
| 纯向量 | 0.2815 | 0.4444 | 0.5259 | 0.3725 | 0.4103 | 0.3259 |
| 纯 BM25 | 0.3481 | 0.5259 | 0.5926 | 0.4456 | 0.4934 | 0.4074 |
| 混合 RRF | 0.3481 | 0.5778 | 0.6444 | 0.4651 | 0.5264 | 0.4370 |
| 混合 RRF + 精排 | **0.5407** | **0.6963** | **0.7259** | **0.6190** | **0.6251** | **0.5407** |

按 doc_type：

| 文档类型 | n | 纯向量 | 纯 BM25 | 混合 RRF | 混合+精排 |
|---|---|---|---|---|---|
| api | 45 | .2889/.5556 | .2889/.7111 | .3778/.6889 | .5556/.7556 |
| faq | 45 | .2889/.5333 | .3111/.5333 | .3111/.5778 | .5556/.7111 |
| report | 45 | .2667/.4889 | .4444/.5333 | .3556/.6667 | .5111/.7111 |

按题型（Hit@1 / Hit@5，混合 RRF → 混合+精排）：

| 题型 | n | 混合 RRF | 混合+精排 |
|---|---|---|---|
| term 术语 | 15 | .2000/.4667 | .4667/.6667 |
| semantic 语义 | 15 | .1333/.4000 | .4000/.6667 |
| number 数字 | 15 | .8667/1.0000 | .9333/1.0000 |
| comparison 对比 | 15 | .5333/.8000 | .5333/.8667 |
| aggregation 聚合 | 15 | .2667/.5333 | .5333/.6000 |
| conditional 条件 | 15 | .2000/.7333 | .5333/.6667 |
| multi_hop 多跳 | 15 | .5333/.8000 | .6667/.8667 |
| colloquial 口语 | 15 | .2000/.5333 | .4000/.6000 |
| false_premise 错误前提 | 15 | .2000/.5333 | .4000/.6000 |

读数：精排是最强单点（Hit@1 +19.3pp、Hit@5 +8.2pp、MRR 0.4651→0.6190）；纯 BM25 的 Hit@1 已略优于纯向量；向量与 BM25 都不是通吃（api 混合最好、report BM25 Hit@1 最高）。dev/test 基本持平（精排 Hit@5 .7160 vs .7407，Hit@1 .5432 vs .5370）。n=135，1 题 = 0.74pp；每题型 15 题 → 题型级只当方向。

产物：`out/eval_hetero_135.json`（vector/bm25/hybrid）、`out/eval_hetero_135_rerank.json`（+精排）、`notes/021-hetero-eval-135.md`。旧的 30 题 pilot 结果（notes/020）已被本轮取代；30 题版文件仍留作历史。

## 12. number 类改写为定位题（2026-12-19）

> 本节及 §13 的表格为**表头修复前**（6719 块）的数字；修复后最终数字见 §15。

异构 135 题里 15 道 number 原为数值计算题；按用户决定（m08080）改写为**定位题**（题干指定文档/小节，gold = 该节全部 chunk，含子节）。`type` 仍为 number，新增 `rewrite:"location"`；旧版备份 `eval/questions_hetero_135.numeric_v1.jsonl`。

| 配置 | 改写前 Hit@1/Hit@5/MRR | 改写后 Hit@1/Hit@5/MRR |
|---|---|---|
| m3 + 精排（全 135 题） | .5704/.8444/.6785 | **.5926/.8370/.6878** |
| m3 + 精排（number 15 题） | .6667/1.0000/.8167 | **.8667/.9333/.9000** |
| bge-small + 精排（全 135 题） | .4963/.7037/.5860 | **.5259/.7111/.6064** |
| bge-small + 精排（number 15 题） | .6667/.9333/.7833 | **.9333/1.0000/.9667** |

gold 总数 195 → 332（number 15 题 19→156 块）；**Coverage@5 / AllGold@5 新旧不可比**，只报 Hit@1/Hit@5/MRR。唯一 miss 是 ha41；bge-small+精排 15/15 Hit@5。详见 `notes/025-number-to-location-rewrite.md`。

## 13. 父子块（small-to-big）落地（2026-12-19）

检索不变，仍是 top5 子块（chunk 级 Hit@1 .5926 / Hit@5 .8296 / MRR@5 .6841，表头修复后）。命中后把 top5 子块按 (doc_id, section) 归并成父节：取该节全部 chunk，同节只出现一次，用整节 text 作为上下文。

实现：`src/parent_child.py`（parent_key / index_parents / expand_to_parents / expanded_ids）＋ `src/eval_hetero_parent_child.py`（读 `out/eval_hetero_135_bge-m3.json` 的 `results.hybrid_rerank`，写 `out/eval_hetero_135_parent_child.json`）。复现：`python src/eval_hetero_parent_child.py`。

| 口径 | @1 | @3 | @5 |
|---|---:|---:|---:|
| chunk 级 Hit | .5926 | .7556 | .8296 |
| 父节级 Hit | .7852 | .9185 | .9704 |

expanded_coverage@5 .942，all_gold_expanded@5 .9185；平均 2.59 个父节 / 34.4 块 / 10,051 字（中位 8,417，最大 30,183）。按 doc_type 的父节级 Hit@5：api .9556 / faq 1.0000 / report .9556。父节级仍 miss：ha11、ha41、hr17、hr22。

**边界**：父节级 Hit@5 不是检索 Hit@5；整节上下文平均 1 万字，进生成前还需定预算（截断 / 只取 top-k 父节）。

## 14. 异构 135 题：top5 父节上下文 → 生成 → RAGAS（2026-12-19）

> 表头修复后（6288 块）重跑（notes/030）。修复前数字见 notes/027。

检索沿用 top5 子块（chunk 级 Hit@5 .8296），按 (doc_id, section) 展开为父节整节文本（平均 2.59 节 / 10,051 字，max 30,183）作上下文；DeepSeek 带 [n] 引用作答。生成 135/135 成功，1 题拒答（ha11，4 个父节级 miss 之一）。

| 指标（n=135） | 值 |
|---|---:|
| faithfulness | .9467 |
| answer_relevancy | .7694 |
| context_precision | .9208 |
| context_recall | .9568 |

按 doc_type（f/ar/cp/cr）：api .9151/.7289/.8481/.9444，faq .9713/.7965/.9852/.9519，report .9538/.7828/.9291/.9741。按 split：dev .9428/.7695/.9054/.9383，test .9525/.7693/.9439/.9846。作答 134 题：.9538/.7751/.9277/.9639；1 题拒答（ha11）四指标记 0；hr08 的 faithfulness 因 judge max_tokens 截断，max_tokens=8192 重试后记 1.0。参考答案是由 gold chunk 自动生成的 silver reference，不是人工标注。不能与教材 90 题 RAGAS 直接比。详见 `notes/030-hetero-ragas-post-tablefix.md`。

新增脚本：`eval/build_hetero_parent_dataset.py`、`eval/gen_hetero_parent_answers.py`、`eval/gen_hetero_references.py`、`eval/build_hetero_parent_ragas_dataset.py`、`eval/run_ragas_hetero_parent.py`；数据 `eval/ragas_dataset_hetero_parent.jsonl`。

## 15. 表头修复（2026-12-19 晚）与修复后最终数字

**问题**：旧 chunker 对超长表格用 `_hard_split` 硬切，续块没有表头（487/6719 块是续块，99 个 section 受影响，gold 只涉及 hr06 的 3 块）。

**改法**：`src/hetero_chunk.py` 新增 `TABLE_MAX_CHARS=600`、`_split_table_block`（按行切、每块重复表头；无 md 分隔行的 arXiv 表用首行数值行之前当表头）等，见 notes/029。

**结果**：6446 raw → 6288 clean（api 1396 / faq 1943 / report 2949；178 docs）；gold 332 → 329（hr06 13→10 块；hr30 改挂 report_2302_13971_0040）。

| 配置（全 135 题） | Hit@1 | Hit@5 | MRR@5 |
|---|---:|---:|---:|
| bge-small 混合+精排 | .5407 | .7259 | .6190 |
| bge-m3 混合+精排 | .5926 | .8296 | .6841 |
| bge-m3 纯向量 | .5037 | .7778 | .5940 |
| bge-m3 混合 | .4444 | .7333 | .5557 |

父节级 Hit@1/3/5 .7852/.9185/.9704（不变）；expanded_coverage .942、all_gold_expanded .9185；平均 2.59 父节 / 34.4 块 / 10,051 字（中位 8,417，max 30,183）。剩 4 miss：ha11、ha41、hr17、hr22。chunk 级 miss 23 = recall_miss 11 + rerank_demoted 12。

**未重跑**：weighted RRF、英文题对照仍是修前 6719 块版本。§14 的生成 + RAGAS 已用 6288 块重跑（notes/030）。完整对照与复跑见 `notes/029-table-header-fix.md`。

## 16. 懒展开 Agent 实验（2026-12-19 晚，未采用）

跑法：先给 5 个子块（约 1,543 字），让模型自己判断要不要 `expand_section` 拿父节全文（最多两轮）。dev 81 题对比（基线 = 单轮直接给 top5 父节：input 3,136 / coverage .9321 / all_gold 74/81 / RAGAS .9428/.7695/.9054/.9383）：

| 配置 | 展开题数 | 平均 input | coverage | all_gold |
|---|---:|---:|---:|---:|
| 基线 单轮 top5 父节 | — | 3,136 | .9321 | 74/81 |
| v1 宽松 gate | 11/81 | 1,505 (−52%) | .7548 | 55/81 |
| v2 严格 gate | 74/81 | 3,815 (+22%) | .8951 | 71/81 |
| v3 中等 gate | 63/81 | 3,354 (+7%) | .8951 | 71/81 |

v1 的 RAGAS：.9072/.7403/.7547/.8728（四项全低于基线）。补跑 v2/v3 的 RAGAS：v2 .9499/.7759/.6539/.9383，v3 .9377/.7703/.6922/.9403（faithfulness/answer_relevancy/context_precision/context_recall）；前三项（除 context_precision——上下文粒度不同，不可直接横比）与基线 .9428/.7695/.9383 基本持平，但成本 +22%/+7% → 仍不省。**结论：不用；默认链路不变。** 瓶颈是『模型自己判断证据够不够』这个 gate。详见 `notes/031-agent-lazy-expansion.md`。


## 17. 缺口驱动多轮检索（2026-12-19 夜，实验分支）

换了 gap 的定义：不问「这几块够不够」，而是把问题拆成要点，逐条检查**当前证据的原文有没有 [n] 支持**；缺的要点合成检索 query，用同一套 search_kb 再检索、父节去重追加、再检查（最多 2 轮）。

| 指标 | 基线（单轮 top5 父节） | gap 驱动（max_rounds=2） |
|---|---:|---:|
| expanded_coverage | .9321 | **.9706** |
| all_gold_expanded | 74/81 = .9136 | **77/81 = .9506** |
| 平均 input / output tokens | 3,136 / 75 | 7,663 / 170（2.44× / 2.27×） |
| 平均延迟 | 675ms | 1,440ms |

- 11/81 题拿到新证据（13 条 query），其中 **3 题 all_gold 从 false→true**：ha11、hf32、hr25；ha41（0→.6207）、hr22（0→.5）部分提升；失败 hr17、hr32 是缺口检查器第 0 轮自己判 done。6/11 的额外检索没有提升 coverage。
- 脚本 `src/agent_gap_loop.py`；输出 `out/agent_gap_dev.jsonl` / `out/agent_gap_dev_summary.json`；复现 `python src/agent_gap_loop.py`（`--qid ha11 --debug` 看 trace）。
- 见 `notes/032-agent-gap-loop.md`。**尚末重跑 RAGAS；不设为默认链路。**

## 18. 直接喂 top5 子块（child-only）对照（2026-12-19 夜）

同一份 top5 子块排序，不展开父节：5 条 360 字块直接喂 LLM。

| 指标 | 父节单轮基线 | child-only | 差 |
|---|---:|---:|---:|
| gold_coverage | .9420 | .7323 | −21.0pp |
| all_gold | .9185 | .6444 | −27.4pp |
| 平均 input tokens | 2,909 | 808 | −72.2% |
| 平均 output tokens | 77.1 | 73.9 | −4.1% |
| 平均延迟 | 673ms | 728ms | 没变快 |
| RAGAS f / ar / cp / cr | .9467/.7694/.9208/.9568 | .9155/.7039/.7713/.8311 | 四项全降 |

- number 类掉最多（all_gold .933→.267）：编号题 gold 是整节，5 个 360 字子块覆盖不了。
- 省 72% input 但 coverage −21pp → **不采用**，保留父子块（small-to-big）。
- 脚本 `eval/gen_hetero_child_answers.py`；输出 `out/hetero_135_child_answers.jsonl`；见 `notes/033-child-only.md`。

## 19. PEFT GitHub issue 真实问题回流（试水，2026-12-20 早）

从 huggingface/peft closed issue 回流真实问题：63 个 search 候选 → 29 条拉到评论（25 条有真人回复）→ 11 个好候选 → **8 题**有文档 gold（`eval/questions_issues_peft_trial.jsonl`，gi01–gi08）。8 题里 6 题 conditional。

n=8 指标（Hit@1 / Hit@5 / MRR@5）：纯向量 .125/.25/.1562；BM25 .125/.75/.3583；混合 RRF .25/.625/.3625；bge-m3 + 精排 .25/.75/.4062。**n=8，一题 12.5pp；仅验证链路，不可与 135 横比**。

产物：`eval/questions_issues_peft_trial.jsonl`、`out/eval_issues_peft_trial.json`、`out/eval_issues_peft_trial_rerank.json`、`src/eval_issues_peft_rerank.py`、`notes/034-peft-issue-qa.md`。
另修：`src/eval_hetero.py` 的 meta.corpus 写死 6719 → 改为 len(chunk_ids)（6288）。


## 20. MultiHop-RAG：B0 单轮 → B1 父子块 → B2 缺口驱动多轮（2026-12-20）

新增数据：MultiHop-RAG + 301 null_query 未计入）。
切块 MAX_CHARS=1000 / overlap 100（句子边界，前缀 title|source|date）→ **8,198 chunks**（avg 899.7）；父块 ≥2000 切 → **4,048 parents**（avg 1823）。
6,084/6,084 evidence facts 都能在一个 chunk 内原样找到；bge-m3 写入 `mh_embeddings.npy`（8198×1024）；英文 BM25 在 `src/mh_bm25.py`。

**B0 单轮（child 级，n=2255）** Hit@1 / Hit@5 / MRR@5 / Coverage@5 / AllGold@5：
向量 .3206/.6683/.4433/.3495/.0936；BM25 .4851/.7982/.6045/.4593/.1721；混合 RRF .4479/.7663/.5643/.4356/.1570；
混合+精排 **.5459/.8058/.6448/.4919/.2239**。官方口径精排：Hits@4 .7734、Hits@10 .9082、MAP@10 .3418、MRR@10 .6585。
问题：向量弱于 BM25（.3206<.4851）→ 等权 RRF 反而比 BM25 差；temporal_query 最弱（精排 Hit@1 .3568）。

**B1 父子块（top5 child → 去重 parent union）**：平均 4.43 父节 / 8,165 字符（B0 4,519 字符，1.8×）；精排 Hit@1 .5951、Hit@5 .8647、MRR@5 .6982、
Coverage@5 .5343、AllGold@5 .2475。covered 提升 4.9pp 但 55% 的题仍不全 → 缺的是“没搜到的那一跳”，不是“放大命中的块”。

**B2 缺口驱动多轮（src/mh_agent_loop.py，deepseek-chat，max_rounds=2）**：gap-check 拆要点 → 判 covered → 缺失合成 query → 同一套 hybrid+精排 → parent 去重追加。
| 指标 | B1 基线 | B2 | 差 |
|---|---:|---:|---:|
| Coverage | .5343 | **.7272** | +19.3pp |
| AllGold | .2475 | **.4590** | +21.2pp |
| 平均 evidence 父节 | 4.43 | 7.15 | — |
| input tokens / 题 | 2,087 | 9,014 | 4.32× |
| output tokens / 题 | 29.9 | 272.3 | 9.10× |
| 平均延迟 (gap + 作答) | — | 1,753.5 ms | — |
| 官方 QA 词重叠 accuracy | .5663 | **.7055** | +13.9pp |
| 标点归一后 accuracy | .6780 | **.8563** | +17.8pp |
| 输出 INSUFFICIENT | 554 | 124 | — |

1003 题变好 / 0 题变差；平均 gap-check 1.83 次、query 0.89 条；停止：done 1788 / max_rounds 289 / no_new_evidence 127 / repeat_query 49 / parse_error 2。
分类型 Coverage（B1→B2）：inference .4531→.6817；comparison .6398→.8055；temporal .4928→.6761。
**结论**：gap loop 在“多跳 + 基线证据不全”的数据上有效，但成本 4.3× input、9.1× output；1220/2255 仍未覆盖全；null_query 未测；不设默认。
详见 `notes/035-multihop-b0-b1-b2.md`。


## 21. 更正：B2-child = B0（child top5）+ gap loop（2026-12-20）

> §20 的“B2”实际用了 B1 的父节初始证据（= B1+agent），不是计划中的 B0+agent。加 `src/mh_agent_loop.py --init child` 后重跑 2255 题：初始证据为 B0 精排 top5 child 块（5 块 / 4,519 字符，不展开）。

| 指标 | B0 精排（child top5） | B2-child | 差 |
|---|---:|---:|---:|
| Coverage@5 | .4919 | **.6805** | +18.9pp |
| AllGold@5 | .2239 | **.4106** | +18.7pp |
| 官方 QA 词重叠 accuracy | .5663 | **.6834** | +11.7pp |
| 输出含 INSUFFICIENT | 572 | 139 | — |
| input tokens / 题 | 1,271.4 | 5,805.9 | 4.57× |
| output tokens / 题 | 29.3 | 282.1 | 9.63× |
| 平均延迟 | — | 1,970.4 ms | — |

968 题变好 / 0 题变差；avg_gap_calls 1.90、avg_queries 0.93、平均 evidence 5→8.31 块；stop：done 1773 / max_rounds 366 / no_new_evidence 71 / repeat_query 44 / no_query 1。
分类型 accuracy（baseline→B2-child）：inference .897→.966；comparison .400→.466；temporal .348→.607。
对照 §20 的 B2-parent：Coverage .7272、AllGold .4590、accuracy .7055、input 9,014/题、1,753.5ms —— 父节初始证据质量更高但更贵。
详见 `notes/036-multihop-b2-child.md`。

## 22. P0/P1 工程栈：FastAPI + SQLite checkpointer / HITL + MCP / Function Calling（2026-12-20）

> 用户 m00700 批准加工程栈；本轮只写代码 + 本地 mock / 健康检查，**没有 LLM API 调用，花费 ¥0，没有新评测数字**。真实 `/api/ask` 仍未执行。Docker CLI 本机不存在，镜像未 build。详见 `notes/040-service-hitl-mcp.md`。

新增 `src/rag_service/`：`app.py`、`schemas.py`、`runtime.py`、`tools.py`、`mcp_server.py`；`src/mh_agent_loop_v2_langgraph.py` 加 checkpointer / interrupt 挂点。根目录新增 `Dockerfile`、`docker-compose.yml`、`.dockerignore`、`requirements-service.txt`。

**HTTP（FastAPI）**
| 端点 | 作用 |
|---|---|
| `GET /health` | `status/service/runtime_loaded/checkpointer/max_rounds`；不触发 runtime 加载 |
| `POST /api/ask` | `{question, thread_id?, review?}`；review=false 同步跑完，review=true 在每个 gap_check 后暂停等人工 |
| `POST /api/ask/{thread_id}/resume` | `{action}`：`continue` / `edit_query`(+query) / `stop` |

`needs_review` 的 `review` 里有 round / gap_done / evidence(前300字预览) / proposed_query / missing / queries / actions。continue 接受 gap 的提议或直接答（gap_done）；edit_query 改用人工 query 搜一轮再 gap_check；stop → finalize，stop_reason=human_stop。
SQLite checkpointer 默认 `out/rag_service_checkpoints.sqlite3`（`RAG_SERVICE_CHECKPOINT_DB` 可改）。测试验证了关掉 app 再重开同一 SQLite 后仍可用 thread_id resume。重复 thread_id →409；不存在 →404；已完成 thread 再 resume →409；非法 payload →422。服务没有 gold facts，不返回 Coverage / AllGold。

```powershell
$env:PYTHONPATH="src"
& "D:\anaconda\envs\minimind\python.exe" -m uvicorn rag_service.app:app --host 127.0.0.1 --port 8000
```
仅 `/health` 不加载模型、不花钱；首次 `/api/ask` 会加载 bge-m3/reranker 并调 DeepSeek，本轮没发。

**LangGraph HITL**：`build_graph(..., checkpointer=None)`；`make_initial_state(..., review_enabled=False)`。review_enabled=True 时 `human_review` 节点 `interrupt(payload)`，resume 用 `Command(resume={"action": ...})`；默认 false 时原控制流不变。修了一个 HITL bug：gap_check 的 `done=True` 分支必须清空上一轮的 pending_query，否则下一轮 review 会再次显示旧建议。

**工具（同一套实现两种壳）**：`search_kb(query, top_k=5)` 返回 rank/cid/title/chars/preview（500 字）；`get_evidence(cid)` 返回完整 chunk 文本。`FUNCTION_TOOLS` / `get_function_tool_schemas()` 为 OpenAI Function Calling format；`dispatch_tool_call(name, arguments, toolset)` 校验 JSON、拒未知工具/多余字段。MCP 用 mcp==2.3.0 的 `MCPServer` 暴露同名只读工具，server 名 `rag-eval-tools`；runtime 在第一次真正调工具时才加载。入口：`$env:PYTHONPATH="src"; & "D:\anaconda\envs\minimind\python.exe" -m rag_service.mcp_server`。

**本地验证（主环境 minimind Python；无网络/无 LLM）**
- `tools/test_rag_service_mock.py`：4 组 PASS。
- `tools/test_rag_service_mcp_mock.py`：list_tools schema、懒加载、search_kb/get_evidence 调用 PASS。
- `tools/test_rag_service_mcp_stdio_smoke.py`：真 stdio 子进程 initialize + list_tools PASS。
- `tools/test_mh_agent_loop_v2_langgraph_mock.py`：旧 10/10 回归 PASS。
- 默认 app：TestClient /health 200（runtime_loaded=false），空 question 422；真实 `uvicorn` 起在随机 localhost 端口 → GET /health 200 后关闭（未加载模型）。

**Docker**：python:3.11-slim + CPU torch，COPY `src`、`out/mh_chunks.jsonl`、`out/mh_embeddings.npy`；compose 挂 bge-m3 与 bge-reranker-base 只读，`rag_checkpoints` volume 到 /data，DEEPSEEK_API_KEY 由环境传入。YAML 已 parse、两个 out 文件已确认存在；**docker CLI 不存在，未 build / 未跑**，不能宣称容器验证。

**下一步（需批准）**：真实 `/api/ask` smoke 建议单独报题数、token 上限、耗时、验收；先不跑 300 题。旧实验 / 旧数字完全没改。

## 23. B2-parent 分层抽检 300 题：实际 usage 与费用（2026-12-20，已获批准）

> 用户 m01358 批准「按每种100题跑一遍」后的唯一一批：`--init parent --max-rounds 2 --model deepseek-chat --workers 8`，每类型 100 题共 300，seed=20261220；没有 baseline answers、没有扩量。exit 0，墙钟 177.9s；300/300 无 gap_parse_error / `__ERROR__`。详见 `notes/041-b2-parent-strat100.md`。

**实际 usage**：input 2,638,459（gap 1,669,579 + answer 968,880）、output 80,324（gap 69,097 + answer 11,227），总 2,718,783 tokens。按输入 ¥2/M + 输出 ¥8/M 粗估 **¥5.92**（5.276918 + 0.642592 = ¥5.91951），在预算 ¥6.04 内；比预估少 input 51,541 / output 2,476。gap ¥3.8919（65.8%），answer ¥2.0276。粗估未计缓存折扣，不是发票；没有调用 baseline answer。

| 类型 | n | Coverage 初→终 | AllGold 初→终 | strict accuracy | relaxed accuracy | input / output tokens | 粗估 ¥ |
|---|---:|---:|---:|---:|---:|---:|---:|
| inference_query | 100 | .4983 → .6958 | .16 → .33 | .97 | .99 | 991,465 / 25,859 | 2.1898 |
| comparison_query | 100 | .6600 → .8233 | .39 → .64 | .52 | .80 | 810,547 / 24,118 | 1.8140 |
| temporal_query | 100 | .4983 → .6783 | .26 → .41 | .61 | .75 | 836,447 / 30,347 | 1.9157 |
| **overall** | **300** | **.5522 → .7325** | **.2700 → .4600** | **.7000** | **.8467** | **2,638,459 / 80,324** | **5.9195** |

- 平均 gap calls 1.79、queries .86、最终 evidence 7.02 块、latency 3,798.2 ms；stop：done 239 / max_rounds 35 / no_new_evidence 21 / repeat_query 5；gained 125 / lost 0；answer_insufficient 17。
- 旧全量 n=2255 参考：Coverage .7272、AllGold .4590、strict .7055、relaxed .8563；分层抽检是同量级复验，**不是同题 A/B**，本轮也没有 baseline_answer 字段，不能宣称较 baseline 提升或外推全量。accuracy 是词重叠代理（strict 按空白词集合交；relaxed 去标点/压空白后再交），不是语义 judge。
- 新文件：`out/mh_b2_parent_strat100.jsonl`、`..._summary.json`、`..._accuracy.json`、`out/mh_b2_strat100_qids.json`、`..._manifest.json`；新工具 `tools/make_mh_b2_strat100_sample.py`、`tools/eval_mh_accuracy.py`；`src/mh_agent_loop.py` 加 `--qids-file` / `--plan-only`（默认行为不变）。旧全量结果未改。

## 24. D1：v2 最终证据补邻块，只重答 300 题（2026-12-20，用户 m01820 批准）

> 在 v2 300 题的最终 evidence 上加同文档 `chunk_index ±1` 邻块（不递归，去重按序），**只重答一次**：300 次 ANSWER 调用，`deepseek-flash`，thinking disabled；没有新检索/查询、没有扩量，也没有跑 D2 循环。详见 `notes/042-d1-adjacent-answer.md`。

| 指标 | v2 最终证据 | D1 加邻块后 | 变化 |
|---|---:|---:|---:|
| Coverage@5 | .681111 | **.759722** | +7.86pp |
| AllGold@5 | 116/300 = .386667 | **147/300 = .490000** | +31 题 |
| avg evidence / avg context chars | 8.827 / 7,988.6 | 19.993 / 17,973.9 | +11.167 块 / +9,985.3 字 |
| strict accuracy | 217/300 = .7233 | **226/300 = .7533** | +9 题 / +3.00pp |
| relaxed accuracy | 270/300 = .9000 | 271/300 = .9033 | +1 题 / +0.33pp |

- 分组 Coverage：early 200 .5392→.6458、AllGold 22→50；control 100 .9650→.9875、AllGold 94→97。分组 strict accuracy：early 159→161，control 58→65。
- strict 16 得 7 丢，relaxed 4 得 3 丢；186/300 条答案文本与 v2 不同；2 题 INSUFFICIENT（q2049、q2281）在 v2 也是 INSUFFICIENT。word-overlap 代理会受标点/改写影响，不是语义 judge。
- **实际 usage**：input **1,395,555**（cache hit 560,768 / miss 834,787）+ output **12,125** = **1,407,680** tokens；reasoning_out=0（300/300 thinking disabled）。按周日空闲价（hit .02 / miss 1 / out 4 元每百万）估 **¥0.894502**（全未命中 idle 上界 ¥1.444055；若按高峰价 ¥1.789005），预算 ¥2 内。价格按官方价目页估算，不是发票。
- 300/300 ok、无重试无 error、finish 全 stop；墙钟 ≈ 39.0s；平均单次延迟 726.6ms。缓存命中使实际估费低于事前 ≈¥1.55 的估计。
- **诚实边界**：Coverage/AllGold 提升是补证据后的机械指标（与离线 oracle 完全一致），不能当作模型能力变强；这是事后在 v2 最终 evidence 上重答，不是 v3 循环端到端结果。v2 用 `deepseek-chat` alias，D1 用 `deepseek-flash` + thinking disabled，accuracy 差值混杂 model alias 与 evidence 变化；词重叠代理微小上升不等于语义正确率。
- 文件：`tools/run_mh_d1_adjacent_answer.py`、`out/mh_b2_d1_adjacent_answer.jsonl`、`..._summary.json`、`out/mh_b2_d1_plan.json`、`out/mh_b2_d1_expanded_evidence.jsonl`；复用的 `out/mh_b2_v2_sample_replay_evidence.jsonl`。旧结果未改。

## 25. 跨资料多跳 Research Agent

> 新增独立入口，不改旧 /api/ask（那条仍只查 MultiHop 新闻）。同一套 LangGraph 服务层里实现 planner → Send 并行三库检索 → 证据合并 → assess 缺口 → 条件边回到下一轮 → 带引用 answer；结果另外只经 CLI runner 和本地 evaluator，没有新增网页/API。详见 notes/043-cross-research.md。

### 25.1 三库统一检索与图结构

- 三个 collection adapter：book；hetero；news（MultiHop 8198 chunk，bge-m3+BM25 RRF+bge-reranker，top5）。evidence 统一 id 为 collection:raw_id，如 book:c0001、hetero:api_peft_quicktour_0013、news:d229_c014。
- src/rag_service/cross_retrieval.py：CrossCorpusRuntime 共享本地索引加载，encoder/reranker 调用加锁，可承受 LangGraph Send 的线程 fan-out。三个库仍是各自独立索引、分别检索并合并 evidence，不做跨库相似度融合；2026-12-21 起 book 也使用共享 bge-m3 encoder，见 §26。
- src/rag_service/research_agent.py：build_research_graph(ask, search, ...)。planner 输出最多 1–3 个 {collection, query} 子问题；检索节点可并行；assess 看问题+已有证据+历史查询，输出 {sufficient, missing, next_queries}；重复 query 过滤；最多 3 轮检索，仍不足则标 max_rounds 后作答/拒答。answer 只准用上下文编号证据，引用格式 [collection:raw_id]；finalize 校验 cite 并在结果中算 n_refs / n_valid_refs / n_invalid_refs。
- src/rag_service/cross_budget.py：CostBudget 预占→结算。调用前用保守 token 估计占掉最坏成本，spent+reserved+worstcase 超上限即 BudgetExceeded、不发请求；按真实 usage 结算；异常 abort 保守计整笔预占。make_budgeted_ask 包装 runtime.ask，支持从已落盘结果恢复花费。
- tools/run_cross_research.py：逐题 append JSONL、可 --qids/--limit/resume、打印预算快照；--max-cost-cny 10 起；--api-timeout-sec 默认60，--api-max-retries 默认1（本夜成功配置 timeout=45、retries=0）。tools/evaluate_cross_research.py 纯本地 deterministic，不用 LLM judge。
- data/cross_research_questions.jsonl：冻结 20 题，8 parallel_multisource、6 serial_bridge、4 all_three、2 insufficient；每题带 required_collections、gold_by_collection、作者写的 regex checks、expected_abstain。所有 gold id 已在本地三库验证。
- mock/本地验证：tools/test_research_agent_mock.py 12/12 PASS；tools/test_cross_budget_mock.py 17/17 PASS；tools/test_cross_retrieval_smoke.py 本地加载三库检索 PASS；py_compile 过。

### 25.2 主 pilot：20/20 工程通过，但多轮反馈尚未被真正验证

- 配置：deepseek-chat，top_k=5，max_rounds=3，device=cuda，顺序 20 题；timeout 45s、retries 0。首段写到 cr01–cr16 后碰到外层 600s 超时，无残留进程；加 per-request timeout 后 resume 执行 cr17–cr20 成功（数据以最终 results.jsonl 为准）。
- 结果：20/20 status ok；18 条 answerable 全部 regex checks 通过 + 有合法引用（47 条 cite，0 条非法）；2 条预期不足题精确答 INSUFFICIENT。gold_evidence_all 16/20 是另一列机械诊断。
- 真实多源：16/20 的 evidence 来自 ≥2 个 collection。只有4题单库：cr12、cr13，cr19、cr20。

| 类别 | n | success | gold evidence all | multi-round | in / out |
|---|---:|---:|---:|---:|---:|
| parallel_multisource | 8 | 8 | 6 | 0 | 35,824 / 1,621 |
| serial_bridge | 6 | 6 | 4 | 0 | 24,958 / 1,195 |
| all_three | 4 | 4 | 4 | 0 | 25,535 / 1,004 |
| insufficient | 2 | 2 | 2 | 2 | 14,633 / 656 |
| overall | 20 | 20 | 16 | 2 | 100,950 / 4,476 |

- 全部 18 条可答题第 1 轮 sufficient。唯一 multi-round 的 cr19、cr20 是 originally expected_abstain，3 轮后 max_rounds 拒答。stop：sufficient 18 / max_rounds 2；rounds 1→18、3→2。**不能声称 gap-aware 多轮反馈带来收益；成功来自首轮 planner 多源分解**。
- strict gold 4个漏项：cr01 的 gold book:c0449 用相邻 book:c0450 近义替代；cr03 gold book:c0607 用相邻 c0608；cr12/cr13 只查了 news，没查 book c0673/c0680/c0680。不修改 gold；success 是作者 regex 自测，不是独立语义评测。

### 25.3 MultiHop-15 补测：真实 gap loop 触发了

- 动机：上面 20 题没有「第一轮不足→gap query→下一轮补上」。从 out/mh_b2_full.jsonl 2255 可答题按类型分层 random.Random(20261221) 各抽5（inference_query / comparison_query / temporal_query），冻结 data/cross_research_multihop15_questions.jsonl；同一跨库 agent、deepseek-chat、top_k5、max_rounds3、timeout45、retries0，子预算 ¥0.5。
- 15/15 ok；56 calls；input 141,741 / output 4,432；估 ¥0.318938；墙钟84.0s。**multi-round 7/15**（rounds1:8,2:3,3:4）；stop sufficient11/max_rounds3/no_query1；avg queries 2.867、evidence 12.13。
- 机械 Coverage** .7111→.7889**；AllGold 8→9 /15。7条 multi-round 中 3 条 coverage 上升：mhsp01 .6667→1，mhsp02 0→.3333，mhsp06 0→.5。类型：inference .7333→.8667（AllGold3→4），comparison .6→.7（AllGold2→2），temporal .8→.8（AllGold3→3）。
- 同一15题旧 B2-parent 全量参考值 .4722→.6444、AllGold2→5；跨库 agent 初始 .7111→.7889、AllGold8→9。但首轮子查询数、每查询top5→parent union、提示/预算不同，**不是同题受控 A/B，不可归因跨库**；也不评测语义正确率，没有 LLM judge。

### 25.4 成本与时间（预算价估算，不是发票）

| 批次 | n | calls | input | output | ¥ |
|---|---:|---:|---:|---:|---:|
| 主 pilot | 20 | 64 | 100,950 | 4,476 | 0.237708 |
| MultiHop-15 | 15 | 56 | 141,741 | 4,432 | 0.318938 |
| 合计 | 35 | 120 | 242,691 | 8,908 | **0.556646** |

- 按 input ¥2/M、output ¥8/M；占总授权预算 ¥10 的 5.57%，剩 ¥9.443354。无 blocked / rejected / 错误行；主pilot avg ¥0.011885/题，单条耗时之和 98.86s；补测 elapsed 合计 65.75s。没有后台任务残留。首段外层600s超时前可能有一次已发出但未记账的请求（若存在），这部分无 usage 证据、不在上表；预算预占从未超限。
- 文件：out/cross_research_v1_results.jsonl、out/cross_research_v1_run_summary.json、out/cross_research_v1_eval_summary.json；out/cross_research_multihop15_results.jsonl、..._run_summary.json、..._eval_summary.json、..._manifest.json；tools/make_cross_research_multihop15.py、tools/evaluate_cross_research_multihop.py。旧评测结果未改。
- **诚实边界**：n20 自己写的 regex rubric 只是工程 proof-of-concept，不是准确率 benchmark；n15 分层小样也不是预注册。未做同题 baseline 对照；没有新 FastAPI endpoint；没有统一 embedding 空间的混合检索；没做 D2 循环内邻块展开，也没用 LLM judge。下次若要补服务化或对照评测，必须先报规模/费用/耗时/验收并获批准。

## 26. 统一书向量到 bge-m3：90 题同题检索 A/B（用户 m02826 批准，2026-12-21）

> 只改书 698 块的 embedding，从 bge-small-zh-v1.5 换到 bge-m3；不切块、不改 BM25/RRF/rerank/去重。无 LLM API 调用：**0 calls / 0 tokens / ¥0**。详见 `notes/044-book-bge-m3.md`。

| 配置（同题旧→新） | Hit@1 | Hit@5 | MRR@5 | Coverage@5 | AllGold@5 |
|---|---|---|---|---|---|
| B 默认推荐：路由+精排+去重 | .6556→**.6667** | .8556→.8556 | .7283→**.7357** | .8444→.8444 | .8333→.8333 |
| 当前最优：路由+精排+去重 | .6778→.6778 | .8556→.8556 | .7394→**.7413** | .8444→.8444 | .8333→.8333 |

- 六配置 old→new 全表在 notes/044：A 路由+混合 .5667→.6444 Hit@1，但无精排三配置 Coverage/AllGold 有 -0.0056 到 -0.0222 的小回退。验收口径是预先写的「当前最优配置六项不低旧值」，不是所有配置都提高、更不是显著性；n=90 中 1 题=1.11pp。
- A/B 先逐题重放六配置的旧 bge-small，再只换 embedding。新索引 `out/book_embeddings_bge-m3.npy` 698×1024，sha256 `f8239e0986ea1449685cfd6b7d5fcc854338440c1c1cb6c1456f209041094c4f`；旧 `out/embeddings.npy` 未动。m3 查询 raw、无 bge-small 的 QUERY_PREFIX，max_seq_length=512、normalize。建索引 14.173s、全 A/B 64.01s。
- 验收通过后只切 `src/rag_service/cross_retrieval.py` 的 book 分支：载入新 1024 维 index，book 查询也用共享 `self.encoder`（bge-m3）；hetero/news、research graph、legacy `ask.py` 都未改。没有重跑 35 题跨库 agent 端到端，也没有生成准确率数字。
- 本地回归：`test_cross_retrieval_smoke.py` PASS，`test_research_agent_mock.py` 12/12，`test_cross_budget_mock.py` 17/17，py_compile PASS。
- 同时更正上方 §5.1 一处文档抄写错误：路由无精排 MRR 0.6915→0.6933；以 frozen `out/eval_v6_router.json` 和重放为准，不改原始结果。

## 27. Agentic RAG 要加的环节：GitHub 调研与顺序建议（2026-12-21，m03185）

> 只读调研 + 写报告：**LLM API 0 calls / 0 tokens / ¥0**；没有新建题、没有运行评测、没有改代码。详见 `notes/045-agentic-rag-stage-report.md`。

- **建议顺序（m03361 去重后）**：**P0-A** `context_resolve + clarify`（最近几轮历史→解析指代；仍不清就反问，不检索）→ **P0-B 术语候选**（升级现有 planner/dual：`possible_terms` 带置信度/多候选；可先用术语候选或先检索再读标题的 feedback；HyDE / Step-back / HyPE 暂缓）→ **P1-C** `retrieval_gate`→ **P1-D assess 校准**（原地升级逐 claim supported/partial/missing，限额重试沿用 next_queries；不另设 evidence_grader）。
- **已有、别重造（m03361 复查修正）**：`src/router.py` 的 LLM router 只在旧90题评价链（不在默认 `ask.py`）管「怎样检索」不是「要不要」；`rewrite.py` 的 dual 已输出 sentence+terms、第二路句向量+terms BM25、再与原句 RRF（README:58/88-89/119），**缺的是带置信度/多候选的术语及接进跨库**，不是缺多路/RRF；`research_agent.py` planner 已产 1–3 条按库子查询并拆复合题，assess 还会产 next_queries、是取证后的 sufficiency 不是检索前门；旧 `decompose.py` 早做「A和B」拆两条；SQLite checkpointer + interrupt 是 **v2 图**设施且 human_review 是审核者不是用户，跨库 runner 未传 checkpointer。
- **GitHub 证据**：RAG_Techniques 30,789★ 是 recipe 目录（Query Transformations / HyDE / HyPE / CRAG / Self-RAG）；jamwithai 11,310★ 源码是 guardrail→retrieve→grade_documents→rewrite_query（max_retrieval_attempts=2），但 guardrail 是领域外拦截、DECISION_PROMPT 在抓到文件里未接线、grade 只判相关不判足够；agentic-rag-for-dummies 4,430★ README 有 history→clarify→Send 并行；JEen-wang/Adaptive-rag 369★ 有 DIRECT；官方 Adaptive-RAG / Self-RAG 需训练分类器/7B critic+generator，8GB 不照搬。
- **教训**：v2 的 213 条 done_verified 只有 88 条 Coverage=1（125 条缺 gold fact）——不能把 LLM 「够」当验证；截图里延迟 -30%/准确率 +8pp 无出处，不引用。下一步先确认是否采纳 P0-A/P0-B 再建题。
- **m03361 重叠复查（只读，API 0 / ¥0，未改运行代码）**：真正仍缺的只有 **用户侧多轮 context_resolve+clarify**（跨库 state 无 messages/history，v2 interrupt 不能当已有澄清）与 **检索前门 retrieval_gate**（direct/refuse/clarify）；二者共用一个前门 owner，clarify 不判两次。P0-B 改为升级现有 planner/dual（possible_terms 带不确定性，接跨库），**不新增 decomposition/multi-query 节点**；P1-D 与 assess 同位置，只原地升级逐 claim 校准，不设第二 judge。详见 `notes/046-agentic-rag-overlap-audit.md`（notes/045 已勘误）。

## 28. Memory + retrieval gate 完整添加报告（m03577，2026-12-21，只读设计）

> 只读代码/文档并写设计：**LLM API 0 calls / 0 tokens / ¥0**；未安装包、未改运行代码、未建题/评测。报告 `notes/048-chat-memory-gate-report.md`；现成工具调研见 `notes/047-memory-gate-tools-survey.md`。

- 设计新增 **Chat Gateway**（拟 `rag_service.chat_app:app` 8001，`POST /api/chat`）作多轮前门：外层 ChatState.messages（LangGraph `add_messages`）+ SQLite checkpointer(thread_id)，**不改**旧 v2 `/api/ask` HITL 和既有 research graph；messages 只存用户可见问答。
- 有历史才调 LLM `context_resolve` → ready(resolved_question) 或 clarify；`semantic-router` 本地 gate 仅高置信白名单问候/对话管理→模板 direct，其余/低置信/异常→retrieve/fallback；然后才进现有 research graph（max_rounds=3）。
- 报告的 chat.v1 最终请求/响应 schema 含 thread/turn 幂等、clarify 状态、citations、原 research record、resolver/research 分项 usage；错误 422/404/409/429/502/503（带 usage）。每轮 CostBudget 必须覆盖 resolver+research；旧 evaluator 可复用 retrieve 轮的 `row.record=resp.research`，direct/clarify 另有分流。
- 边界：本报告是接口和验收设计，**未实现、未跑、无新数字**；先零 API 契约+mock，再另行申报小型多轮 pilot。待用户确认新 `/api/chat`、direct 白名单范围及先做 mock。

## 29. Chat Gateway 落地：多轮 memory + retrieval gate

> 按 `notes/048` 实现并本地验证：**LLM API 0 calls / 0 tokens / ¥0**；未安装 semantic-router、未跑真实 `/api/chat`、未建题/未评测。实现记录 `notes/049-chat-gateway-implementation.md`。

- 新增独立 `src/rag_service/chat_app.py:app`（默认 8001），**不动**旧 v2 `/api/ask` HITL 与既有跨库 research graph。外层 `ChatState.messages` 用 LangGraph `add_messages` + `SqliteSaver(thread_id)`（默认独立 `out/chat_checkpoints.sqlite3`），只存用户可见问答；最近 3 个完整轮次/3000 字。
- 新 `chat_schemas.py` / `chat_gate.py` / `chat_agent.py` / `chat_app.py`；`tools/test_chat_agent_mock.py` 用 FakeRuntime+临时 SQLite+TestClient。`POST /api/chat {message, thread_id?, turn_id?}`；新会话首轮**省略 thread_id**，用返回的 `chat-*` 续聊（显式未知 id 404）。`GET /api/chat/{thread_id}` 读已存 turns；`GET /health` 报 runtime_loaded/max_rounds/gate_mode/direct_enabled 等。
- 无历史 passthrough；有历史才调 LLM `context_resolve`，clarify 直接 `needs_clarification`、不 gate/不检索；resolved_question 才进 gate → retrieve/direct。默认 `RetrieveOnlyGate` 永远 retrieve；`SemanticRouterGate` 适配高置信白名单模板直答，未校准/无阈值/异常/非白名单均 retrieve。semantic-router **未安装**、未写 requirements、未校准；当前 app 不启用 direct。
- retrieve 响应嵌原 research record；顶层 citations 从答案中合法且实际引用的 `[collection:id]` 去重派生。direct/clarify research=null、citations=[]。每轮同一 `CostBudget` 包 resolver+research，usage 分项+total；cap 默认 0.10 CNY，估算价非发票；429 budget_exhausted、502/503 等带 usage。错误：422 invalid_request、404 thread_not_found、409 turn_id_conflict/thread_busy、429/502/503。同 thread/turn_id/同 message 幂等；不同 message 409。
- runtime 延迟到真正需要的节点：health、无历史 direct、校验错误不加载模型；有历史 resolver 和 retrieve 才需。失败 503 runtime_unavailable。当前 app 级 graph_lock 串行化 SQLite invoke/get_state，不是高并发基准。
- 环境变量：`RAG_CHAT_CHECKPOINT_DB`、`RAG_CHAT_MAX_ROUNDS`(3)、`RAG_CHAT_HISTORY_MAX_TURNS`(3)、`RAG_CHAT_HISTORY_MAX_CHARS`(3000)、`RAG_CHAT_MAX_COST_CNY`(0.10)、`RAG_CHAT_PORT`(8001)。启动（.venv 已装 FastAPI/langgraph-checkpoint-sqlite）：

```powershell
cd "D:\daima\python project\rag-eval"
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m uvicorn rag_service.chat_app:app --host 127.0.0.1 --port 8001
```

- 本地验证：`tools/test_chat_agent_mock.py` **10 组 PASS**（含澄清/直答回退/幂等/跨 app SQLite/共享预算/429/502/lazy runtime+503）；既有 `test_research_agent_mock.py` **12/12**、`test_cross_budget_mock.py` **17/17**；新文件 compile 语法 OK；真实子进程 uvicorn `GET /health` 200 且 runtime_loaded=false。
- **边界**：以上只是代码契约/mock/HTTP 冒烟，不是准确率或收益数字。没有真实 `/api/chat` LLM 联调、没有 semantic-router 安装/训练/阈值、没有 `tools/evaluate_chat.py`、没有新多轮 pilot。下一步若要真实调用或 calibrate，必须先另报规模/预算/耗时/验收并获批准。

## 30. Chat Gateway 真实 pilot：semantic-router 校准 + 回归 + 手写多轮（2026-12-21，已批 ¥2 上限）

> 用户 m04168/m04213 批准；新跑 **213 calls / 340,629 input / 13,193 output tokens / 预算价 ¥0.786802**（上限 ¥2，39.34%，不是发票；wall 167.9s，另模型加载约 23.2s），无超时/超预算。完整失败归因见 `notes/050-chat-gateway-pilot.md`。**这是一次 pilot，整体不是 all-GO；只能说旧 35 无回归、清晰短指代 6/6，有 3 个多轮 turn 未通过。**

### 30.1 先本地校准 gate，再跑真实 pilot

- 安装 **semantic-router 1.4.0** 到项目 `.venv`（Python 3.10）。真实运行用主 env 加载本地 bge-m3（CPU）作 encoder；新装包只在主 env 先 import `rag_service` 后可导入，重依赖仍走主 env。
- 新数据：`data/chat_gate_calibration.jsonl` 36 条（校准集）、`data/chat_gate_holdout.jsonl` 36 条（冻结留出，不调参）、`data/chat_pilot_multiturn.jsonl` 11 线程/27 问、`data/chat_pilot_multiturn_design.json`。旧 90 题的 10 条 colloquial 从未改写，不能当语义缺信息的口语测试；新多轮全是手写。
- gate：isotonic 校准，阈值 `.736842105263158`，产物 `out/chat_gate_calibrated.json` / `out/chat_gate_holdout_report.json`。Holdout 18 must-retrieve **全部未被误跳**；18 direct 的 17 被判 direct、1 条 goodbye 漏判回退 retrieve。报告 `gate_pass=false` 因它自加的「0 wrong-label」更严；事前对用户说的门（0 must-retrieve 误跳 + direct ≥15/18）达到。**真实 62 请求没有 route=direct，direct 只是本地 gate holdout 的结果，不是 /api/chat 端到端。**

### 30.2 真实结果（新文件，未覆盖旧结果）

- runner `tools/run_chat_pilot.py`（真实 `create_chat_app(...).TestClient`，进程内 HTTP；真 SQLite/真模型/真 DeepSeek）；无 API helper 测试 `tools/test_chat_pilot_helpers.py` PASS。新输出 `out/chat_pilot_summary.json`、`out/chat_pilot_regression_results.jsonl`（35）、`out/chat_pilot_multiturn_results.jsonl`（27）、`out/chat_pilot_checkpoints.sqlite3`。

| 段 | calls | input | output | 预算价 CNY |
|---|---:|---:|---:|---:|
| 旧 35 回归 | 122 | 251,464 | 8,956 | 0.574576 |
| 新多轮 27 turn | 91 | 89,165 | 4,237 | 0.212226 |
| 合计 | 213 | 340,629 | 13,193 | 0.786802 |

- 旧 35（20 自写 + 15 MultiHop）**35/35 gate retrieve**、读回一致；主 20：success 20/20，18 可答题 rubric 18/18，预期拒答 2/2，invalid refs 0；stops sufficient 18 / max_rounds 2。MH15：initial Coverage .6778 → final .7889、AllGold 9、multi-round 9、invalid refs 0。与早先同题轮次的 initial .7111 / multi 7 有小差别（模型采样非确定），不得宣称改善。
- 多轮：**24/27 turn 通过**。清晰指代 6/6 线程通过（resolved_question 锚点正确）；真歧义 **1/3**；跨轮双题 **1/2**。
  - `mt_a03.t2`：问「那它到底是哪种分布？」时未澄清，直接 retrieve/answer（原样保留两个候选，答两种）；**false pass**。
  - `mt_a02.t3`：用户补「我问的是 lora_dropout」后系统再问哪个示例。首轮答案列了 3 个官方示例（.1/.1/.05），所以本题 gold=0.1 不唯一；是题目/澄清设计问题，不能只怪模型。
  - `mt_x02.t3`：resolved_question 成功合并两问；但 planner 把 ResNet 子查询派给 **news**（错词 top-5）而不给 book，3 轮 18 条 evidence=14 news+4 hetero+0 book，assess 只续检索 news，max_rounds→answer INSUFFICIENT。是 planner 选库 + assess 不换库，不是记忆改写失败；usage 15,844 in/349 out/6 calls/¥0.034480。

### 30.3 结论

- 短期记忆链路真实串通了，旧 35 无回归，清晰短指代 6/6；但真歧义（3 线程只 1 全过）、跨轮合并（1/2）以及「闲聊端到端跳过」还**没有通过全流程验收**。不能写「四类都解决 / 准确率提升」。下一步先读 3 条 trace，考虑修 context_resolve 歧义判定、planner 选库/换库；任何再调 LLM 都要重新报规模/预算/验收并获批准。
## 31. Chat Gateway pilot 失败后的零 API 修复 + v2 复测申报（2026-12-21）

> 用户 m04785「行」：先修三处失败并本地测试，再申报新的付费小批。**本轮 LLM API 0 calls / 0 tokens / ¥0；无新准确率/成本数字；付费复测尚未获批准、未执行。** 详细 `notes/051-chat-gateway-fixes.md`。

- **歧义兜底**（`chat_agent.py`）：`RESOLVER_SYSTEM` 规则 4 要求前答列多个不同答案选项、用户只做单数指代时澄清。新增窄兜底 `_is_broadened_singular_followup(message, resolved_question)`：原句有指代词+单个疑问词，resolved 却擅自加了「各/分别/both」等多对象词 → `ambiguous_ready_guard` clarify，`resolved_question=None`，不进 gate/research。不是通用歧义检测器，未改响应 schema。
- **选库/换库**（`research_agent.py`）：planner 提示明确 book=中文教材概念/算法/数值结果，hetero=API/代码/配置，news=新闻事件；复合题按子句独立选库。assess 提示增加已搜/未搜库并优先真正换库，`ASSESS_USER` 新增 `Collections already searched / Not yet searched`。
- **确定性 fallback**：`_source_fallback_queries(question, all_queries, candidates, limit=2)` 只在 insufficient assess 已给非空候选、候选**全部仍在已搜库**、还有未搜库时触发：把原问题（≤300字）发给未搜库，排在候选前且总槽位仍为 2；模型已自己换库/无候选/已全搜/末轮均不触发。全部走正常 Send 检索；trace 增加 `n_model_next` 和 `auto_source_fallback`，不多调 LLM。
- **题面 v2**：v1 的 `data/chat_pilot_multiturn.jsonl` 和结果未改（sha256 a34628d…4e1dc7）。新 `data/chat_pilot_multiturn_v2.jsonl`（sha256 6eb5ce60…d51869c）11线程/27turn 只改 mt_a02：t1 明确「LoraConfig **quicktour** 使用示例」，alpha 期望 16→32，dropout 仍 .1；t3 anchor 改 quicktour。新 `design_v2.json` 记录原因：quicktour alpha32/dropout .1，package ref alpha16/.1，quantization alpha8/.05，v1 泛问的「唯一 gold .1」不成立。
- **本地验证（无 LLM API）**：`run_chat_pilot.py --multiturn-questions …v2 …` 不加 `--run` → exit0，VALIDATION ONLY；真实本地 CrossCorpusRuntime 用 v2 t1 原句搜 hetero top5，rank1 `hetero:api_peft_quicktour_0013` score .999384，含 `r=8, lora_alpha=32, lora_dropout=0.1`；rank2/4/5 是不同的官方值。原始题面直接召回检查，不是 planner 重写真实运行；`test_research_agent_mock.py` **15/15**、`test_chat_agent_mock.py` **11组**（.venv -B）、`test_chat_pilot_helpers.py` PASS、py_compile OK。证据 `out/chat_pilot_v2_*` 未生成（没跑）。
- **边界**：提示词和 fallback 只在 mock 验过，真实 LLM 是否照办未知；fallback 不纠正错误 sufficient，可能增加一轮 token；窄 guard 不是通用歧义检测；v2 改过一题，不能和 v1 硬作同题A/B。没有新通过率、准确率或费用。

## 32. Chat Gateway v2 真实复测（2026-12-21 18:41）：原三处过，两处新过度澄清，未全过

> 依据 m05013/m05014 对 §31 冻结方案说「继续」执行；同 runner/模型/gate/阈值/max_rounds3/top_k5，v2 题面，全新 v2 输出，未覆盖 v1。**只跑一次，不自动续跑。** 详细 `notes/052-chat-gateway-v2-result.md`。

- **实测花费**：200 calls / input 345,119 / output 12,305 / 共 357,424 tokens / 预算价 ¥0.788678（非发票；硬上限 ¥2.00，剩 ¥1.211322，39.43%），无 rejected/blocked/aborted；旧 35 ¥0.605254 + 新多轮 ¥0.183424；62/62 HTTP 200。wall 140.6s，runtime 加载 41.0s 另计（整个 job 约 193.5s）。上轮 213 calls / 340,629 in / 13,193 out / ¥0.786802；本轮不是同题同提示 A/B。
- **ACCEPTANCE GO=False（exit 1）**：旧 35 过门槛——35/35 retrieve、主20 success20/20（18可答 rubric全过）、预期拒答2/2、invalid refs0、MH15 final coverage .7222 / AllGold8（initial .6667，multi-round6）；但比上轮 MH15 .7889 / 9 低，虽然达标不能称没波动。读回一致。
- **多轮 25/27 turn**：clear_reference **4/6 线程（10/12）**、truly_ambiguous 3/3（9/9）、cross_turn 2/2（6/6）；比上轮 24/27 多 1 条但不是净成功。原三处 mt_a03.t2、mt_a02.t3、mt_x02.t3 全过本轮 rubric。
- **新失败两处（必须保留）**：① mt_c02.t2「那 r 呢？」：t1 答案列了 quicktour/LoRA用法/量化指南三个例子；resolver 返回 needs_clarification，问「哪个示例里的 r」，没检索；rubric 期望 completed 答 r=16。② mt_c05.t2「它主要用来消除哪种延迟？」：t1 答案先说 merge_and_unload，也提到 merge_adapter；resolver 追问「它指哪个函数」，没检索；rubric 期望 merge_and_unload 的推理/独立加载延迟。两次 clar 都是模型自写，不是固定 regex guard。
- **归因**：上轮同样 t1 答案列多对象，旧提示两条 t2 都通过；本轮加严 RESOLVER_SYSTEM 规则4后都追问，指向为修 a03 引入的过度澄清。两条 clear 标注本身也弱（前答确有多候选），不能静默改判通过。后续应先审数据口径（新版本重写唯一指代或改标 expected clarify）与规则边界；再跑要另报预算/验收并批准。
- 可讲「上一轮三失败这次都过、旧35达标、发现新 badcase」；**不可讲全部修好、准确率提升、27/27**。仍只是单次小样本 regex+citation存在性验收。

- **下一轮待批申报**：同 runner/模型/max_rounds3/top_k5；旧35回归 + v2 11线程27turn 共62请求、约210–240次模型调用；预计 input/output 按上轮 340,629/13,193 及新增轮次估算为约 ¥0.8–1.2，批次全局 CostBudget **硬上限 ¥2.00**；预计约3–6分钟含加载；不建 gate、不调阈值、不覆盖 v1、不自动复跑。验收：旧35按上轮门槛不退化；多轮 27/27 rubric、clear 6/6、truly ambiguous 3/3、cross-turn 2/2，a03.t2 clarify 不检索、a02.t3 答 quicktour .1、x02.t3 两个事实都带合法引用。即便全过也只是小样 regex+引用存在性，非语义正确率。详见 notes/051 §4。

## 33. Chat Gateway 多轮 v3：纠正 clear 标签、无 API 校验与待批复测（2026-12-21）

> 用户 m05110「继续」只授权延续上一条消息的零 API 数据口径审查。**本轮 LLM API 0 calls / 0 tokens / ¥0；没有 v3 真实结果，没有新准确率或费用；未自动执行上一行旧方案。** 详见 `notes/053-chat-gateway-v3-data-review.md`。

### 33.1 先撤回「过度澄清」的归因

- 回到 v1 输出：mt_c02 的 t1 已列 quicktour alpha32/dropout.1、package reference alpha16/.1、quantization alpha8/.05 三个不同例子。v1 t2「那 r 呢？」被 resolver 改写成泛问后只答 r16 并引 0019；旧 rubric 因答含 16 判过，但它其实自行选了其中一个例子。
- mt_c05 的 v1 t1 主要答 merge_and_unload，也提到 merge_adapter；v1 t2 把「它」解析成前者并答延迟，旧 rubric 判过。因此两条 clear_reference 标签都与前答的含混状态不相容。按严格语义，v2 的追问正确；「加严提示引起过度澄清、模型退步」不成立，已撤回。人工标注与 rubric 也需负这个责任。

### 33.2 v3 只修题面，不改提示词或代码

- 新 `data/chat_pilot_multiturn_v3.jsonl`（sha256 `1d7b02d864f8df5e362bb5f56ef57736a05e8d26c4ad175fe7009ddff402f144`，11 线程/27 turn，分组仍 6/3/2）与 `data/chat_pilot_multiturn_design_v3.json`。v1/v2 文件和输出不改、不混算。
- mt_c02.t2：「那 r 呢？」→「LoRA 文档的 Usage 示例里，那 r 呢？」；期望仍是 r=16。
- mt_c05.t1：「PEFT 的 LoRA 文档说，哪个函数能把训练好的 adapter 权重合并进 base model？」→「PEFT 的 LoRA 文档中，merge_and_unload 与 merge_adapter 两个函数，哪个不会在内存中保留 adapter 权重？」；t2「它主要用来消除哪种延迟？」不变，目标和 checks 不变（t1 旧正则会命中题面，仍是弱检查）。
- `tools/test_chat_pilot_v3_data.py` exit0 PASS：哈希、11/27、分组与 checks 不变、只改这两条用户句。runner 不带 --run 的 validation only exit0；未生成 out/chat_pilot_v3_* 结果文件；临时探针已删除。
- 真本地 runtime 原句：mt_c02.t2 的目标 `api_peft_package_reference_lora_0019` 排第4/5（候选改写排第3，不是第1）；mt_c05.t1 原句第1命中目标 `api_peft_package_reference_lora_0204`。只说明本地召回位置，不是端到端通过率。

### 33.3 下一批待批（未执行）

- 只跑 v3 的 11 线程/27 turn，不重跑旧35（代码/提示词没变，旧35在 v2 已达标）；同 runner、模型、gate、max_rounds=3、top_k=5。
- 按 v2 多轮子集实际 82 calls（resolver 16 + research 66）、77,128 in + 3,646 out、预算价 ¥0.183424 作参考：预计 ¥0.15–0.30，硬上限 **¥0.50**，约1–2分钟 + 模型加载几十秒。
- 验收：27/27 rubric、clear 6/6 线程/truly_ambiguous 3/3/cross_turn 2/2、a03.t2 澄清且无研究链、a02.t3 答 quicktour .1、x02.t3 两个事实合法引用、读回一致。新题面单次小样，不能与 v2 的25/27做同题A/B，不宣称模型提升。

## 34. Chat Gateway v3 真复测（2026-12-21 19:12）：27/27 通过，花费 ¥0.194420

> 依据 m05313「跑」：只批准 m05312 的 v3-only 11 线程/27 轮；不重跑旧 35，不调 prompt/模型/gate/阈值，硬上限 ¥0.50。详细 `notes/054-chat-gateway-v3-paid-result.md`。

### 34.1 账先报（预算价，非发票）

- 27 个 POST /api/chat 全部 HTTP 200；88 calls。input 81,558（resolver 8,514 + research 73,044）+ output 3,913（resolver 744 + research 3,169）= 85,471 tokens。
- **¥0.194420**（input ¥2/百万 + output ¥8/百万）；限额 ¥0.50，剩 ¥0.305580；rejected 0、blocked false、aborted null；wall 57.9s，runtime 加载 26.2s 另列。无自动续跑。
- 第一次误用 `.venv` 解释器在 import jieba 时失败，未创建 API 客户端：0 calls/¥0、无结果文件；该日志保存为 `out/chat_pilot_v3_attempt1_import_error.log`。改为主环境 `D:/anaconda/envs/minimind/python.exe` 后同一批准批次跑完。

### 34.2 验收：ACCEPTANCE GO=True

| 组 | 线程 | 轮次通过 | calls | input | output | 预算价 ¥ |
|---|---:|---:|---:|---:|---:|---:|
| clear_reference | 6 | 12/12 | 42 | 38,444 | 1,813 | 0.091392 |
| truly_ambiguous | 3 | 9/9 | 24 | 20,366 | 1,067 | 0.049268 |
| cross_turn | 2 | 6/6 | 22 | 22,748 | 1,033 | 0.053760 |
| 合计 | 11 | **27/27** | 88 | 81,558 | 3,913 | 0.194420 |

- 路由 retrieve24、clarify3；status completed24、needs_clarification3。真歧义组 mt_a01.t2/mt_a02.t2/mt_a03.t2 都是 clarify 且 research=null，第三轮补齐对象后通过。
- 纠正后两条：mt_c02.t2 答 r=16 并引 `hetero:api_peft_package_reference_lora_0019`；mt_c05.t2 把「它」解析为 merge_and_unload，答推理延迟并引 `..._0203`。a02.t3 答 quicktour lora_dropout=0.1（`hetero:api_peft_quicktour_0013`），x02.t3 同时答 3.5% 与 lora_alpha/math.sqrt(r)，3 条引用。
- 24 轮有 research，31 条引用，0 条不在当轮 evidence 的 cid 集合；11 线程读回 200、问题/turn_id 顺序一致、thread_id 唯一。引用合法只查存在，不查语义支持。

### 34.3 最小改动与边界

- `tools/run_chat_pilot.py` 新增 `--skip-regression`：本批只跑 v3，summary regression_rows=0，旧35 regression 文件未生成；skip 分支 acceptance 要求 27 行全过、三组均 true、读回一致、多轮 invalid_refs=0（由 response.citations 与 evidence cid 集合现算）。标准分支口径未改；prompt/模型/gate/阈值/max_rounds/top_k/v3题面未改。
- v1/v2/v3 输入 sha256 保持 a34628d7…4e1dc7 / 6eb5ce60…d51869c / 1d7b02d8…f402f144；旧 v1/v2 结果未覆盖。证据 `out/chat_pilot_v3_multiturn_results.jsonl`、`chat_pilot_v3_summary.json`、`chat_pilot_v3_checkpoints.sqlite3`、`chat_pilot_v3_run.log`。
- **不能说的话**：本批未重跑旧35；v3 改过两题，27/27 不是对 v2 25/27 的同题 A/B，不能归因某条提示修复或宣称准确率提升；永远是单次 27 轮、确定性 regex+引用存在性验收，不是语义 judge，不外推。详细见 notes/054。

## 35. 全流程检索明细日志、8 类多轮开发集与逐环节评测（2026-12-21 20:10；零 LLM API）

> 用户 m05579/m05582：最终验收改为 8 类 × 35 = 280 线程，先做 8 类 × 3 = 24 线程开发验证，最后接本地对话页手测。本轮只做零 API 准备，**LLM API 0 calls / 0 tokens / ¥0；未付费运行；没有新准确率或新费用数字。** 详细 `notes/055-cross-scenario-logs-evaluator-dev.md`。

### 35.1 新日志：旧版丢的不是「agent 能力」，是输出接口没回传候选

- 旧 record 只保存每轮最终 evidence 和每条检索的前 5 条 hit，精排前候选、精排 top20、去重前 top-k 在函数局部变量里被丢掉，**旧结果不能补算**。
- `src/rag_service/runtime.py:99` 加 `search_with_diagnostics()`；`src/rag_service/cross_retrieval.py:59` 的 `SearchResults(list)` 仍是普通 list，额外带 `.diagnostics`；`research_agent.py:132` 的 `retrieval_events` 逐事件带 `{collection, query, round, hits, error, diagnostics}`；`:437` 的最终 record 带 `retrieval_events`。事件不送进 prompt，planner/assess/answer 看到的文本和最终选中证据没变。
- `diagnostics` 的 `schema_version=1`：顶层 collection/route/top_k/n_pre_rerank/n_reranked/n_selected；`pre_rerank[]`（pool_rank, raw_id, rrf, vector_rank, bm25_rank, vector_score, bm25_score, n_paths）是送进精排的融合候选池，不是整库；`reranked[]`（rerank_rank, raw_id, pre_rank, rerank_score）是 top20；`selected[]`（rank, raw_id）是该 subquery 最终给的 id。news 的两个路径分可空。book 精排20→小节去重→top_k；hetero 精排20→top_k；news 原 MultiHop runtime 找候选→精排20→top_k。只存 id/排名/分数，不复制正文。

### 35.2 开发集 data/cross_scenarios_v1_dev.jsonl：24 线程 / 52 轮 / 8 组

| 组 | 线程 | 轮 | 设计要测什么 |
|---|---:|---:|---|
| clear_reference | 3 | 6 | 前一句的指代/省略要落到唯一对象，再检索所需库 |
| true_ambiguity | 3 | 9 | 第2轮先澄清不检索，第3轮对象补齐后作答；3 个 clarify |
| cross_turn_synthesis | 3 | 7 | 用前答数值+新证据或把多条前答一起用 |
| parallel_two_source | 3 | 6 | 一题里两个独立子事实分属两个库 |
| bridge_two_source | 3 | 6 | 一库的实体指向另一库的实体 |
| three_source | 3 | 6 | 一题需要 book+hetero+news |
| gap_second_round | 3 | 6 | 第1轮 gold coverage<1，要 assess 后补到全部 gold；3 个 expect_gap |
| insufficient_abstain | 3 | 6 | 只有定性陈述没有数值，必须精确答 INSUFFICIENT |

- 合计 clarify=3、abstain=6、应答题轮=43、expect_gap=3。数据 sha256 `1acf4995536635f2bb5c475edbd4b32d2a1de8e7d029d3ab384118b52f0e0fff`（28896 B）；`data/cross_scenarios_v1_dev.design.json` 记哈希、来源与边界。部分题改写自已暴露的 MultiHop-15/跨库题，**只做 dev 不进 final**；每类3线程不能报稳定准确率。

### 35.3 逐环节 evaluator：base / stage / full

`tools/evaluate_cross_scenarios.py` 离线读原始结果和冻结数据，不调模型；`tools/run_cross_scenarios.py` 是逐轮 HTTP runner。

- `base_pass`：HTTP 200、route/status 对、应答题的答案正则通过+非拒答+合法引用+有证据；预期拒答要 abstain=true 且答案精确 `INSUFFICIENT`；预期 clarify 要有澄清文字且 research=null、无引用、research 调用 0。引用从 answer 的 `[collection:id]` 数，和 response.citations 及 record 的 n_refs/n_invalid/n_unique 对齐；只查存在性。
- `stage_pass`：diagnostics 齐；每个事件 hits 并集=最终 evidence=cid 集合；selected 集合=最终 evidence；轮数一致；应答题 sufficient=true、stop_reason=sufficient、最终覆盖全部固定 gold；拒答 sufficient=false+abstain=true+有检索；expect_gap 要求第1轮 coverage<1、轮数≥2、最终到全部 gold。
- `full_pass` = base_pass 且（clarify 按同法通过，或 retrieve 的 stage_pass）。逐阶段 coverage：pre_rerank→ reranked→ rerank_topk→ final；另有 first_round_coverage、round_count、new_gold_by_round、dedup_or_cut_gold、plan_coverage 与 missing_planned_collections。平均 candidate coverage 只算 43 个应答题轮；拒答的参考上下文另算。
- **边界**：answer 是确定性关键词/数值正则，不是语义裁判；gold 是一个定位用固定集合，不是所有可接受证据的穷举；它衡量检索链路与固定流程约束，不能宣称线上一般准确率。

### 35.4 本轮零 API 验证与下一批待批

- PASS：`test_cross_scenario_dev_data.py`（24/52/8组/hash）；`test_cross_scenarios_eval.py` 26/26（修了 abstain 测试 fixture 和 clarify 分支 references_in_answer 未初始化）；`test_retrieval_diagnostics.py` 4/4；`test_cross_retrieval_smoke.py`（本地三库检索，加载21.8s）；`test_research_agent_mock.py` 15/15；`test_chat_agent_mock.py` 在项目 `.venv` Python 下 11 组 PASS；`test_chat_pilot_helpers.py` PASS；`test_cross_budget_mock.py` 17/17。py_compile、`git diff --check` exit0。
- runner 无 --run：exit0 `VALIDATION ONLY`，24线程/52轮；输出 results/summary/checkpoint 三个默认文件都不存在。本轮无后台任务，旧结果未被改。
- **待用户明确批准（尚未跑）**：只运行这 24 线程/52 轮的开发验证批，不重跑旧35/旧27轮、也不跑最终 280。同 `/api/chat`、模型、gate、max_rounds=3、top_k=5。按历史实际单题成本，预计 **¥0.4–0.9**，共享 CostBudget 硬上限 **¥1.5**（CLI `--max-cost-cny 1.5`）；预计 2–5 分钟调用 + 加载约 40–60 秒。验收看：是否 run_clean、52轮 base/full、8组各自通过、各阶段 coverage、plan库覆盖、3个gap是否真的第2轮补回、3个clarify、6个拒答、无效引用、calls/usage/费用及错误；失败只归因，修后再跑另批。
- **仍待后续**：开发批实测后写独立新题 final=8×35=280 线程（与 dev 不共题），另报费用另等批准；最后接本地页面供手测，手测不计最终分数。

## 36. 跨场景多轮开发批真跑（2026-12-21 20:16；m06020「跑」批准；¥0.677548）

> 按已申报的 24 线程 / 52 轮开发批执行一次，硬上限 ¥1.5；不重跑旧 35 / 旧 27，不生成或运行最终 8×35=280。详细见 `notes/056-cross-scenarios-v1-dev-result.md`。

- **花费**：191 次模型调用；input 292,634 + output 11,535 = 304,169 token；预算价 **¥0.677548**（input ¥2/百万 + output ¥8/百万，非发票，未计缓存）；上限 ¥1.5，剩 ¥0.822452；rejected_calls=0、blocked=false、aborted=null。52/52 个请求成功、24/24 线程读回一致、无检索错误、无效引用 0；wall 133s，准备 22.5s。输入数据 sha256 `1acf4995536635f2bb5c475edbd4b32d2a1de8e7d029d3ab384118b52f0e0fff` 未变。
- **结果**：轮基础通过 45/52、完整通过 **41/52**；线程 18/24、16/24。澄清 3/3、应答题基础 37/43、完整 34/43、预期拒答基础 5/6；43 个应答题中 42 个最终判证据足够；全部固定标准证据命中的应答题 37/43；预期第二轮补证 3 个只成 1 个；多轮轮次 9。停止原因：足够 44、max_rounds 3、no_query 2。**阶段 pass 只适用于 49 个检索轮：40 通过、9 不通过，3 个澄清轮不适用；完整 41 = 基础且阶段通过 38 + 澄清 3。** 不要写成「阶段 44/52」。
- **阶段覆盖（43 应答题轮平均）**：精排前池 .937984 → 精排前 20 .937984 → 精排后前 5 .910078 → 最终 .910078；第一轮 .867442。计划所选库平均覆盖 .979592，2 个检索轮缺一个计划中的库。答案内引用 83 处、去重引用值 75、无效 0（只查存在性）。分组成本见 summary / notes 056。
- **11 个完整失败**：dev_synthesis_01.t3、dev_parallel_02.t1、dev_bridge_03.t1、dev_bridge_03.t2、dev_three_02.t2、dev_three_03.t2、dev_gap_02.t1、dev_gap_03.t1、dev_gap_03.t2、dev_abstain_02.t1、dev_abstain_02.t2。主要归因：**4 个 record 同时 sufficient=true 与 abstain=true**（synth01.t3、bridge03.t1、bridge03.t2、abstain02.t1）；其中 3 条应答题的最终证据确有答案句子，回答却精确输出 `INSUFFICIENT`。synth01.t3 关键 gold 精排前排 2、精排后掉 6 被 top5 截掉。bridge03.t1 只查 news 漏 book。
- **可能的评测问题（不事后改分）**：parallel02.t1 的「仅训练 LoRA 偏置参数」被只认英文 lora_only 的正则漏判；three03.t2 的「设为 0」被只认 zero/零 的正则漏判；abstain02.t2 题面要求「按资料不足处理并简述」但检查只认精确 `INSUFFICIENT`；three02.t2 固定 gold 含 11-21 另一篇文章，而题面限 12-05 文章，答案已引 12-05 的新闻块；gap03.t1 用了 d044_c006 而 gold 要 d044_c005，全文看前者没有 stated 的「只到场没提公开感情」论点，不能直接当误伤。gap03.t2 三轮无 gold、最终拒答，是多轮续接失败；gap02.t1 第 3 轮才补到，不满足第 2 轮。
- **边界与下一步**：这是开发诊断，不是最终成绩；完整 41/52 不能外推。下一步只做零 API：修两条明显正则漏判、解 abstain02.t2 题面与检查冲突、复核两条可疑 gold、对 4 处判断/回答矛盾记录不改分。任何新模型调用（重跑或 280 最终验收集）都要另报规模/预算/验收并等批准；final 8×35=280 尚未写题/运行，本地手测页尚未接。详见 notes/056。

### 36.1 四项固定检查/标注修正与同回答离线重评（2026-12-21；零新增 API；m06181 复核）

回读 11 条完整失败后，**仅 4 条确认是固定期望写错或过窄**；不能称全部为规则问题，检索/规划/多轮/判定与回答矛盾仍在。v1 文件与已跑结果未改；另存 `data/cross_scenarios_v1_dev_v2.jsonl`（sha256 `0315794ae50728a8ff4e0620f773ae151fe17d393c110128dabc6e04fdf74137`），只改 4 个轮次：

- `dev_parallel_02.t1` 的 `bias_lora_only` 检查增加匹配「仅训练 LoRA 偏置参数」；`dev_three_03.t2` 的 `b_zero` 检查增加「设为/设成/设置为/置为 + 0」（不匹配「设为 10」）。
- `dev_three_02.t2` 的固定 gold 删去不属题面 2023-12-05 的 `news:d054_c002`（该 11-21 文章仍为 `dev_bridge_02.t1` 的 gold），保留其他四项。
- `dev_abstain_02.t2` 题面删「并简述」，只问准确数量；检查未改。旧回答未按精确 `INSUFFICIENT` 拒答，重评仍失败，不能当作新题面已生效的证据。

离线只重评同一份 `out/cross_scenarios_v1_dev_results.jsonl`（sha256 `7d9935ea…af394c8c`），未调用模型、未改评估器/runner/prompt。新 summary `out/cross_scenarios_v1_dev_v2_rescore_summary.json`（sha256 `771973bc…378e24f6b`）：轮基础通过 45/52→**47/52**、轮完整通过 41/52→**44/52**；线程基础 18/24→20/24、线程完整 16/24→19/24；只有 parallel02.t1、three02.t2、three03.t2 三条由不完整通过变为完整通过。平均精排后前 5/最终覆盖 .910078→.914729，首轮 .867442→.872093；拒答、gap 补到 1/3、多轮 9 不变。以上是**同回答重评，不是重新跑出来的模型成绩**。

修正后仍失败 8 条：synthesis01.t3、bridge03.t1、bridge03.t2、gap02.t1、gap03.t1、gap03.t2、abstain02.t1、abstain02.t2。本轮零 LLM API 调用/0 token/¥0；`tools/test_cross_scenarios_v2_corrections.py` 通过，旧数据与 evaluator 回测（26 断言）通过。详见 `notes/057-cross-scenario-dev-v2-rescore.md`。未做付费复跑、最终 280 或手测页。


## 37. 跨场景开发集剩余失败的零 API 修正：提示词与来源补搜（2026-12-21 20:41；未付费）

> 用户 m06360「那就继续吧」之后只读记录、改代码、跑本地 mock 测试；**LLM API0 次调用 / 0 token/ ¥0**，原开发批仍 ¥0.677548。无新的模型回答，不能把本地测试叫新通过率。详见 `notes/058-cross-scenario-prompt-fallback-fix.md`。

### 37.1 从 checkpoint 看到的自动补搜

- 只读解开 `out/cross_scenarios_v1_dev_checkpoints.sqlite3` 的 798 个 checkpoint。`dev_gap_02.t1` 线程 `chat-270cf23e24a14f92be96` 有 36 个状态：第 1 轮模型只规划 1 条 news 查询；assess 返回 insufficient 并报 `n_model_next=1`，旧 `_source_fallback_queries`（来源补搜函数）把原问题发去 book 和 hetero，pending 里只剩这两条。模型原本的下一轮候选没有写入记录，无法还原原文。
- 第 2 轮 book、hetero 未找到 gold；下一轮 assess 后模型给出两条 news 查询；第 3 轮 news 找到 `news:d011_c001`，随后 sufficient=true。旧自动补搜挤掉模型候选并浪费一轮，但没有重跑就不能证明没有它第 2 轮一定命中。
- 旧记录共 6 条 assess 有非空 `auto_source_fallback`：dev_bridge_02.t1 r2；dev_gap_01.t1 r1；dev_gap_02.t1 r1；dev_abstain_02.t1 r1；dev_gap_03.t2 r1；dev_abstain_01.t2 r1。只读用图实际收到的 `research.question` 跑新线索规则：这些轮询问的库（book/news/媒体词等）全在已搜来源中，和未搜库交集为空，所以按新规则这 6 条都不会再自动补搜。

### 37.2 改了什么（`src/rag_service/research_agent.py` + mock 测试）

- `PLAN_SYSTEM`：题面显式点名书 / 章节或带日期新闻来源时，子查询要覆盖每个被点名且提供所需事实的来源，不得因为主体像新闻就漏。
- `ASSESS_SYSTEM`：公式和数字在证据中显式给出时可计算支持；但精确数量 / 数字 / 日期 / 百分比缺精确值时，像 `around 45` 的近似或相关值不算支持，`sufficient` 必须为 false。
- `ANSWER_SYSTEM`：出处名称、背景前提只当上下文，不当成还需要证据的待答事实；证据支持所问答案就回答；可用证据中明示公式和数字做简单计算并用该证据引用；只有证据不支持答案才输出 `INSUFFICIENT`，不能只因措辞不同或题面没重复前提就拒答。
- 新增 `_explicit_source_cues(question)`（显式来源线索函数，约 270–280 行，纯本地正则）：书名号 / 第 N 章节 / 教材等 → book；API、文档、函数、参数、默认 → hetero；TechCrunch、The Age、Fortune、新闻、报道、媒体等 → news。`2015 年的 ResNet 错误率是多少，rsLoRA 又改了什么？` 返回空集。
- `_source_fallback_queries`（来源补搜函数，约 236–267 行）：候选已有未搜库则原样返回；有显式来源线索时把未搜库限制到显式点名的库，交集为空就返回模型候选原样；否则仍保留模型第一条候选，只把剩余空位（最多 `limit-1` 条，limit=2）留给一条 / 两条用原问题的补搜。不再把补搜放模型候选前面或挤掉首条。
- `tools/test_research_agent_mock.py`（模拟测试）更新补搜顺序预期，加 3 个测试：显式来源同时保留模型查询、提示规则存在、图中显式 news 会抑制自动补搜。**未改** top_k=5、max_rounds=3、证据选择、evaluator、runner、问题数据、旧结果或价格。

### 37.3 本地验证与边界（全零 API）

- 主 Python `-B tools/test_research_agent_mock.py`：**18/18通过**（原 15 + 3），`py_compile` 通过。回归：dev 数据 hash 校验、evaluator 26 条断言、v2 修正测试、retrieval diagnostics 4/4、budget 17/17、chat helpers 通过；chat mock 11 组在项目 `.venv` 的 Python 下通过（主环境缺 `langchain_core` 是环境问题）。
- 只读静态核对 6 条旧自动补搜轮；这不是模型运行。**没有改后的新数字，44/52 仍是同回答离线重评的旧成绩**；模型是否少拒答、少早停、多补回 gap 全未验证。`dev_gap_03.t1` 的 yes 检查过松 / 早停 / 替代 gold 争议未改，`top_k=6` 未做。
- 建议但**尚未批准**：只重跑 `data/cross_scenarios_v1_dev_v2.jsonl` 的 24 线程 / 52 轮；同 chat 入口、模型、gate、max_rounds=3、top_k=5，不跑旧 35 / 旧 27 / final 280。上批实际 191 次调用 / input 292,634 + output 11,535 token / ¥0.677548；本次提示更长，预计约 ¥0.7–1.1，共享硬上限 **¥1.5**，2–5 分钟 + 加载约 40–60 秒。验收：52/52 请求成功、24/24 读回、无效引用 0、无超预算；逐组报 base / stage / full 通过数、三条 gap 补证、clarify 与拒答；与 44/52 仅是改提示词前后观察，非随机对照，不外推，不自动重跑。最终 8×35=280 与本地手测页仍未做。


## 38. 跨场景最终验收集：8 组 × 35 线程（2026-12-21；零 API 准备，待明确批准）

> 用户 m06623 要求不再重跑开发集、不再继续改提示词，直接准备最终验收批。本节只有数据编写、运行脚本标记与本地校验：**LLM API0 次调用 / 0 token/ ¥0**。最近一次真实跨场景开发批仍为 ¥0.677548；最终 280 线程尚未调用模型、没有结果。详见 `notes/059-cross-scenario-final-data.md`。

### 38.1 冻结数据与结构

- `data/cross_scenarios_v1_final.jsonl`：331,749 字节，280 线程 / 595 轮，sha256 `4bf63a08e5d423b46b2fb098101f882b2971dad25c05d391b943c0741187766e`。说明 `data/cross_scenarios_v1_final.design.json`，sha256 `9d4083e6a22d0f9088d5667d629fa4fd00f17a658c7095998f9edc2952574165`。
- 8 组各 35 线程；true_ambiguity 每组内每条 3 轮，其余 7 组每条 2 轮。线程编号和消息文本与开发集 `data/cross_scenarios_v1_dev_v2.jsonl` 的交集均为 0。

| 组名（含义） | 线程 | 轮 | 每轮期望 |
|---|---:|---:|---|
| clear_reference | 35 | 70 | 先讲对象，再追问属性；两轮完成检索并回答 |
| true_ambiguity | 35 | 105 | t1 列两个候选；t2 的单数指代缺少指定，要求澄清且不检索；t3 用户指定后完成回答 |
| cross_turn_synthesis | 35 | 70 | t1 查数值，t2 用上一轮数值做指定计算或比较，给出新回答和引用 |
| parallel_two_source | 35 | 70 | 同一轮问两个独立事实，需多个资料库联合取证 |
| bridge_two_source | 35 | 70 | 一个库的事实给出中间对象，再去另一库查它的属性；下一轮延续该实体 |
| three_source | 35 | 70 | 同一轮需 book + hetero + news 证据 |
| gap_second_round | 35 | 70 | t1 标 expect_gap；t2 接上一轮答案实体再问一个事实 |
| insufficient_abstain | 35 | 70 | 两轮都 expected_abstain，没有「并简述」 |

- 合计：clarify35 轮，abstain70 轮，answerable490 轮，expect_gap 35 轮；expect_gap 只在 gap_second_round 的 t1，clarify 只在 true_ambiguity 的 t2。
- 字段与开发集相同：thread 含 thread_id / group / scenario / turns；turn 含 turn_id / message / expect。expect 有 status、route、expected_abstain、required_collections、gold_cids、checks，按组可加 anchor_any、clarification_any、expect_gap。

### 38.2 来源与边界

- 本组不是随机抽样；由本地教材、技术资料、新闻切块与人工答案检查规则组合成新线程。部分事实关系、块编号和组合已在开发集、旧 20/15 条跨库试点、旧 90/135/2255 题库出现；**不能把它当盲测或泛化准确率估计**。
- gap_second_round 的 35 个情形改编自旧 MultiHop 题库中此前 initial_coverage<1 且 final_coverage=1 的案例，部分有 Google 推断链。expect_gap 是继承的旧流程标签；当前跨库规划首轮是否仍然缺证、第二轮是否补到，未运行不能确认，最终报告要按实际记录算。
- insufficient_abstain 问的是精确耗时、准确率百分数、参数量、融资额等，锚点段给出相关叙述但没有所问数字。尚未逐段证实三套资料的每个块都没有这个数字；真实模型若回答出来要按实际结果复核，不能先修正题目以制造通过。
- gold_cids 是固定标准证据块，不是全部可接受证据；拒答轮 gold 只是相关上下文。any_regex 和引用存在性检查不是语义判断，也不能证明引用支持句子。

### 38.3 零 API 校验与 runner 标记

- 新 `tools/test_cross_scenario_final_data.py` 通过并输出 `FINAL SCENARIO DATA TESTS PASSED`：检查文件哈希、280/595、8 组各 35、每线程轮数、唯一编号、route/status 一致、clarify 的字段、gold 所在资料库及编号存在性、所有正则可编译、35/70/35 计数、位置和已删除「并简述」。旧开发集哈希校验与 `py_compile` 也通过。
- `tools/run_cross_scenarios.py` 增加 `--phase final`（只标记最终批，默认仍 dev）。summary 写入 phase=final 与原文说明 `Frozen final acceptance batch; one run, no prompt or threshold tuning`（冻结最终验收批；只跑一次，不调提示词或阈值）。调用补全、筛选、预算逻辑、提示词、`top_k=5`、`max_rounds=3` 与阈值未改。
- 只做 validation-only：用主 Python `-B`，`--phase final --dataset data/cross_scenarios_v1_final.jsonl`，显式给最终输出路径（`out/cross_scenarios_v1_final_results.jsonl` / `out/cross_scenarios_v1_final_summary.json` / `out/cross_scenarios_v1_final_checkpoints.sqlite3`）及 `--max-cost-cny 9.0 --max-rounds 3 --top-k 5 --device cuda --gate-device cpu`，返回 0，打印 280/595、8 组各 35、max cost CNY 9.0 与 `VALIDATION ONLY: no API called. Pass --run to execute this frozen dataset.`；没有生成最终输出、summary 或 checkpoint 文件。若沿用默认开发输出路径，脚本因拒绝覆盖而退出 2，同样没有调用接口。此过程不加载模型。

### 38.4 拟议的付费最终批（尚未批准；本轮未运行）

- **范围**：仅这 280 线程 / 595 轮一次，走 Chat Gateway 和现有流程，沿用最近开发批的模型、gate 与阈值；计划 `--max-rounds 3 --top-k 5 --device cuda --gate-device cpu --max-cost-cny 9.0`。不重跑旧 35、旧 27 或开发集，不自动续跑；获批运行后不再改题面、提示词或阈值。
- **预计**：按开发批每组每轮实测花费外推 70 轮，input 约 3,374,470 + output 约 132,283 = 约 3,506,753 token；按输入 ¥2/百万 + 输出 ¥8/百万粗估 **¥7.81**，区间 **¥7.0–8.6**。硬上限建议 **¥9.0**；加上此前开发批 ¥0.677548，合计封顶 ¥9.677548，仍在阶段预算 ¥10 内，至多余 ¥0.322452 给后续手测。预计串行 20–35 分钟，模型加载另计；以上是预算价估，不是发票，未计缓存折扣。
- **各组外推 / ¥**：clear_reference0.5399，true_ambiguity0.6251，cross_turn_synthesis0.5851，parallel_two_source0.7930，bridge_two_source0.8377，three_source1.1700，gap_second_round1.7285，insufficient_abstain1.5279；合计 7.8072。
- **执行验收**：595/595 次聊天接口 POST 为 HTTP 200（成功），280/280 个线程读回（GET 取回）与提交响应一致，invalid_refs0，无预算 blocked 或 aborted，实际调用数/用量/费用/耗时照实报告。
- **质量读数**：按组和逐线程报 base_pass、stage_pass 与 full_pass。stage_pass 只统计 560 个 retrieve 轮，35 个 clarify 轮不适用；base/full 覆盖全 595 轮。另报各组澄清/拒答命中、35 条 gap 首轮→最终覆盖及是否第二轮补到、每题每轮 pre-rerank→top20→top-k→final 四段覆盖、平均轮数/调用数。**这是确定性检查和固定 gold 覆盖，不是语义准确率；不预设质量分数一定过，不删题。**

> 当前状态：准备已完成并冻结；**最终 280 尚未获批也未执行**。向用户报清数据哈希、595 轮、预算/硬上限、耗时和验收口径后，等明确批准再只跑一次；之后接本地手测对话页（不计分）。

## 39. 跨场景最终验收批：一次性真跑结果（2026-12-21 22:04；m07259「开始」批准）

> **已被 §41 覆盖（2026-12-21 23:19）：以下 §39–40 为删括注前旧批的旧成绩、旧哈希与旧预算，已经不再代表当前数据或当前余额。** 旧批实际花费仍计入累计。
> 用户批准的是 notes/059 的冻结版本：仅最终 280 线程 / 595 轮一次，硬上限 ¥9.00。实际未重跑开发集或旧题，未改题面、提示词、阈值；只运行一次，无自动续跑。冻结数据与结果都没有事后改分。详见 notes/060-cross-scenario-final-result.md。

### 39.1 实际花费与执行验收

- **实际花费**：2,187 次模型调用；输入 3,447,005 + 输出 133,553（计费片段，token）共 3,580,558。按输入 ¥2/百万 + 输出 ¥8/百万的预算价 **¥7.962434**（不是发票，未计缓存折扣；输入 ¥6.894010 + 输出 ¥1.068424）。硬上限 ¥9.00，剩 ¥1.037566；被拒调用 0、预算阻断 false。比预测多 73,805 个计费片段（+2.10%），仍在预订区间 ¥7.0–8.6 内。
- **执行读数**：595/595 个聊天请求 HTTP200（成功状态）；280/280 个线程读回（GET 取回响应）与原响应一致。运行干净标志 true，无效引用 0，检索错误事件 0，中止 null。实际耗时 2,026.5 秒 = 33 分 46.5 秒，模型加载另计；22:04:01 完成。
- **预算账**：此前开发批 ¥0.677548 + 最终批 ¥7.962434 = 已用 **¥8.639982**（总预算 ¥10 的余量 **¥1.360018** 留给手测；见 §40）。
- **文件**：out/cross_scenarios_v1_final_results.jsonl（17,892,124 B，sha256 9cbe8c802e61cfe58775415a6507c4bb47b0cc8c38b315f0dbf2d5b7eb224a09）；out/cross_scenarios_v1_final_summary.json（1,603,517 B，sha256 24d164121ab4c00088e2cd72c0d46b0d882ba233d0581feff3fe40e24abe84ec）；out/cross_scenarios_v1_final_checkpoints.sqlite3（387,518,464 B，sha256 08f1e318f406edff78f02fbc3339affaaf216b5ba1fc121e700cd8dd2b7a7c58）；out/cross_scenarios_v1_final_run.log。独立从每行响应的用量字段重算总数，与汇总一致；所有 945 个响应引用编号都在该轮证据集合中。

### 39.2 冻结规则下的质量读数

**这里不是语义准确率。** 基础通过查路由、固定答案正则、拒答字段和引用是否存在；阶段通过查足够判定、停止原因和全部固定标准证据块是否覆盖；完整通过需要基础与阶段都满足（澄清轮按自己的期望查）。固定检查不是人工判答案意思；正则可能过窄，§39.4 列明。

| 组（中文含义） | 轮基础通过 / 轮完整通过 | 线程基础 / 线程完整 | 预算价 ¥ |
|---|---:|---:|---:|
| 清晰指代 | 64/70；57/70 | 29/35；24/35 | 0.692576 |
| 真歧义 | 100/105；89/105 | 30/35；25/35 | 0.728500 |
| 跨轮计算 | 63/70；60/70 | 28/35；25/35 | 0.705590 |
| 两库并列 | 59/70；53/70 | 24/35；21/35 | 0.902270 |
| 两库桥接 | 63/70；54/70 | 29/35；22/35 | 1.022378 |
| 三库合并 | 62/70；47/70 | 28/35；17/35 | 1.409536 |
| 第二轮补证 | 70/70；44/70 | 35/35；9/35 | 1.091622 |
| 资料不足拒答 | 58/70；51/70 | 25/35；19/35 | 1.409962 |
| **合计** | **539/595；455/595** | **228/280；162/280** | **7.962434** |

- 全 595 轮基础通过 539/595（90.59%），完整通过 **455/595（76.47%）**；280 线程基础 228/280（81.43%），完整 162/280（57.86%）。
- 35 个澄清轮基础/完整均 33/35；490 个应答题轮基础 448/490、完整 371/490（足够判定 463，固定证据全中 433）；70 个拒答轮基础 58/70、完整 51/70（足够判定仅 13）。实际路由：检索 556、澄清 39；期望应答却澄清 6，期望澄清却作答 2。
- 应答题每轮平均首轮覆盖 .849174；精排前候选 .987603 → 精排后前20 .987603 → 精排后前5（去重前）.954029 → 最终证据 .943354。最大下降在前20→前5（3.36 个百分点）。计划选库平均覆盖 .937726，516/560 个检索轮覆盖全部要求资料库；多轮检索轮 145/560。拒答轮相关上下文覆盖 .857143。引用只验证存在性，不验证是否支持句子。

### 39.3 失败的读数

- 基础失败 56 轮：20 轮有答案但固定答案检查没中；16 轮没有合法内联引用（用了数字编号或缺库前缀）；6 轮应答题误转澄清；2 轮应澄清却直接作答；12 轮预期拒答没按精确 INSUFFICIENT 输出或拒答标志不对。最后 12 轮多是中文解释资料没有该数字，并非全是不负责回答。
- 基础过而阶段没过 84 轮（触发项可重叠）：最终固定标准证据块未全覆盖 43 轮、应答题足够判定/停止字段不符 18 轮、预期缺证补搜前提未出现 25 轮、拒答轮足够判定为 true7 轮。
- 这些是冻结规则记账，未改；用于面试或简历时必须同时说规则缺陷，不能把 455/595 说成模型语义准确率。

### 39.4 事后复核：两类固定期望问题（非正式诊断值；不改冻结文件）

1. **「第二轮补证」35 条里有 20 条首轮已全中。** 这 20 条的首轮覆盖=1、足够判定=true、只跑 1 轮，冻结评估却硬要求首轮<1 且轮数≥2 才记补证，于是仅因前提未出现被阶段判失败；这不能证明模型在第二轮补到了证据。余下 15 条首轮<1：9 条完整通过，1 条最终全中但足够判定=false，5 条未补回。汇总中的「补到 10」含那条未通过充分性判定的。若只撤销这 20 条前提不成立的扣分，**诊断**完整通过 475/595（79.83%）。正式分仍 455。
2. **人工读原文发现 19 轮答案检查疑为过窄或错配。** 包括：6 轮「仅训练 LoRA 偏置」却只认英文 lora_only；3 轮 2×10^-5 用上标 10⁻⁵ 未匹配普通数字；3 轮回答「首次」但正则无「首次」；2 轮「设为16」被 \b16\b 词边界挡住；2 轮回答「…都快」但正则只认更快/快于；1 轮回答「表现力受限」而正则只认表达力/多样性；2 轮「boom」检查（问的是传闻硬件或收入增速）与题面错配。若仅撤这 19 条中的失败项，18 轮可过基础、14 轮可转为完整；若再把上述 20 条补证前提视为不适用，**诊断**完整通过 489/595（82.18%）。这 19 轮中仍有 final_par_30.t2 漏参数、final_three_25.t2 引别篇新闻等按冻结规则的真实失败。
- 以上是只读复核与假设记账：没有改数据、评估器、阈值或结果，没有再次调用模型。不得用 475 或 489 替代 455 的正式冻结读数；也不能用 455 当作语义正确率。

## 40. 本地手测页（已启动；未提问；不计正式分数）

> **本节是旧状态（2026-12-21 22:06）；手测页现已停止（§41.5），旧预算余量已失效，只作历史记录。**
- **入口 http://127.0.0.1:8001/**（/chat 同一页面）。页面标题「三库问证台 · 本地手测」。打开页面、读健康检查、查看旧记录不调用收费模型；在输入框写问题并点「发送问题」才可能调用。可点「新开一页」开新线程；同线程追问会带前面最多3轮、3000字的可见对话。
- **服务**：后台任务 pwsh-6bf1c6a61ca843e0；在项目根用主 Python 运行 tools/serve_chat_manual.py，监听 127.0.0.1:8001，日志 out/chat_manual_server.log。只读 GET 验证：首页 200、36,318 字符；健康检查 200，运行环境已加载，回复记忆为 SQLite 版，最多 3 轮，top_k=5（每查询取前5条），每轮预算上限 ¥0.20。启动约 30 秒就绪。
- **预算**：总预算 ¥10 − 已花开发批 ¥0.677548 − 最终批 ¥7.962434 = **手测余量 ¥1.360018**。每次提交的共享预算上限 ¥0.20，含指代改写（有历史时）与三库检索循环全部模型调用；实际按用量写入 out/chat_manual_spend.json，服务在总余量之外拒绝。最保守按每轮花到上限算约 6 个满额轮，多数轮低于上限；不保证固定可问多少轮。本页启动后尚未提交任何问题，手测花费 ¥0。
- 页面是 src/rag_service/static/chat_ui.html（纯内联、无外部资源），由 src/rag_service/chat_app.py 的首页路径提供；之前的静态页测试、手测预算测试、聊天模拟测试 11 组均通过。手测是你自己发问的演示，收支和表现不并入最终 280 的结果。详见 notes/061-manual-chat-page.md。
- 如果停止服务或要重启，对助手说一声。任何新的批量模型调用仍要先报清规模、费用上限、时间和验收并等明确批准。

## 41. 删去题面括注后重跑最终验收（2026-12-21 23:19；m07609/m07610「删了再跑一次，把原来的数据覆盖掉」）

> 本节覆盖 §39、§40 的旧成绩、旧文件哈希与旧预算。旧最终批的花费没有退回；当前手测服务已停止，端口 8001 不再监听。详细记录 notes/062-cross-scenario-final-gloss-rerun.md。

### 41.1 实际用量、费用与账本

- 本轮 2,171 次模型调用；输入计费片段 3,412,835 + 输出计费片段 132,790 = 3,545,625 个计费片段（token）。按输入 ¥2/百万 + 输出 ¥8/百万的预算价 **¥7.887990**（不是发票，未计缓存）；硬上限 ¥9.00，剩 ¥1.112010，被拒 0，阻断 false，中止 null。运行 1,917.8 秒（31 分 57.8 秒），模型加载另计；22:46:37 起，23:19:12 完成。
- 595/595 个请求 HTTP200，280/280 个线程读回（GET 取回）一致；无效引用 0、检索错误事件 0、运行干净 true。
- **累计真账**：开发批 ¥0.677548 + 旧最终 ¥7.962434 + 手测账本 ¥0.065646 + 本次 ¥7.887990 = **¥16.593618**，比原总预算 ¥10 多 **¥6.593618**。旧最终结果文件虽然被覆盖，那笔钱没有退。手测账本 out/chat_manual_spend.json 记录 21 次调用、输入 28,147、输出 1,169，22:35:02 已写入。
- 首次启动被 jieba 的 pkg_resources 弃用警告在加载期终止，0 次接口调用、¥0、未写结果；失败日志另存 out/cross_scenarios_v1_final_attempt0_no_api.log。成功付费执行仅一次。

### 41.2 唯一改动是题面去括注

- data/cross_scenarios_v1_final.jsonl 新 330,744 字节、sha256 `427aa9c905f386082f44dd97d38ed914ad134d9dbe4bd59123208ef4cc1c76d6`。在 595 轮中改 46 轮的 message，删 58 个英文词后的中文括注（23 类词）；其余题面、expect、required_collections、gold_cids、checks 不变，18 条非术语限定保留。数据校验 PASS。设计文件 sha256 `8c8d00d47303f040598060a2a51e67c087b4c9b6dafef80629a4cc29452a8e30`。
- 提示词、模型、检索前门、最多 3 轮、每轮取前 5 条、评估规则、阈值、runner 选择逻辑都未改。旧数据与旧 out 文件曾备份到 D:/DSH-data/workspace_history_chat/.tmp/final_pre_cleanup_20261221/；新结果验证和文档完成后已删除该备份目录（8 个文件）。

### 41.3 新正式读数（固定规则，不是语义准确率）

| 组 | 轮基础通过，旧→新 | 轮完整通过，旧→新 | 线程基础通过，旧→新 | 线程完整通过，旧→新 | 新预算价 ¥ |
|---|---:|---:|---:|---:|---:|
| 清晰指代 | 64→63 /70 | 57→56 /70 | 29→28 /35 | 24→24 /35 | 0.655434 |
| 真歧义 | 100→98 /105 | 89→89 /105 | 30→28 /35 | 25→24 /35 | 0.700530 |
| 跨轮计算 | 63→68 /70 | 60→62 /70 | 28→33 /35 | 25→27 /35 | 0.749600 |
| 两库并列 | 59→61 /70 | 53→56 /70 | 24→26 /35 | 21→23 /35 | 0.905012 |
| 两库桥接 | 63→61 /70 | 54→54 /70 | 29→28 /35 | 22→22 /35 | 0.985888 |
| 三库合并 | 62→64 /70 | 47→49 /70 | 28→29 /35 | 17→17 /35 | 1.369794 |
| 第二轮补证 | 70→70 /70 | 44→42 /70 | 35→35 /35 | 9→7 /35 | 1.091948 |
| 资料不足拒答 | 58→57 /70 | 51→54 /70 | 25→24 /35 | 19→22 /35 | 1.429784 |
| **合计** | **539→542 /595** | **455→462 /595** | **228→231 /280** | **162→166 /280** | **7.887990** |

- 澄清完整 33→35 /35；应答题基础 448→450 /490、足够判定 463→464、最终固定标准证据全中 433→434；预期拒答基础 58→57 /70；预期补证实际补到 10→8 /35；多轮检索轮次 145→137。
- 阶段平均覆盖（旧→新）：计划选库 .937726→.935921（全要求库 516→515）；精排前候选 .987603→.986226，精排前 20 条同 .986226；精排后前 5 条、去重前 .954029→.951446；最终证据 .943354→.942837；首轮 .849174→.860021；拒答轮相关上下文 .857143→.828571。引用总数 942→944、答案内引用标记 995→1,003，无效引用两轮均 0、检索错误两轮均 0。
- 当前输出：out/cross_scenarios_v1_final_results.jsonl（17,856,024 字节，sha256 `288ed18e96c0b8441b258904583e9d3814a984f47c278de1d7a731941d6cdf38`）；out/cross_scenarios_v1_final_summary.json（1,601,839 字节，sha256 `a122b34e2074aa5001be72ccf2464e389ab081a76308fb067ec04746239f5b56`）；out/cross_scenarios_v1_final_checkpoints.sqlite3（386,793,472 字节，sha256 `f12c348fa3e99db9c93cacaea5af7c9b435d0cd20b656a741ea5c5311b85a6b8`）；out/cross_scenarios_v1_final_run.log（137,130 字节，sha256 `145d819d88abfec59f77c978355218fe3186c10f2146870db0c264d148a7831c`）。

### 41.4 不能把新分数说成去括注的收益

- 只读配对对照 out/cross_scenarios_v1_final_gloss_ab.json（91,082 字节，sha256 `80b53f406bce37ca065429355232a29d8bd170b1857338f09c278920a12f7667`；脚本 tools/compare_cross_scenario_gloss_ab.py）对 595 个轮编号全匹配：题面改过的 46 轮基础通过 42→41、完整 37→36；题面没动的 549 轮基础通过 497→501、完整 418→426。整体 +3/+7 全部来自没改的题；改过的子集反而 −1/−1。
- 改过的 46 轮，基础通过状态：都过 39、变过 2、变不过 3、都不过 2；完整：都过 33、变过 3、变不过 4、都不过 6。两次不是随机对照，只是一次重跑，未改的题也有波动；**不能声称删括注提高成绩，也不能反过来说括注有害**。不能再把基于旧回答的诊断 475/489 当新成绩；没有重跑开发集、旧 35 / 27 条。

### 41.5 手测页与下一步

- 手测账本已有 ¥0.065646（21 次调用，22:35:02 写入）。重跑后，原总预算 ¥10 已不能覆盖真实累计 ¥16.593618；手测进程仍持按旧账单算出的剩余额度，因此本轮完成后已停止后台任务 pwsh-6bf1c6a61ca843e0，确认端口 8001 不再监听。停止前没有再提交问题，账本仍 221 字节，sha256 `54b778a50bf5d58443f8ec012856bd879fafe50c81c4c90db4716b8359dc9481`。
- 当前没有模型调用在跑。恢复本地手测或任何新批量要先由用户重新给预算并明确批准，不能再引用 §40 的旧“剩余 ¥1.360018”。如要恢复手测，须按真实累计账重新给出手测上限并重启服务。详见 notes/062-cross-scenario-final-gloss-rerun.md。

## 42. 跨场景最终评测规则修正 v2

> 用户 m07958 批准先修两类已确认的评分规则问题；本节是当前口径，v1 的 542/462 只作历史复核。详细记录 notes/063-cross-scenario-final-evalfix-v2.md。**本轮 LLM API0 次调用、0 个输入/输出计费片段、¥0.000000。**

### 42.1 改了什么

- `expect_gap` 的 v1 判定要求首轮覆盖<1、至少 2 轮、最终覆盖=1。35 条中 24 条首轮已全覆盖且有足够判定，只因前提没出现被记阶段失败。v2 只在首轮覆盖<1 且最终没有恢复时失败；这 24 条现在完整通过。余 11 条真首轮<1：7 条完整通过、4 条仍失败。
- 答案检查正则加 20 条人工读题面后确认的等价写法：2×10⁻⁵ 先做 NFKC 再匹配，并补「仅训练 LoRA 偏置」「两个」「同时使用」「表现力」「error」「16」「首次」「都快」「微软…lora」等。final_br_D6.t1、final_br_D7.t1 两条错置 boom 检查分别改为查 cuDNN/芯片、460 万/4.6m/放缓。
- `expected_abstain` 在 v2 接受精确 INSUFFICIENT 或明确用自然语言说资料没给出该信息；新增 semantic_abstain，只在预期拒答分支参与判定。12 条自然语言拒答转基础通过，final_abstain_29.t2 实际回答仍失败。它们都没有转完整通过，因为记录的 sufficient/ abstain 阶段字段仍不符。
- v1 数据/结果/原 summary 没改：原 data SHA-256 仍 427aa…c76d6，results 仍 288e…df38，summary 仍 a122…b56。新增 v2 数据 data/cross_scenarios_v1_final_evalfix_v2.jsonl（347,686 字节，sha d4e9792387a9ac44a8223081b428081af9adca430f30e96a32490cb41b4dbf40）：595 轮中只改 37 轮的 checks，题面/gold/route/abstain/gap 均同。新 summary out/cross_scenarios_v1_final_evalfix_v2_summary.json（1,553,716 字节，sha 7bbbe80823d180335bf4ad10f72502eb032e55a7c6300a6e6585766dd0956bb7）。
- 代码：tools/evaluate_cross_scenarios.py 增 rules_version="v2"（默认仍 v1 可复现旧分）；tools/evaluate_cross_scenarios_v2.py 为新入口；tools/run_cross_scenarios.py 之后默认导入 v2；tools/build_cross_scenarios_final_evalfix_v2.py 生成 v2；tools/rescore_cross_scenarios_final_evalfix_v2.py 只读旧结果写新 summary。

### 42.2 修正后的读数（仍是机械规则，不是语义准确率）

| 组 | 轮基础通过 旧→新 | 轮完整通过 旧→新 | 线程基础通过 旧→新 | 线程完整通过 旧→新 |
|---|---:|---:|---:|---:|
| 清晰指代 | 63→68 | 56→60 | 28→33 | 24→27 |
| 真歧义（105 轮） | 98→99 | 89→89 | 28→29 | 24→24 |
| 跨轮计算 | 68→68 | 62→62 | 33→33 | 27→27 |
| 两库并列 | 61→69 | 56→63 | 26→34 | 23→28 |
| 两库桥接 | 61→64 | 54→57 | 28→30 | 22→24 |
| 三库合并 | 64→69 | 49→52 | 29→34 | 17→19 |
| 第二轮补证 | 70→70 | 42→66 | 35→35 | 7→31 |
| 资料不足拒答 | 57→69 | 54→54 | 24→34 | 22→22 |
| **合计** | **542→576/595** | **462→503/595** | **231→262/280** | **166→202/280** |

- 轮基础 +34（12 自然语言拒答 +20 同义/格式 +2 错置检查），轮完整 +41（24 补证前提修正 +17 答案检查修正），无原通过变失败。澄清 35/35；应答题基础 472/490、足够判定 464、最终固定 gold 全覆盖 434；预期拒答基础 69/70；补到 8/35；多轮 137。
- 仍有 19 轮基础失败：8 缺合法引用、6 该答却澄清、4 内容错、1 应拒答却作答。73 轮基础过但阶段字段/证据未过。`base_pass` 是修正后的终答规则代理 576/595=96.81%；`full_pass` 还看过程证据，503/595=84.54%。两者都不是语义准确率。
- 回归：test_cross_scenarios_eval.py 旧 26 assertions、test_cross_scenarios_evalfix_v2.py 32 assertions、test_cross_scenarios_v2_corrections.py、final/dev 数据校验、py_compile 全过；本轮 zero API。

### 42.3 若只想看「最终答对率」要不要用 RAGAS？

- **不是必须，RAGAS 不是「正确答案」的判定标准，只是可选评分工具包。** 前四指标 faithfulness、answer_relevancy、context_precision、context_recall 都不等于最终二元答对率。RAGAS 也有 answer correctness/ factual correctness 等，但同样需要参考答案和独立 LLM 裁判，要花钱并校准。
- 当前数据只有 checks 和 gold_cids，没有逐轮参考文本答案。若只想报一个终答正确率：可先用修正后的 base_pass 当规则代理（576/595），但要说清它含格式/引用等要求，不是纯语义。要真判语义对错，须先写 595 轮参考答案或必须答中的要点，再调用独立裁判并人工抽检；这是新的付费步骤，需先报预算等用户批准，本轮未做。
- 不把旧中文书 90 题的 RAGAS 分数贴到本轮；也不要为了一个正确率名词把过程指标混进最终指标。
