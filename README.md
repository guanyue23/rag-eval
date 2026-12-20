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
| 路由 LLM 三动作，无精排 | 0.5778 | 0.8000 | 0.8667 | 0.6915 | 0.8444 | 0.8222 |
| 路由 + 精排 + 去重（当前最优） | **0.6778** | 0.8000 | 0.8556 | **0.7394** | 0.8444 | 0.8333 |

> 题集于 12/14 修订（d41 问法、d85 gold 段），以上九个数字均为修订后重跑；12/12 的旧数字（如 MRR 0.6865→0.7357）作废。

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

# 4. 生成侧 RAGAS（.venv；需要 DEEPSEEK_API_KEY；嵌入子进程用 base python）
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
├─ out/        chunks.jsonl  embeddings.npy  ragas_*.json（均不入库，可重建）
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

题集 `eval/questions_hetero_135.jsonl`：135 题 = 9 题型 × 3 文档类型 × 5 题（每格 3 dev + 2 test → dev 81 / test 54，27 格全覆盖；gold = chunk id，48 题有多 gold）。题型：term（术语）、semantic（语义）、number（数字）、comparison（对比）、aggregation（聚合）、conditional（条件）、multi_hop（多跳）、colloquial（口语）、false_premise（错误前提）。

| 配置 | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Coverage@5 | AllGold@5 |
|---|---|---|---|---|---|---|
| 纯向量 | 0.2815 | 0.4444 | 0.5259 | 0.3725 | 0.4103 | 0.3259 |
| 纯 BM25 | 0.3481 | 0.5259 | 0.5926 | 0.4456 | 0.4934 | 0.4074 |
| 混合 RRF | 0.3481 | 0.5778 | 0.6444 | 0.4651 | 0.5264 | 0.4370 |
| 混合 RRF + 精排 | **0.5407** | **0.6963** | **0.7259** | **0.6190** | **0.6251** | **0.5407** |

按 doc_type（Hit@1 / Hit@5，四列依次 向量 / BM25 / 混合 / 混合+精排）：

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

异构 135 题里 15 道 number 原为数值计算题；按用户决定（m08080）改写为**定位题**（题干指定文档/小节，gold = 该节全部 chunk，含子节）。`type` 仍为 number（保持 9×15），新增 `rewrite:"location"`；旧版备份 `eval/questions_hetero_135.numeric_v1.jsonl`。

| 配置 | 改写前 Hit@1/Hit@5/MRR | 改写后 Hit@1/Hit@5/MRR |
|---|---|---|
| m3 + 精排（全 135 题） | .5704/.8444/.6785 | **.5926/.8370/.6878** |
| m3 + 精排（number 15 题） | .6667/1.0000/.8167 | **.8667/.9333/.9000** |
| bge-small + 精排（全 135 题） | .4963/.7037/.5860 | **.5259/.7111/.6064** |
| bge-small + 精排（number 15 题） | .6667/.9333/.7833 | **.9333/1.0000/.9667** |

gold 总数 195 → 332（number 15 题 19→156 块）；**Coverage@5 / AllGold@5 新旧不可比**，只报 Hit@1/Hit@5/MRR。唯一 miss 是 ha41（m3+精排）；bge-small+精排 15/15 Hit@5。详见 `notes/025-number-to-location-rewrite.md`。

## 13. 父子块（small-to-big）落地（2026-12-19）

检索不变，仍是 top5 子块（chunk 级 Hit@1 .5926 / Hit@5 .8296 / MRR@5 .6841，表头修复后）。命中后把 top5 子块按 (doc_id, section) 归并成父节：取该节全部 chunk（按 chunk_index 排序），同节只出现一次，用整节 text 作为上下文。

实现：`src/parent_child.py`（parent_key / index_parents / expand_to_parents / expanded_ids）＋ `src/eval_hetero_parent_child.py`（读 `out/eval_hetero_135_bge-m3.json` 的 `results.hybrid_rerank`，写 `out/eval_hetero_135_parent_child.json`）。复现：`python src/eval_hetero_parent_child.py`。

| 口径 | @1 | @3 | @5 |
|---|---:|---:|---:|
| chunk 级 Hit（原检索结果） | .5926 | .7556 | .8296 |
| 父节级 Hit（top-k 子块所在父节含 gold） | .7852 | .9185 | .9704 |

expanded_coverage@5 .942，all_gold_expanded@5 .9185；平均 2.59 个父节 / 34.4 块 / 10,051 字（中位 8,417，最大 30,183）。按 doc_type 的父节级 Hit@5：api .9556 / faq 1.0000 / report .9556。父节级仍 miss：ha11、ha41、hr17、hr22。

**边界**：父节级 Hit@5 不是检索 Hit@5（它是返回单位放大后的证据覆盖率，两列要分开报）；整节上下文平均 1 万字，进生成前还需定预算（截断 / 只取 top-k 父节）。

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

v1 的 RAGAS：.9072/.7403/.7547/.8728（四项全低于基线）。补跑 v2/v3 的 RAGAS：v2 .9499/.7759/.6539/.9383，v3 .9377/.7703/.6922/.9403（faithfulness/answer_relevancy/context_precision/context_recall）；前三项（除 context_precision——上下文粒度不同，不可直接横比）与基线 .9428/.7695/.9383 基本持平，但成本 +22%/+7% → 仍不省。**结论：不用；默认链路不变。** 瓶颈是『模型自己判断证据够不够』这个 gate（若 oracle 只展开 24 道需要展开的题，可到 input 2,029、−35%）。详见 `notes/031-agent-lazy-expansion.md`。


## 17. 缺口驱动多轮检索（2026-12-19 夜，实验分支）

换了 gap 的定义：不问「这几块够不够」，而是把问题拆成要点，逐条检查**当前证据的原文有没有 [n] 支持**；缺的要点合成检索 query，用同一套 search_kb 再检索、父节去重追加、再检查（最多 2 轮）。

| 指标 | 基线（单轮 top5 父节） | gap 驱动（max_rounds=2） |
|---|---:|---:|
| expanded_coverage | .9321 | **.9706** |
| all_gold_expanded | 74/81 = .9136 | **77/81 = .9506** |
| 平均 input / output tokens | 3,136 / 75 | 7,663 / 170（2.44× / 2.27×） |
| 平均延迟 | 675ms | 1,440ms |

- 11/81 题拿到新证据（13 条 query），其中 **3 题 all_gold 从 false→true**：ha11、hf32、hr25；ha41（0→.6207）、hr22（0→.5）部分提升；失败 hr17、hr32 是缺口检查器第 0 轮自己判 done（漏报）。6/11 的额外检索没有提升 coverage。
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

新增数据：MultiHop-RAG（609 篇新闻 / 2,556 题，**可答 2,255**（=816 inference + 856 comparison + 583 temporal）+ 301 null_query 未计入）。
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
