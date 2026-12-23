# 多资料库 Agentic RAG 工程

在三类异构资料上做一条可复核的检索问答链路：**先做检索器和评测，再把单轮检索升级为会判断「证据够不够」的循环，最后加上多轮会话入口。** 仓库同时保留了失败实验、逐题结果和离线评估器，数字可以从 JSON 结果与题集回查。

> 「从零」的边界：结构切块、BM25、RRF、评测器和循环控制代码都在本仓库；文本向量模型、交叉重排模型和大语言模型使用公开权重或接口。没有使用封装好的检索问答链，也没有用向量数据库。

**完整项目总结报告（15 页）：** [阅读报告](docs/项目总结-RAG检索问答系统-v1.4.pdf) · [可编辑源文件](docs/report-v1.4/main.tex)

## 1. 一页速览

| 层面 | 评测规模 | 关键结果 | 口径 |
|---|---:|---|---|
| 教材库 `book` | 90 题 | Hit@1 **.6778**；MRR@5 **.7413**；Coverage@5 **.8444**；AllGold@5 **.8333** | 路由 + 混合召回 + 交叉重排 + 小节去重 |
| 技术资料库 `hetero` | 135 题 | Hit@1 .5926；Hit@5 .8296；MRR@5 .6841；Coverage@5 .7323；AllGold@5 .6444 | bge-m3 + BM25 + RRF + 交叉重排 |
| MultiHop-RAG 单库证据循环 | 2,255 题 | Coverage **.5343 → .7272**；AllGold **.2475 → .4590**；strict 准确率代理 .7055 | 父子块上下文；最大 2 轮；同一配置下首轮到终轮配对 |
| 跨资料库 Research Agent | 20 题主集 + 15 题补充 | 主集 20/20 规则通过，18 道可答题全部首轮结束；补充集 7/15 多轮，Coverage .7111 → .7889 | 手写题；规则检查 + 引用存在性检查 |
| 多轮聊天入口 | 280 线程 / 595 轮 | 轮基础通过 576/595（96.81%）、轮完整通过 503/595（84.54%）；线程基础 262/280、线程完整 202/280 | 冻结回答按修正后的 v2 规则离线重评 |

这张表回答两个不同的问题：**前四行看检索与循环有没有拿到标准证据；最后一行看给定规则下，多轮回答有没有按契约停下来、澄清、拒答或引对证据。** 它们都不是语义准确率——没有让独立裁判判断答案与参考答案是否等价。逐项定义见第 6 节。

## 2. 两阶段总览

```text
阶段一：把检索做扎实（单轮，可直接评测）
  资料 → 结构切块 → 索引（向量 / BM25） → 召回合并 → 重排 → top5 → 回答或交给下一阶段

阶段二：把检索变成 Agent
  用户问题
    ├─ 有历史对话 → 上下文改写；仍有歧义 → 只澄清，不检索
    ├─ 闲聊前门：高置信白名单 → 固定模板；其余一律检索
    └─ Research graph
         planner 拆子问题、按库选查询
            → retrieve_one 可多次分发
            → merge_evidence
            → assess
                 ├─ 不够 → 生成补搜索查询 → 回到检索，最多 3 轮
                 └─ 够了 → answer → finalize
```

阶段一回答「单次查得准不准」，阶段二回答「一次没查全时，系统能不能发现自己缺什么并决定下一步」。多轮入口额外处理指代、真歧义和闲聊分流。

## 3. 阶段一：多资料库检索

### 3.1 数据与切块

| 库 | 来源与规模 | 题集 |
|---|---|---|
| `book` | 《深度学习入门》正文 289 页、约 18 万字符；修复 PDF 抽取出的 707 个伪标题后保留 205 个标题，切成 **698 块**，平均 272.6 字、最长 394 字 | 90 题，9 种题型各 10 题 |
| `hetero` | 178 份 API 文档、FAQ、技术报告，切成 **6,288 块** | 135 题 |
| `news` | MultiHop-RAG 新闻语料，**8,198 块**，答案需要跨多个新闻块拼接 | 2,255 题 |

教材库的关键不是换更大的切块器，而是先把标题层级修对：Markdown 标题、目录式标题、页眉页脚与控制字符会制造伪层次；改完标题和段落边界后再按 360/280/50 字切块，确保最长块也在 512 个 token 以内的可读范围。切块质量与检索指标一起留档。

### 3.2 检索链路

1. **双路召回。** 原句经 bge-m3 编成 1024 维语义向量做稠密检索；同一句话经 BM25 做关键词检索。两路各自排序，用 RRF 把名次折成分数并合并；不把两路分数硬相加，因为分数量纲不同。
2. **数字编号走字面路。** 题面里有明确小节编号（例如「6.1.2」）时只走 BM25；向量对数字编号并不擅长。独立教材实验里还有三动作查询路由器：编号直查、原句检索、含糊描述先改写再双路；当前跨库 Research Agent 的 `book` 分支只保留「数字编号走 BM25，其余走向量 + BM25 + RRF」这条确定性规则，没有接入 LLM 路由器或双路改写。
3. **交叉编码器精排。** 粗排取前 20 条，用 bge-reranker-base 对「问题—块」逐对打分，重排后取前 5 条。向量粗排把问题和块各自编码、互不可见；重排让两者在同一个 Transformer 里交互，因此只在小候选池上用。
4. **小节去重。** 同一小节被多块命中时只保留最高分块，防止综述段同时提到两个术语造成题目看似命中、实际只读到一个主题。
5. **生成。** 教材旧单轮链路把前 5 块上下文交给大语言模型，要求逐句引用小节，资料不足要明确拒答。生成侧 RAGAS 四指标的旧 90 题读数：faithfulness .8801、answer_relevancy .6689、context_precision .7057、context_recall .6848；空答 25 → 5，拒答 20/20。这些是旧单轮链路的读数，不能贴到跨库 Agent 或多轮聊天结果上。

### 3.3 结果怎么读

- `Hit@1 / Hit@3 / Hit@5`：第一条、前三条、前五条中是否出现标准证据。
- `MRR@5`：标准证据第一次出现的名次取倒数后平均，排第一得 1，排第五得 .2。
- `Coverage@5`：该题所有标准证据单位里，前五条覆盖了多少比例，再对题平均。
- `AllGold@5`：所有标准证据都在前五条里的题目占比。
- 教材库最优读数来自路由 + 混合 + 重排 + 小节去重；同一批题从旧的 512 维 bge-small-zh 换成 bge-m3 后，默认配置 Hit@1 .6556 → .6667、MRR@5 .7283 → .7357，最优配置 Hit@1 .6778 不变、MRR@5 .7394 → .7413。当前默认配置仍保留数字编号路由；换模型并未让所有检索配置的 Coverage 都上升，无精排的几项有 -.0056 到 -.0222 的小回退。
- 异构技术库在 135 题上，纯向量、混合、混合 + 交叉重排三档都留有结果；最终报告取混合 + 重排：Hit@1 .5926、Hit@5 .8296、MRR@5 .6841、Coverage@5 .7323、AllGold@5 .6444。
- 教材与异构的分数来自不同题集、不同证据单位，不能横比高低，只看同一题集上的配对变化。

### 3.4 被数据否掉的假设也保留

查询分解、父块单轮、子块精排、扩候选池、语义路由判定是否口语、无条件双路改写都做过对照。多数没有净收益，代码和结果留在仓库里，默认开关不启用。阶段二的循环来自一个更具体的失败诊断：**不是每次都改查询，而是在第一轮找不到足够证据时，才让系统补搜索。**

## 4. 阶段二：从单轮检索到证据缺口循环

### 4.1 单库证据循环：MultiHop-RAG

多跳问题往往需要多个证据块。第一次只取前 5 个 child 后，系统把当前证据和问题交给 `gap_check`，由它输出还缺什么、下一条查询是什么；新证据合并去重，再判断一次。不超过最大轮数就必须停止，并把当前证据交给 `answer`。

| 配置 | Coverage | AllGold@5 |
|---|---:|---:|
| 混合召回 + 重排，单轮 | .4919 | .2239 |
| 子块命中后展开同节 parent，单轮 | .5343 | .2475 |
| 父块进入缺口循环，最多 2 轮 | **.7272** | **.4590** |

2,255 题上，循环前后 Coverage .5343 → .7272、AllGold .2475 → .4590，1,003 题变好、0 题变差；平均 1.83 次缺口检查、.89 条新增查询、终轮 7.15 个证据块。strict 准确率代理 .7055、relaxed .8563——只统计参考答案关键词重叠，不是语义判分。

**失败归因驱动的下一步。** 300 题小样里，系统自称「验证够了」的 213 题中只有 88 题 Coverage=1；细看 125 条失败，192 个缺失事实的标准块根本不在证据里，0 个是严格子串判定的误伤。同一文档其他块占 120 个，其中 47 个是相邻块。于是做了只重答的 D1 实验：对同一批最终证据补同文档 ±1 个相邻块后只重答一次，Coverage .6811 → .7597、AllGold .3867 → .4900。它说明「证据边界」是真实瓶颈之一，但不构成端到端新循环或准确率提升声明。

### 4.2 跨资料库 Research Agent

`src/rag_service/research_agent.py` 用 LangGraph 把流程写成状态机：planner 读问题和三类库的目录说明，输出 1—3 条 `{collection, query}`；状态图通过 `Send` 把每条查询发给一个 `retrieve_one`；`merge_evidence` 按 `cid` 去重；assess 再看证据是否足够，足够就 `answer`，不够就给最多 2 条补搜查询进入下一轮。最终 `finalize` 只检查回答里的 `[collection:raw_id]` 引用是否存在于本轮证据集合中——**不判断引用是否语义支持答案**。

主要读数：

- 主集 20 题：20/20 规则通过；18 道可答题全部在第 1 轮 `sufficient` 并给出合法引用；2 道预期资料不足题按 3 轮上限以精确 `INSUFFICIENT` 拒答；16/20 含全部标准证据；0 条无效引用。
- 因为 18 道可答题全部首轮就够，这版主集没有证明「多轮补搜比单轮更好」。补测 15 道 MultiHop 加题后，7/15 走过不止一轮，Coverage .7111 → .7889、AllGold 8 → 9；样本更小且题目不同，不能拿它和主集作配对比较。
- 调用计数上，一道正常题典型是 planner → assess → answer 共 3 次模型调用；需要补搜时增加 assess + retrieve 的轮次。
- 状态图的 `Send` 让多个检索节点在逻辑上分开排队，但所有本地向量模型和重排模型都被同一把 `RLock` 串行保护；不能宣称「并行检索提速」。

### 4.3 多轮 Chat Gateway

`src/rag_service/chat_app.py` 是独立的多轮入口，不复用旧的 `/api/ask` 线程数据。关键组件：

- **记忆。** `ChatState.messages` 用 LangGraph 的 `add_messages` 累积用户可见消息，`SqliteSaver` 以 `thread_id` 作为键；服务重启后仍能读回同一线程。最近 3 轮、3000 字用于上下文改写。
- **上下文改写。** 有历史时才调用 `context_resolve`：把「它」「那 r 呢」改成带对象的独立问句；若仍有多种对象且题面信息不足，返回 clarify 并停在前门，不检索也不引用。
- **闲聊前门。** 本地语义路由只在六类固定闲聊标签高分命中时返回 `direct`；其余、低置信、异常或未校准一律 `retrieve`。这个门只判断能不能用模板，不回答事实题、不选库、不代替澄清。
- **研究流程。** 可检索的轮次进入 `research_agent`，最大 3 轮、每库 `top_k=5`；最终响应的 `research` 字段保留完整记录、逐轮 trace 与引用，便于离线评估和读回。
- **调用限额保护。** 每轮有 `CostBudget` 和结构化错误；触发限制会停止继续调用，不会自动改题重试。

评测规则分两层：`base_pass` 看接口成功、路由/状态正确、应答题答案能通过题面关键词/数字正则检查且带合法引用，预期拒答必须标拒答，预期澄清必须只给澄清文字；`full_pass` 再加过程检查：逐轮诊断存在、最终证据含全标准证据、应答题充分性为真、预期拒答的充分性为假；标注需补证但首轮覆盖未满的题至少再查一轮并最终补到全部证据，首轮已全覆盖的题不再硬扣一轮。详细规则见 `tools/evaluate_cross_scenarios.py` 与 `tools/evaluate_cross_scenarios_v2.py`。

**最终读数（280 线程 / 595 轮，按修正后的 v2 规则对已保存回答离线重评）：**

| 单位 | 基础通过 | 完整通过 |
|---|---:|---:|
| 轮 | 576 / 595 = 96.81% | 503 / 595 = 84.54% |
| 线程（每轮都过才算线程过） | 262 / 280 = 93.57% | 202 / 280 = 72.14% |

补充读数：35 个预期澄清轮 35/35 基础通过；490 个应答题轮 472 个基础通过、464 个被判为充分；70 个预期拒答轮 69 个基础通过；35 个预期补证题里 8 题补到全部标准证据；137 轮走过不止一轮。全部 944 条引用/1,003 处引用出现中，0 条引向本轮证据集之外的 `cid`；检索错误事件 0。最终证据平均 Coverage .942837，首轮 .860021；计划阶段按库的覆盖率 .935921。

以上是规则代理，**不是语义正确率**。一个回答可以通过基础检查但关键词碰巧出现；完整通过也仍可能引用了不能支持结论的句子。v2 规则修正的是「首轮已全覆盖的补证题被硬要求第二轮」和「自然语言拒答/同义答案被过窄正则误伤」两类规则问题；数字改变不代表模型重新生成过答案。

### 4.4 逐层诊断

每次检索不是只看最后 top5。`retrieval_events` 记录 `pre_rerank`、`reranked`、`selected` 的编号、名次与分数，评估器逐层算标准证据覆盖率：平均从精排前 .9862 → 精排后 .9862 → 最终 .9514。掉点是证据在重排后被截出 top5 或根本没进候选；分不清是检索没找到、还是循环不会补时，就回看每轮查询与充分性判断。

## 5. 工程化

- **FastAPI 服务。** 早期 MultiHop 服务在 `src/rag_service/app.py`：`GET /health`，`POST /api/ask`，`POST /api/ask/{thread_id}/resume`；开启 `review=true` 会在缺口检查处 `interrupt`，人工可选继续、改查询或停止。该入口与 4.3 的多轮聊天入口是两套独立服务，别混用。
- **多轮聊天服务。** `src/rag_service/chat_app.py`：`POST /api/chat`、`GET /api/chat/{thread_id}`、`GET /health`，并带一个本地手测页 `src/rag_service/static/chat_ui.html`；默认端口 8001。
- **MCP / Function Calling。** `src/rag_service/mcp_server.py` 暴露 `search_kb` 和 `get_evidence` 两个工具；`tools.py` 给函数调用提供同构的输入模式。真实 stdio 子进程只做了握手与列工具冒烟，没有把 MCP 工具接进默认在线调度器。
- **容器与检查点。** 根目录有 `Dockerfile`、`docker-compose.yml` 和 `requirements-service.txt`；检查点存 SQLite，可用 `RAG_SERVICE_CHECKPOINT_DB` / `RAG_CHAT_CHECKPOINT_DB` 改路径。当前**没有执行过镜像构建验收**，不要把它当已验证部署。
- **本地测试。** `tools/test_*mock*.py`、`test_research_agent_mock.py`、`test_chat_agent_mock.py`、`test_rag_service_mcp_stdio_smoke.py`、`test_mh_agent_loop_v2_langgraph_mock.py` 等覆盖路由、限额、澄清、检查点、工具协议与 stdio 握手；这些是契约测试，不产生新的准确率数字。
- **运行保护。** 评测 runner 默认只校验数据不调用模型；只有显式加 `--run` 才进入真实调用。每个 thread 有锁避免同一线程并发写坏；外部模型调用超时/限额/格式不对时返回结构化错误，不静默改写成功。

## 6. 口径与边界

1. **Coverage / AllGold / Hit 是检索指标，不是答案正确率。** 它们对照事先固定的 gold 证据块；证据拿到不等于模型读对。
2. **基础通过与完整通过是多轮系统的行为/过程检查。** 最终 280 线程的结果是确定性规则代理，没有独立语义裁判，没有人工抽检协议。若要看「只看最终答案答对多少」，需要参考答案 + 独立裁判（可由另一个大语言模型判等，再做人工抽检）；RAGAS 的四项经典指标也不能代替这个定义。
3. **小样本探索不能外推。** 跨库主集 20 题是手写规则验证，不是统计意义上的准确率；最终多轮 280 线程是一次冻结批次，没有置信区间或同题基线的统计显著性检验。
4. **模型与实现会漂移。** 历史结果依赖当时的模型别名与本地权重；复跑可能得到不同回答。不要跨批次直接把分数拼表。
5. **检索不是真正的并发加速。** 状态图逻辑分发与本地模型锁串行并存；吞吐需另测。
6. **本仓库不打包原 PDF、大模型权重与密钥。** 复现需要自备资料与模型目录，并配置环境变量。

## 7. 代码地图

| 文件或目录 | 作用 |
|---|---|
| `src/chunk.py`、`src/fix_headings.py` | 教材 PDF 文本结构修复与结构感知切块 |
| `src/bm25.py`、`src/hybrid.py` | 手写 BM25、向量/关键词候选合并、RRF、交叉重排、小节去重 |
| `src/rewrite.py`、`src/router.py` | 教材独立链路的双路改写和 LLM 三动作查询路由（保留作对照，不是跨库默认） |
| `src/ask.py` | 早期单轮问书 CLI 入口；仍用旧 bge-small-zh 索引 |
| `src/mh_agent_loop.py`、`src/mh_agent_loop_v2.py` | MultiHop 证据缺口循环与 v2 缺口检查 |
| `src/mh_agent_loop_v2_langgraph.py` | 同一循环的 LangGraph 版本：SQLite checkpointer、interrupt 人工审查 |
| `src/rag_service/research_agent.py`、`cross_retrieval.py` | 跨资料库研究状态图与三库检索器（教材/技术/新闻） |
| `src/rag_service/chat_agent.py`、`chat_app.py`、`chat_gate.py` | 多轮上下文改写、闲聊前门、SQLite 线程记忆与聊天接口 |
| `src/rag_service/app.py`、`mcp_server.py`、`tools.py` | 早期 MultiHop FastAPI/HITL、MCP 服务、函数调用模式 |
| `tools/run_*.py`、`evaluate_*.py` | 冻结数据只读校验、真实批次 runner 与离线 evaluator |
| `data/` | 题集及设计冻结说明 |
| `results/`、`out/` | 逐题预测、汇总 JSON、检查点与运行日志（大索引不入库） |
| `notes/` | 逐实验记录；`notes/archive/` 是早期历史文档，不代表当前口径 |

从证据读结果：教材检索看 `results/90q_m3_ab_summary.json` 与 `out/eval_v6_m3_router_rd.json`；技术库看 `out/eval_hetero_135_bge-m3.json`；单库循环看 `out/mh_b2_summary.json`；跨库主集看 `out/cross_research_v1_eval_summary.json`；多轮最终看 `out/cross_scenarios_v1_final_evalfix_v2_summary.json`（以及同名 JSONL）。

## 8. 本地启动与测试

```powershell
# 安装依赖（Python 3.11；先装 torch 再装服务依赖见 Dockerfile / requirements-service.txt）
python -m pip install -r requirements.txt -r requirements-service.txt

# 环境：向量模型与重排模型目录、大语言模型接口密钥
$env:PYTHONPATH = "src"
$env:DEEPSEEK_API_KEY = "<your-key>"
$env:RAG_EVAL_BGE_M3_DIR = "<path-to-bge-m3>"
$env:RAG_SERVICE_RERANKER_DIR = "<path-to-bge-reranker-base>"

# 多轮聊天入口（8001）；GET /health 加载前不初始化检索 runtime
python -m uvicorn rag_service.chat_app:app --host 127.0.0.1 --port 8001

# 另开一个 PowerShell，发一条问题（会调用大语言模型接口）
$body = @{ message = "6.2.3 讲了什么？" } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8001/api/chat -Method Post -ContentType "application/json; charset=utf-8" -Body $body
```

- 模型文件与 `.env` 不纳入版本控制；`RAG_CHAT_MAX_ROUNDS` 默认 3，`RAG_CHAT_CHECKPOINT_DB` 默认 `out/chat_checkpoints.sqlite3`。默认 app 的前门是安全的仅检索模式；要用校准后的语义路由前门，用 `tools/run_cross_scenarios.py` 里的 `create_chat_app(..., gate=...)` 组装。
- 只看数据/做离线复评不会调模型。静态一致性：`python tools/test_cross_scenarios_evalfix_v2.py`、`python tools/test_research_agent_mock.py`、`python tools/test_chat_agent_mock.py`；具体依赖若缺，按脚本头部说明安装。
- 评测运行脚本默认 validation only；要重新产出回答需显式加 `--run`，它会真实调用模型并写新结果文件，不覆盖现存冻结结果。
- 更细的实验记录按编号从 `notes/` 开始读；本 README 只保留当前主线和可复核结果。
