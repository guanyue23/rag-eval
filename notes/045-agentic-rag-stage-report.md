# 045 · Agentic RAG 要加哪些环节：GitHub 调研 + 顺序建议（2026-12-21）

> 授权来源：用户 m03185「先做一个增加环节的报告出来，想好要加哪些环节再去新建题目来测评；先去看 GitHub 上的 agentic RAG 项目」。本轮只读 GitHub/代码、写报告：**API 0 calls / 0 tokens / ¥0，没有新建题，没有运行评测，没有改代码。** 星数是 2026-12-21 11:30 左右 GitHub 页面观察值；README 自报数字没有独立验证。
>
> **后续用户决定（m03340，2026-12-21）**：HyDE、Step-back、HyPE 先不做。并复核 `research_agent.py`：跨库路线的 `assess` 已在同一位置做取证后充分性判断与重试（`sufficient/missing/next_queries`，最多 3 轮），报告 §4 的 `evidence_grader` 不能另设成第二个判官；P1-D 改为**原地升级并校准现有 assess**（跨库已有则不再多一次调用；单书 `ask.py` 目前无 assess，如借用同一 judge 只是补该路线，不重复）。若做「答案生成后的逐句支持度/引用语义检查」，那是另一种 claim-checker，不等同于 assess，不属本轮。
> **重叠复查（m03361，2026-12-21）**：逐行读源码后更正本报告「dual 只是近义改写、缺候选术语+多路查询+RRF」等失准处；去重表与证据行号见 `notes/046-agentic-rag-overlap-audit.md`。真正缺的是用户侧 context_resolve+clarify 与 retrieval_gate；query_plan 大半已有 planner/dual，evidence_grader 与 assess 完全同位置。以下已按复查结果改正文。

## 1. 结论：先加什么，暂不加什么

当前 90 题的 10 条 colloquial 大多是「用功能线索猜术语」的单轮题；它们没有真正测试缺指代、低信息密度、多轮澄清，也没有「本该不检索」的样本。因此**不要先按截图把 HyDE / Step-back / 多 Agent 全堆上去**。按下面顺序，一次只验证一个环节：

| 顺序 | 环节 | 解决什么 | 为什么先做 | GitHub 依据（证据强度） |
|---|---|---|---|---|
| **P0-A** | `context_resolve + clarify`（语境补全 + 澄清；真新增） | 「它/那个」指代不明、目标或约束缺失 → 先补全；补不了就反问，不硬检索 | 现有 90 题没有这种题；跨库 `ResearchState` 无 messages，只有旧的检索 query。checkpoint/interrupt 机制在 v2 图有，但**未接跨库图**，拿去用要适配 | agentic-rag-for-dummies 的主图就有 history→rewrite→request_clarification |
| **P0-B** | `query_plan` | 用户只有功能描述、没有教材原词 | `planner` 已一次 LLM 产 1–3 条按库子查询并允许拆分复合题/保留术语，`assess` 还会产 next_queries；旧 dual 也已输出 sentence+terms 并做第二路 RRF。只缺带置信度/多候选的术语且未接跨库。见 046 | RAG_Techniques 的 Query Transformations / HyDE / HyPE；Adaptive-rag 的 MULTI 路径（README） |
| **P1-C** | `retrieval_gate` | 闲聊、无据可答、缺信息时不该检索 | 对本书事实题仍必须检索+引用，**不能靠模型记忆直接答**；只有混合流量才值得为它建评测。它的 clarify 出口与 P0-A 合并，只设一个前门判官 | Adaptive-rag 有 DIRECT 分支；Self-RAG 检索决策需训练模型；jamwithai 的 guardrail 只是领域外拦截（源码） |
| **P1-D** | assess 校准升级（原 evidence_grader 删除） | 召回证据不充分时不要硬答 | 跨库 `assess` 已在同一位置做取证后评分+最多3轮；不能另设第二个判官。只升级逐 claim 的 supported/partial/missing schema 并校准假通过 | jamwithai 的 grade_documents→rewrite_query 有次数上限；CRAG 的三档 evaluator；Self-RAG isRel/isSup（仅 README） |
| P2 | HyDE、Step-back、HyPE、单独多轮 memory 压缩 | 改查询/索引以补召回 | 每条都加调用/成本或要重建索引；先在 P0-B 的候选查询里做单因素消融再决定 | RAG_Techniques 列了配方，没有我们的数据结果 |

**现在就别加**：GraphRAG、通用多 Agent 协作、self-evolving 循环、16 个 agent 的“company”类比。我们已经有 LangGraph 的 planner→Send→merge→assess→answer→finalize，可复用；不是缺框架，是缺「检索前理解 + 校准验证」这两个节点。

## 2. GitHub 上实际看到了什么

| 仓库（星数） | 读了什么 | 可借用的点 | 边界/别照搬 |
|---|---|---|---|
| [NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques)（30,789） | README，未逐本 notebook 运行 | Query Rewriting、Step-back、Sub-query Decomposition、HyDE、HyPE；CRAG 的 Retrieval Evaluator；Self-RAG 四个评估角度 | 30k star 是教程集合的传播，不等于效果；数字/结论不是我们的实验 |
| [jamwithai/production-agentic-rag-course](https://github.com/jamwithai/production-agentic-rag-course)（11,310） | README + 7 个源码文件 | `grade_documents` 相关判断→`rewrite_query`→retrieve，递归上限默认 `max_retrieval_attempts=2` | guardrail 是 CS/AI/ML 范围检查，不是 need-retrieval gate；`prompts.py` 里虽有 DECISION_PROMPT(RETRIEVE/RESPOND)，抓到的图/节点文件里**没接线**；grade 是「相关」不是「支持/足够」 |
| [GiovanniPasq/agentic-rag-for-dummies](https://github.com/GiovanniPasq/agentic-rag-for-dummies)（4,430） | README；未读声称的源码 | rolling summary + 最近历史 → 指代消解/query rewrite → `request_clarification`；清楚后 Send 并行各子问题 agent；预算与重试上限 | 全新查询的子图 prompt 要求第一步必须 `search_child_chunks`；所以它也不是通用「不检索直接答」，但澄清分支很对题 |
| [JEen-wang/Adaptive-rag](https://github.com/JEen-wang/Adaptive-rag)（369） | README | 五条路：DIRECT 无检索、SINGLE、MULTI 改写+多次检索自纠、AGENT 工具、REFUSE；返回 citations + trace | README 的评测数字未验证；DIRECT 针对问候/闲聊，不是教材事实题；规模小，当模式参考 |
| [starsuzi/Adaptive-RAG](https://github.com/starsuzi/Adaptive-RAG)（428，官方代码） | README | 按题复杂度选 zero/single/multi 检索的路线 | 要训练 T5-large 复杂度分类器、拉数据集、Elasticsearch 服务；我们没有标注数据，先不上 |
| [AkariAsai/self-rag](https://github.com/AkariAsai/self-rag)（2,452，官方） | README | [Retrieve]/[No Retrieval]、isRel、isSup、utility 的检查清单 | 原版 Critic + Generator 两个 Llama2-7B 模型扩词表训练，README 写 8×A100 40GB；8GB 单卡跑不了，不能把 prompt 版冒充 Self-RAG 的指标 |

其他扫到但没深挖：FareedKhan-dev/agentic-rag（239；README 写 Gatekeeper、Planner、Auditor，未读源码）、autonomous-agentic-rag、nicoladisabato/MultiAgenticRAG（242；README 信息少）、Azure-Samples/adaptive-rag-workbench（57）。asinghcsu/AgenticRAG-Survey（1,753）只用来对术语：Agentic patterns = Reflection、Planning、Tool Use、Multi-Agent；workflow = Prompt Chaining、Routing、Parallelization、Orchestrator-Workers、Evaluator-Optimizer。

## 3. 我们当前链路哪些已有、哪些没有

- `src/router.py` 的 LLM router 只在旧90题评价链（`src/hybrid.py` / `tools/eval_book_bge_m3_ab.py`）运行，**默认 `src/ask.py` 不调用**；它的 route 只做数字题→BM25 的规则。三动作都决定 **怎样检索**（原句/dual），**不是「要不要检索」**，出口都仍去召回。
- `src/rewrite.py`：PROMPT_DUAL 已输出 sentence + 3–5 terms；旧90题评价路径用改写句向量 + terms BM25 作第二路并与原句 RRF（`hybrid.py:583-599`）。旧评测中确有 10 个术语缺失例未恢复「softmax、交叉熵、反向传播、Momentum、ResNet」等原词，所以升级点应是带不确定性的候选术语，**不是再调同类近义改写，也不是从零造多路RRF**。
- `src/rag_service/research_agent.py`：已有 planner→`Send` 并行检索→merge→assess→条件再检索→answer→finalize。`PLAN_SYSTEM:48-62` 已让 LLM 一次出 1–3 条collection-specific查询并拆复合题；`assess` 还会产1–2 next_queries。`assess` 是**拿到 evidence 后**判断够不够，不是检索前门。主20题 18 条可答题全第 1 轮 sufficient，MultiHop-15 才 7/15 多轮；未受控证明多轮反馈收益。另旧 `decompose.py:21-60` 早做「A和B」拆两条，仅旧评价分支用。故 Decomposition 已有，不要新建重复套件。
- `src/rag_service/` 的 SQLite checkpointer + `interrupt` 是 **MultiHop v2 图**的现成设施（FastAPI 也是包 v2 图）；它不在跨库 Runner 的实际调用上（`build_research_graph(checkpointer=None)`；`run_cross_research.py:142-143` 未传），v2 的 human_review 也是审核者 continue/edit_query/stop 而非用户澄清。可借机制但需接入跨库图和新增 state。
- `finalize` 的 citation 校验只查 **引用 id 是否存在证据集**，不查语义是否支持；Self-RAG 的 isSup 思想可留作以后「答案支撑度」校验，但不是本轮要加的首要环节。

## 4. 建议的环节规格（未实现，先定验收再建题）

### P0-A `context_resolve + clarify`
- 输入：当前问题 + 最近 N 轮对话（先用最近 2–3 轮即可）；单轮没历史时不假装能消解。
- LLM 结构输出：`resolved_query` / `clear` / `missing_slots` / `clarify_question`。指代、对象、约束仍不明确 → 直接返一个具体反问，**不检索、不生成答案**。
- 用户补充后由同一个 thread 续跑（复用 checkpointer/interrupt）。无需把整段历史塞进 prompt。
- 验收：指代消解准确率、澄清精准率（不该问却问的比例）、澄清后一次补全成功率、平均轮数/调用数。先不要定「覆盖率提高」——这环节不对答不出题负责。
- 新题应有真实多轮上文；「无上文且无法确定指代」的题 gold 应是 CLARIFY，不是答案。

### P0-B `query_plan`
- 目标：把「一种让输出相加为 1 的操作」这种功能描述映射到「softmax/归一化」等可检索候选词。改写句只当搜索提示，模型不许凭空当成答案。
- 先做最便宜的两个候选（不是一次全上）：
  - **R1 术语候选恢复**：在现有改写输出里增加 `possible_terms`；原改写句走向量路，术语再加到 BM25/改写查询。和现有 dual 共用同一次或一次新的结构化调用，控制变量。
  - **R2 先检索再读术语**：先用原句拿 top-k，读**章节标题/候选块关键句**，让 LLM 抽候选术语并重查（retrieval-feedback / pseudo-relevance feedback 思路）。它直接利用书里的词，减少模型凭记忆猜错。来自 RAG_Techniques 的 iterative/feedback 配方，需要在我们数据上验证。
- 后置候选，先不默认：HyDE、Step-back、HyPE、独立 multi-query。只有在 R1/R2 不能提升时才做单因素 A/B。
- 评测：新「术语缺失的口语题」上 Hit@1/3/5、MRR@5、Coverage@5、AllGold@5；同时报 avg query 数、LLM calls、耗时；旧 90 题/多跳对照不能回退。检索指标不是语义答案准确率。

### P1-C `retrieval_gate`
- 输出四类：`retrieve_book` / `direct` / `clarify` / `out_of_scope`。
- **源文档事实题必须 retrieve**；`direct` 只给问候/自我介绍/致谢/纯闲聊；超出《深度学习入门》的问题要明说没资料，不用模型记忆乱答；不确定一律 fallback 到 retrieve。
- GitHub 里真正有四路/五路的是 Adaptive-rag；jamwithai 的 guardrail 只管领域，Adaptive-RAG/Self-RAG 原版则要训练分类器或模型。我们先做 LLM JSON + few-shot + fallback，别训模型。
- 评测**不能复用只有书题的 90 题**（它们全部该检索，gate 测不出成本收益）；要单独的混合流量集：该不检索、该检索、该澄清、该拒绝都放。验收重点：must-retrieve 被跳过的比率（应近 0）、不必要检索率、错误 direct 回答率、调用/延迟节省。

### P1-D `evidence_grader + corrective retry`
- 现有 jamwithai 的循环：grade（yes/no）→ 不够则 rewrite_query → 再 retrieve，最多 2 次；CRAG 是 correct / ambiguous / incorrect 三档；Self-RAG 要评 isRel、isSup、utility。
- 但「相关」不等于「足以回答」；如果只判 relevance 就通过，容易重演我们 v2：**213 条 done_verified 中只有 88 条 Coverage=1**，125 条仍缺 gold fact。新的 grader 必须用逐题标注校准，报 false-pass / false-stop，而不能只报调用数。
- 建议设计：按子问题/claim 判 supported / partial / not enough → 缺失点变 rewrite query → 一次追加检索（上限 1–2 次）→ 重新判；仍不够走不足/拒答。先别自动重答全量，等 grader 的准确率过关。

## 5. 之后怎样建题、怎样验收（本轮不建）

两类测试分开，别混成一个 accuracy：
1. **单轮召回集**（P0-B / P1-D）：术语缺失但可解的口语；低信息密度/约束不全但可澄清；每题有 gold_sections、可接受答案、是否需要澄清。旧 90 的 10 条口语保留为历史对照，不删改。
2. **对话/决策集**（P0-A / P1-C）：多轮缺指代、无上文应澄清、无需检索闲聊、超范围。gold 是应该执行的 action（retrieve/clarify/direct/refuse），不是一段答案。

每个环节只用同题、同模型、同索引做单因素前后对比；先写验收门槛再跑。统一记录：route/action、是否 fallback、各阶段 input/output tokens、calls、latency、query 数、覆盖率/命中率/真实答案正确率、错误 type。第一轮只做检索和 decision，不把 RAGAS 生成分数混进来；涉及 LLM API 的步骤另报题数、费用、耗时并等明确批准。

## 6. 本轮证据边界

- GitHub 项目只做了 README/少量源码阅读；没有 clone、没有执行它们、没有采信其自报 benchmark。`jamwithai` 是唯一读到具体节点文件的；`agentic-rag-for-dummies` 只有 README 摘录，其余多为 README 级。
- 截图里的「延迟降 30%、准确率升 8 个点」没有出处/实验细节，不作为本项目依据，也不写进简历。
- 本报告建议的 P0-A/P0-B 还没实现、没花 API、没建题。下一步应先确认是否采纳「先做语境澄清 + 问题改写/候选查询」这两个 P0，再写题与代码。

## 7. 重叠复查（m03361）：见 046

- `notes/046-agentic-rag-overlap-audit.md` 有逐条源码行号。结论：**新增只有用户侧 context_resolve+clarify 与 retrieval_gate 两块；clarify 出口合并一个 owner**；query_plan 改成现有 planner/dual 的升级，**assess 原地校准**，不加第二判官。
- dual 已输出 sentence+terms，第二路=句向量 + terms BM25，再与原句 RRF；未做的是带置信度/多候选的术语候选，及把这条能力接入跨库。
- 只读复查，LLM API 0 calls / 0 tokens / ¥0，无代码变更、无新实验数字。
