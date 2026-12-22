# 043 · 跨资料多跳 Research Agent：LangGraph 三库试点 + MultiHop-15 补测（2026-12-21）

> 授权：用户 m02132「今晚给你的预算是10块钱，你自己规划，尽量多做一点东西，做完了给我汇报，我睡了」——本次夜间自主工作的硬上限 ¥10。以下金额都是按 input ¥2/M、output ¥8/M 的预算价估算，不是发票，未扣缓存/时段折扣。全部真实 LLM 调用只到 deepseek-chat；没有训练、没有全量重跑、没有后台任务。

## 1. 一句话结果

- **跨库多跳 Agent 已实现并真跑通 20/20**：三库检索（中文教材 698 块 / 异构 6288 块 / MultiHop 新闻 8198 块）→ planner 分配到不同 collection → Send 并行本地检索 → assess 判充分/缺口 → 必要时下一轮 → 带 [collection:id] 引用的答案。
- **主 pilot 20 题**：18/18 可答题通过作者写死的关键点 regex + 引用校验；2/2 预期不足题准确答 INSUFFICIENT；47 条引用全部在 evidence 里（0 条非法）。严 gold-chunk 命中 16/20，4 条缺口见 §4.1（2 条是相邻块替代，2 条是题面自带线索导致 planner 没查 book）。
- **但这 20 题尚未证明「多轮 feedback 有效」**：18 条可答题全部第 1 轮就 sufficient，只有两条原本就设计为「资料不足」的题跑到第 3 轮（max_rounds），最后拒答。成功主要来自**首轮 planner 的多源分解**，不是逐轮 gap 查询。
- 为检查循环是否真的会转，另做 **MultiHop-RAG 15 题分层补测**：7/15 发生 ≥2 轮；Coverage .7111→.7889，AllGold 8/15→9/15；7 条 multi-round 中 3 条覆盖率提高。详见 §5。
- **总账单**（两批合计）：input **242,691** + output **8,908** tokens，120 次已结算调用；按预算价 **¥0.556646**，占 ¥10 预算的 **5.57%**，无超支；所有行 status=ok，无 blocked/rejected/调用错误。

## 2. 代码与架构

- src/rag_service/cross_retrieval.py：CrossCorpusRuntime 统一三库；保持各自冻结的检索配置，不改原 eval。每个 evidence 用全局唯一 id <collection>:<raw_id>（如 book:c0001、hetero:api_peft_quicktour_0013、news:d229_c014）。PyTorch encoder/reranker 调用加锁串行化，即使 LangGraph Send fan-out 也安全。
- src/rag_service/research_agent.py：build_research_graph(ask, search, ...) 的 StateGraph。节点：planner → Send(retrieve_one) → merge_evidence → assess → [Send 下一轮] → answer → finalize。最多 max_rounds 轮检索（config=3）；轮次用完仍不足走 answer 并标 stop_reason=max_rounds。
  - planner 输出 JSON：{"intent":"...","subqueries":[{"collection":"book|hetero|news","query":"..."}]}；初始 1–3 条。
  - assess 输出 JSON：{"sufficient":bool,"missing":[...],"next_queries":[{"collection":...,"query":...}]}。它看到问题 + 已有证据 + 历史 query，不能编造不存在的 collection；重复 query 会被过滤。
  - answer 只用所提供编号 evidence，用 [collection:raw_id] 引用；finalize 用 evidence set 验引用、统计 n_refs/n_valid_refs/n_invalid_refs；没有证据会拒答。
- src/rag_service/cross_budget.py：CostBudget 是并发安全的「预占→结算」预算。调用前按保守 token 估计预占最坏成本，spent + reserved + worstcase > limit 就直接抛 BudgetExceeded，**不发出网络请求**；返回后按 provider usage 结算；异常/abort 保守计整笔预占。make_budgeted_ask 包住 runtime.ask；支持从已写结果恢复 prior spend。
- tools/run_cross_research.py：唯一新 paid runner；逐题 append JSONL、可 resume；记录 usage、cost_cny、budget_after、stop_reason、轨迹。CLI 有 --max-cost-cny、--max-rounds、--top-k、--qids、--limit、--no-resume；**另加 --api-timeout-sec 和 --api-max-retries**，本夜成功跑的配置是 timeout=45、retries=0。
- tools/evaluate_cross_research.py：纯本地确定性评分，**无 LLM judge**。answerable success = 作者写的所有 regex checks 通过 + 非 abstain + ≥1 个引用 + 0 个非法 cite；expected-abstain 只有答案精确为 INSUFFICIENT 才成功。gold evidence all 是另一列机械诊断，不是答案正确率。
- data/cross_research_questions.jsonl：20 条人工冻结题，字段 qid/category/question/required_collections/gold_by_collection/checks/expected_abstain。parallel_multisource 8（cr01–08）、serial_bridge 6（cr09–14）、all_three 4（cr15–18）、insufficient 2（cr19–20）。所有 gold id 都在本地三库；所有 regex 可编译。
- tools/test_research_agent_mock.py：12/12 PASS。
- tools/test_cross_budget_mock.py：17/17 PASS。
- tools/test_cross_retrieval_smoke.py：本地索引真加载（~18.0s）三库各查5条，CROSS RETRIEVAL LOCAL SMOKE PASSED (no LLM API call)。
- 最终复跑（文档前）：上述 17/17 + 12/12 + retrieval smoke 全过；py_compile 通过。

## 3. 主 pilot 的配置与真实执行

- 20 题顺序执行；deepseek-chat、top_k=5、max_rounds=3、device=cuda、预算上限 ¥10。成功调用参数：api_timeout_sec=45、api_max_retries=0。
- **第一次 invocation 在写出 cr01–cr16 后碰到外层 600s 超时**（文件 mtime 00:27:50；之前无报错），当时 usage 72,201+3,370 tokens，已结算 ¥0.173362。没有 Python 进程/后台 job 残留。根因未证实；之后给 CLI 加 per-request timeout 并 resume。
- 加 timeout 后续跑 cr17–cr20 成功：cr17 rounds1 sufficient；cr18 rounds1 sufficient；cr19 rounds3 max_rounds；cr20 rounds3 max_rounds。最终 20/20 ok。
- 主 pilot 计费：input **100,950** + output **4,476** = 105,426 tokens；**¥0.237708**；64 calls；avg 5,047.5 in、223.8 out、¥0.011885/题；per-question elapsed 总和 98.86s；最终 resume invocation wall 47.5s。
- 最终文件：out/cross_research_v1_results.jsonl、out/cross_research_v1_run_summary.json、out/cross_research_v1_eval_summary.json。
- **顺手修的 bug**：resume 的 summary 把 n_already_done_before_run 算成 len(questions)-len(pending)-new_count；改为 len(questions)-len(pending)，并把该 summary 字段手动改回16，加了 summary_correction 备注。原始 per-row 结果未改。
- **计费不确定边界**：首段600s超时点在 cr16 之后、cr17 未写入前，可能有一个已发出但没返回 usage 的请求。账本只合计了带 usage 的 64+56 次响应，无法证明这1次（若有）没被 provider 计费；按预算预留机制全程没有超限。

## 4. 主 pilot 结果（n=20；主要结果）

| 类别 | n | success | gold evidence all | multi-round | in/out tokens | cost CNY |
|---|---:|---:|---:|---:|---:|---:|
| parallel_multisource | 8 | 8 | 6 | 0 | 35,824 / 1,621 | .084616 |
| serial_bridge | 6 | 6 | 4 | 0 | 24,958 / 1,195 | .059476 |
| all_three | 4 | 4 | 4 | 0 | 25,535 / 1,004 | .059102 |
| insufficient | 2 | 2 | 2 | 2 | 14,633 / 656 | .034514 |
| **total** | **20** | **20** | **16** | **2** | **100,950 / 4,476** | **.237708** |

- 18 条 answerable 全部：regex 通过、有引用、0 非法 cite；总 47 条 cite 全部有效。2 条 insufficient（cr19、cr20）都返回精确 INSUFFICIENT，都是3轮后 max_rounds。
- **真实多源程度**：16/20 的 evidence 来自 ≥2 个 collection，4题只查了单库：cr12、cr13 没查 book，cr19、cr20 是刻意不足题。all_three 4题首轮就 fan-out 了三库；planner 没需要后续 gap 查询。
- stop：sufficient 18、max_rounds 2；n_retrieval_rounds：1→18，3→2；multi-round 只有 cr19、cr20。
- **核心 limitation**：20题里没有一题是「第一轮不足 → gap查询 → 第二轮补上」答出的；serial_bridge 6题全在首轮 planner 发出两条 query 或题面自带线索后完成。只能声称「跨库首轮并行检索+引用」链路跑通，**不能声称 gap-aware 多轮在真实题上带来收益**。
- **来源线索泄漏（2026-12-21 用户复核；统计：17/20 写《深度学习入门》、11/20 写 PEFT、12/20 写 news 且 12/12 都带明确日期，20/20 至少有一个来源线索）**：`required_collections` 代码字段没有传给 LLM，但 question 的自然语言已经把来源提示给了 planner。因此这 20 题只能定位为「题面给定来源的跨库综合/指定来源检索」，**不能当作无库名、无日期条件下的盲路由或开放域选源证据**；真实工程应允许用户只说问题，系统默认多库召回或语义路由＋不确定时 fallback 全查，绝不能让用户报库。

### 4.1 strict gold evidence 的 4 个缺口（只看机械指标，不篡改 gold）

- **cr01**：gold book:c0449，retrieved/answer 用 book:c0450；c0449 明确写 Kaiming He 推荐，c0450 是相邻块、语义近替代，所以 gold_evidence_all=false，但答案 rubric 仍过。
- **cr03**：gold book:c0607，retrieved book:c0608；c0607 是 shortcut 定义。邻近块支撑，机械 gold false。
- **cr12**：要求 book+news，planner 因为题面直接给出了 Hinton/Dropout/AlexNet 线索，只查 news（1 query），答 1200 万美元 [news:d027_c010]；book gold c0673/c0680 未进 evidence。
- **cr13**：同样只查 news（1 query），答 Google [news:d027_c013]；book gold book:c0680 未进 evidence。
- 因此 **strict gold_evidence_all=16/20 不能直接解读为4条答错**；success=20 也只是作者 regex 自测，不是独立语义正确率。反过来也不能擅自把 gold 改宽或宣称 18/18 准确——把这两列分开报。

## 5. MultiHop-15 补测：真实 gap loop 是否触发？

- 目标：主 pilot 没触发多轮反馈。用原始 MultiHop-RAG 可答集（out/mh_b2_full.jsonl 2255条、qid是原题index、已排除301 null）做分层抽样：random.Random(20261221) 在 inference_query 816 / comparison_query 856 / temporal_query 583 里各 shuffle 取前5，共15条。
- 复现脚本 tools/make_cross_research_multihop15.py；question 文件 data/cross_research_multihop15_questions.jsonl，把原 evidence_list[].fact 原样放入 evidence_facts，同时写 source_qid 和 gold_answer；manifest out/cross_research_multihop15_manifest.json。样本源 qid：mhsp01→q0268、mhsp02→q2326、mhsp03→q0215、mhsp04→q1269、mhsp05→q2147、mhsp06→q2101、mhsp07→q1693、mhsp08→q2327、mhsp09→q0907、mhsp10→q0354、mhsp11→q1248、mhsp12→q1109、mhsp13→q2114、mhsp14→q0333、mhsp15→q1580。
- 跑的是**同一**跨库 LangGraph agent、相同 top_k=5、max_rounds=3、deepseek-chat、timeout45、retries0；独立预算子上限 ¥0.5。15/15 status ok，**56次 calls**，input **141,741** + output **4,432** = 146,173 tokens，**¥0.318938**；wall 84.0s，每题 elapsed 合计65.75s，avg n_queries 2.867、avg evidence 12.13。
- 评估：tools/evaluate_cross_research_multihop.py → out/cross_research_multihop15_eval_summary.json。**只算原问题 evidence fact 是否作为 evidence 文本的 exact substring**，不看答案语义、不沿用主 pilot 的 regex；无 LLM judge。

| 指标 | 结果 |
|---|---:|
| mean coverage round1 → all rounds | **.7111 → .7889** |
| AllGold count | 8/15 → 9/15 |
| multi-round (≥2) | **7/15** |
| stop_reason | sufficient 11 / max_rounds 3 / no_query 1 |
| rounds | 1:8 / 2:3 / 3:4 |
| coverage improved among multi-round | **3**（mhsp01 .6667→1；mhsp02 0→.3333；mhsp06 0→.5） |

- 分类型：inference 5（cov .7333→.8667，AllGold 3→4，multi 2），comparison 5（.6→.7，AllGold 2→2，multi 3），temporal 5（.8→.8，AllGold 3→3，multi 2）。
- 7条 multi-round 的3条改善全部来自 gap loop；剩下4条：mhsp09 0.5→0.5（3轮后 max_rounds），mhsp12 1→1（3轮后 max_rounds），mhsp13 1→1（3轮后 max_rounds），mhsp10 1→1（round2 后 no_query，assess 认为不足但给不出 next query）。
- **same-15 reference**：旧 B2-parent 全量里这15原题 coverage .4722→.6444、AllGold 2→5；跨库 agent 首轮 .7111→.7889、AllGold 8→9。但跨库 agent 首轮可能1–3条子查询、每查询top5，B2-parent 是单query top5→parent union，prompt/轮数都不同；只能报量级，**不能归因于「跨库」**。

## 6. 合计账单与时间

| 批次 | n | calls | input | output | CNY (budget-price estimate) |
|---|---:|---:|---:|---:|---:|
| 主跨库 pilot | 20 | 64 | 100,950 | 4,476 | 0.237708 |
| MultiHop-15 补测 | 15 | 56 | 141,741 | 4,432 | 0.318938 |
| **总** | **35** | **120** | **242,691** | **8,908** | **0.556646** |

- 预算总上限 ¥10，已用估算 ¥0.556646，剩 ¥9.443354；主pilot上限¥10、补测子预算上限¥0.5（实际用 .318938，余 .181062）；无 rejected、无 blocked。
- 时间：首段16条后外层600s超时，之后补齐+补测；最终文件时间2026-12-21 00:43:11。主 pilot 汇总 wall 47.5s；补测 wall 84.0s，15题 elapsed 合计65.75s。**无后台进程遗留**。
- 文件：out/cross_research_v1_results.jsonl（20条）、out/cross_research_v1_run_summary.json、out/cross_research_v1_eval_summary.json、out/cross_research_multihop15_results.jsonl（15条）、out/cross_research_multihop15_run_summary.json、out/cross_research_multihop15_eval_summary.json、out/cross_research_multihop15_manifest.json；旧结果未动。

## 7. 诚实边界 / 下一步

- 主 pilot 是 **n=20 的工程 proof-of-concept + 自己写的20题 rubric**，不是独立 benchmark，不可外推为稳定准确率；只有2条「预期不足」也不是校准的拒答率。
- 没证明多轮 gap feedback；已用 MultiHop-15 看到7/15多轮、3条 coverage 改善，但 n=15、分层随机/非预注册；准确率和人工语义正确未评，也没有 LLM judge。
- 「跨库」= 可直接查询三套独立索引并合并证据，**不是**统一 embedding 空间的混合检索，也未把不同库的 chunks 做统一 reranker。每库仍按原配置各查各的；融合发生在 evidence 收集和上下文层。
- 主 pilot 仍用 deepseek-chat；没做同题 baseline 受控比较；没有修改旧评测。未新增 FastAPI endpoint。未更新服务层。
- 若要下一步：把跨库 agent 暴露成 FastAPI /api/research/ask、补真实多轮压力题（例如只留第一轮 coverage<1）、或做「同20题 单库基线 vs 跨库」评测。任何新增付费跑批都需先报规模/费用/耗时/验收，等用户批准；本轮预算已结束。
