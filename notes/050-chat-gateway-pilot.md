# 050 · Chat Gateway 真实 pilot：记忆 / 澄清 / 检索前门

日期：2026-12-21。依据用户 m04168 / m04213 对「先装/校准 semantic-router，再跑 35 题回归 + 手写多轮」的批准执行；整批硬上限 ¥2.00。

## 结论（先看）

- 实际用了 **213 calls / 340,629 input / 13,193 output tokens / ¥0.786802**（预算价 2 元每百万输入、8 元每百万输出；预算的 39.34%；不是发票）。wall 167.9s。0 budget abort、0 rejected calls、0 HTTP 非 200。
- **旧 35 题回归通过**：35/35 gate retrieve；主 20 题 20/20（18 可答题 rubric 通过、2 预期拒答正确、引用 0 invalid）；MultiHop-15 final Coverage .7889、AllGold 9、multi-round 9。
- **新多轮 24/27 turn 通过，不能报全绿**：清晰指代 6/6 线程；真歧义 1/3；跨轮双题 1/2。存在 1 个该澄清却直接作答（false pass）、1 个题面本身有第二个歧义而再次澄清、1 个跨轮改写正确但下游按库 planner 选错库。
- **「闲聊跳过检索」没在真实 /api/chat 中端到端验证**：gate 的 36 条 holdout 是本地 embedding 路由结果（18 must-retrieve 0 误跳、18 direct 17 判 direct），真实 62 次请求里没有 route=direct。不能说四类全流程都已经解决。

## 数据与验收口径

- 旧 35：data/cross_research_questions.jsonl 20 条（18 可答 + 2 预期拒答）+ data/cross_research_multihop15_questions.jsonl 15 条；只验全 retrieve、主 20 成功、MH15 coverage/allgold。没有声称它们有口语/多轮/记忆。旧 90 的 10 条 colloquial 从未改写，只是功能线索猜术语，不拿来冒充真口语。
- 新多轮：data/chat_pilot_multiturn.jsonl 11 线程 / 27 提问，手写全新的语义省略、代词、真歧义、跨轮提问；data/chat_pilot_multiturn_design.json 记录设计。
  - clear_reference 6 线程 ×2 轮：T1 给实体，T2 用「它/那 r 呢」等。6/6 线程通过，resolved_question 带对锚点。
  - truly_ambiguous 3 线程 ×3 轮：T1 引入两个候选，T2 真不明确应 clarify 不检索，T3 用户补清后作答。1/3 线程通过。
  - cross_turn 2 线程 ×3 轮：T3 要合并前两轮。1/2 线程通过。
- Gate：data/chat_gate_calibration.jsonl 36 条、data/chat_gate_holdout.jsonl 36 条；bge-m3 CPU 本地 embedding，isotonic 校准，冻结阈值 .736842105263158。out/chat_gate_calibrated.json / out/chat_gate_calibration_report.json / out/chat_gate_holdout_report.json（另有 Platt 备存）。
- Holdout：18 条 must-retrieve 全部保持 retrieve；18 条 direct 中 17 判 direct，16 标签正确；1 条 direct 归类错（hold_capabilities_01 被例到 identity），1 条问候 goodbye 漏判回退 retrieve。保存报告 gate_pass=false 用的是「还要求 0 wrong-label」的严格规则；事先对用户说的部署门是 0 must-retrieve 误跳 + direct≥15/18，达成。**没有再用 holdout 调阈**。把 1 条归类错讲成「不影响」也不诚实：wrong-label direct 会回错模板，所以严格字段仍 false。

## 实跑与结果

- 新工具：tools/run_chat_pilot.py（真实 pilot runner、逐行落盘、最终 GET /api/chat/{thread_id} 读回、全局 CostBudget 包裹 runtime.ask）；tools/test_chat_pilot_helpers.py（无 API helper 测试 PASS）。入口用真实 chat_app.create_chat_app(...).TestClient，真模型/真 SQLite/真 DeepSeek API。
- 新输出：out/chat_pilot_summary.json、out/chat_pilot_regression_results.jsonl（35 行）、out/chat_pilot_multiturn_results.jsonl（27 行）、out/chat_pilot_checkpoints.sqlite3。没有覆盖旧结果。

| 段 | calls | input | output | 预算价 CNY |
|---|---:|---:|---:|---:|
| 旧 35 回归（20 主 + 15 MultiHop） | 122 | 251,464 | 8,956 | 0.574576 |
| 新多轮全部 27 turn | 91 | 89,165 | 4,237 | 0.212226 |
| 合计 | 213 | 340,629 | 13,193 | 0.786802 |

- 多轮拆分：clear 43 calls / 39,670 in / 1,893 out / ¥0.094484；ambiguous 24 / 17,737 / 1,215 / ¥0.045194；cross 24 / 31,758 / 1,129 / ¥0.072548。多轮里 resolver 16 calls（6,947 in / 754 out），research 75 calls（82,218 in / 3,483 out）；3 个 clarify 各 1 call 且 research 为空，没有检索费。
- Budget snapshot：limit 2.0，spent 0.786802，reserved 0，remaining 1.213198，rejected_calls 0，blocked false。
- 旧 35：全部 HTTP 200，route=retrieve，frontdoor.gate.route=retrieve；35 个独立 thread 的读回一致。main20：success 20/20（18 可答 rubric 18/18；expected abstain 2/2；invalid_refs_main20 0）。stop sufficient 18 / max_rounds 2；rounds {1:18,3:2}。
- MH15：initial mean Coverage .6778 → final .7889，final_allgold 9，multi_round 9，invalid refs 0。之前 12-21 00:45 的一次同 15 题跑 initial .7111、multi 7、final .7889 / allgold 9；同题不同轮次会有模型采样非确定性，不能宣称改善/完全复现；旧 baseline 结果没有覆盖。

## 三个未通过 turn

### 1) mt_a03.t2：该 clarification 却直接作答（假放行）
- T1：「默认初始化与设 init_lora_weights=gaussian 时，权重 A 各用什么分布？」→ 答复两种：默认 Kaiming-uniform，gaussian 时高斯。
- T2 用户：「那它到底是哪种分布？」→ 期望：needs_clarification，不检索。实际：status=completed / route=retrieve；resolved_question 原样保留两种对象，answer 又并列两种分布；citations 2，usage 2,489 in / 220 out / 4 calls / ¥0.006738。
- 严格说这是 **context_resolve 对歧义未发问**（false pass），不是证据不够。T3「我问的是默认初始化。」答对 Kaiming-uniform。

### 2) mt_a02.t3：用户补了对象，却还需要补示例
- T1：「PEFT 的 LoraConfig 使用示例里，lora_alpha 和 lora_dropout 分别是多少？」→ 答案列 quicktour alpha32/dropout.1、package reference alpha16/.1、quantization alpha8/.05 三个来源。
- T2「那它到底是多少？」→ 正确 clarify：问哪一参数，**还追问以哪个示例为准**。T3 用户只回答了「我问的是 lora_dropout。」→ 实际仍 clarify 问哪个示例；期望的是 completed 并答 0.1。usage 527 in / 52 out / 1 call / ¥0.001470。
- 归因：首轮官方文档确有多个示例值，lora_dropout 在第三个是 .05，**题目把 0.1 当唯一 gold 不成立**；模型继续问示例是合理歧义处理，但一次澄清问了两维、用户只答一维就再问。不能把该 turn 直接归罪模型，评测 oracle 应重写并走新一轮批准，不能临时改题掩盖。T2 clarify 本身判过。

### 3) mt_x02.t3：上下文补全对了，但下游 planner 选错库，最后答不出
- T1 ResNet ILSVRC 2015 错误率 → 3.5%（book:c0602，对）；T2 rsLoRA 缩放 → lora_alpha/math.sqrt(r)（hetero:lora_0079，对）。
- T3「接着前面两轮回答：ResNet 的错误率是多少，rsLoRA 的缩放系数又是什么？」→ resolved_question **正确合并**两个问题（“2015年的ResNet把ILSVRC…降到了多少？PEFT的rsLoRA…缩放系数…改成了什么？”）。
- 实际 research：answer="INSUFFICIENT"、abstain=true、citations=[]；stop_reason=max_rounds、3 轮；usage 15,844 in / 349 out / 6 calls / ¥0.034480（6 calls = plan1+assess3+answer1+resolver1）。
- 逐轮：planner 首轮把 ResNet 子查询发给 **news**，搜 "ResNet 2015 ILSVRC classification error rate top-5"；rsLoRA 子查询发 hetero，正确证据 hetero:api_peft_package_reference_lora_0079 已在；**18 条 evidence = 14 news + 4 hetero + 0 book**。assess 每轮都说缺 ResNet 2015 错误率，next query 仍只搜 news 的 "top-5/3.57%"，没有换库，max_rounds 后 answer 只能说 INSUFFICIENT。
- 归因：不是 context_resolve 错，是 **按库 planner 的库选择错误 + assess 补查没有换 collection/book fallback**。原 T1 已能从 book 答 3.5%；T3 合并让 planner 把 ResNet 归到 news 并套用 top-5。

## 改动边界与下一步

- 本轮新写了 runner / helper / 多轮数据，并真实调用了已批准的 pilot；未改旧数据结果、未重新调 gate 阈值、未改 planner/assess 后重跑。任何再跑都要先报题数、token/费用、耗时、验收并另批。
- 候选修复（尚未改代码、未验证收益）：① context_resolve 在多个同等候选 antecedent 时优先走 clarify；② planner 改复合题子查询的 collection 规则 / book 兜底；③ assess 在 missing 但同库无新证据时允许换库或回退三库，并避免重复错词。须先拿这 3 条 trace 做本地规则级测试，再申报新一轮小样。
- 不可宣称：四类全部解决、准确率普遍提升、闲聊端到端省了 token、真歧义 false-pass 解决。可宣称：Chat Gateway 真实串通、旧 35 无回归、清晰短指代 6/6、真歧义 1/3 + 跨轮 1/2 暴露了三个具体错误。
