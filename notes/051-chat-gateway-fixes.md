# 051 · Chat Gateway pilot 三处失败：本地修复、测试与下一轮申报（未调用 LLM API）

日期：2026-12-21。用户 m04785「行」批准先做零 API 修复/测试，再申报新的小批付费复测。本文只记录本地修改与验证；**本轮 LLM API 0 calls / 0 tokens / ¥0，未用 LLM 重跑**。

## 一句话结论

针对 `notes/050-chat-gateway-pilot.md` 的三处失败，改了 resolver/planner/assess 提示词，加入窄口径的歧义 ready 兜底和确定性未搜库 fallback；只重写多轮 v2 的 mt_a02 题面并留存变更清单。mock 全过、v2 校验 PASS、真实本地检索能召回 quicktour 的首条证据。**这些都不是修复在真实 LLM 上生效的证据；下一轮仍需单独批准。**

## 1. 改了什么

### 1.1 mt_a03.t2：防止单数指代被擅自扩成「各 / 分别」
- 文件 `src/rag_service/chat_agent.py`：增强 `RESOLVER_SYSTEM` 规则 4。前答给出两个以上有不同答案的选项（不同设置/字段/示例），用户只问「那它是哪个」而未选择 → clarify；只有用户选定一个或只有一个合理解释才 ready。
- 新增 `_is_broadened_singular_followup(message: str, resolved: str) -> bool`（无 LLM）：当前消息有指代词 + 单个疑问词，而 resolved_question 多了「各/分别/两者/两种/both/each/respectively」，且用户原句没有这些多对象词 → 判为 broadened singular。
- `resolve()` 在解析到 ready 后启用该兜底：`resolved_question=None`、`resolver_error="ambiguous_ready_guard"`、固定澄清 `你指的是上一个回答中的哪一种情况？请写明具体对象或条件，我再检索。`，resolution action=clarify；不会进入 gate/research。**只兜底这个已验证的窄形状，不是通用歧义检测器；没有改响应 schema。**
- 回归新增 `test_ambiguous_singular_followup_is_clarified_not_broadened`。

### 1.2 mt_x02.t3：planner 选对库 + assess 换库
- `src/rag_service/research_agent.py` 的 `PLAN_SYSTEM`：事实的「主场」决定 collection，不是关键词在哪出现就选哪。book：中文教材里的概念、算法、实验、数值结果（如 ResNet error rate / ReLU 初始化 / Dropout）；hetero：库/API 文档、代码用法、配置默认值（PyTorch / Transformers / PEFT-LoRA）；news：新闻事件、公告、人物、公司、带日期的报道。复合题按子句独立选库，不得把所有子句丢给一个库。
- `ASSESS_SYSTEM` 强调：同一错库换措辞不是进展；缺失事实要去未搜且目录显示可能覆盖的库。`ASSESS_USER` 现在显式写入 `Collections already searched: …` / `Not yet searched: …`。
- 新增纯本地函数 `_source_fallback_queries(question, all_queries, candidates, limit=MAX_NEXT_QUERIES=2)`：在一次 insufficient assess 已产出非空 next_queries、且它们的 collection **全部已经搜过**、仍有未搜库时，用原问题（压缩空白截 300 字）生成对未搜 collection 的查询，排到候选最前、总槽位仍为 2；返回 `(fallback + candidates)[:limit], fallback`。如果模型已自己换新库，不覆盖；candidates 为空/全库都搜过/最后一轮，也不触发。
- 触发发生在 `assess()` 的 sufficient / max_rounds / no_query 早退之后；`all_queries` 和 `pending` 使用含 fallback 的列表，Send 正常并行检索。trace 增加 `n_model_next` 与 `auto_source_fallback`，`n_next` 为最终派发数。无一额外的 LLM 判定。x02 形状（已搜 hetero+news，模型只重试 news）会补一条 book 原问题；若只搜过 news，两个未搜库各补一条，预算只有两槽，会挤掉模型同库重试。
- 回归新增 3 项：source fallback 命中未搜 book、模型自己换库时不覆盖、helper 条件与 limit。

### 1.3 mt_a02：修的是评测题唯一 gold，不掩盖模型
- v1 `data/chat_pilot_multiturn.jsonl` 与 v1 结果均不覆盖，原 sha256 `a34628d7e221d7f05f60a785c4c756a59cc7164c0f831adc559eb40d2a4e1dc7` 重算未变。
- 新 `data/chat_pilot_multiturn_v2.jsonl`：11 线程 / 27 turn，**只改 mt_a02**；sha256 `6eb5ce60ad937624a8d353fdc9bb624828f7ca6e5563be1a40a72d8a2d51869c`。t1 改为「PEFT 的 LoraConfig **quicktour** 使用示例里，lora_alpha 和 lora_dropout 分别是多少？」；alpha 期望 16→32，dropout 仍是 0.1；t3「我问的是 lora_dropout。」不改，anchor_any 改 `quicktour`；t2 仍期望 clarify。
- 新 `data/chat_pilot_multiturn_design_v2.json` 记录原因与变更：v1 泛问示例，而官方 quicktour 是 alpha32/dropout .1、package reference 是 alpha16/.1、quantization 是 alpha8/.05，所以 v1「唯一 gold=.1」不成立；v2 只锚定 quicktour 单示例，gold 唯一。

## 2. 本地验证证据（均无 LLM API）

- `python tools/run_chat_pilot.py --multiturn-questions .../data/chat_pilot_multiturn_v2.jsonl ...` **不加 `--run`**：exit 0，输出 `VALIDATION ONLY: 35 old questions + 11 threads/27 turns; no API called.`；用全新 v2 输出路径，不覆盖旧产物。此分支在加载 runtime/API 前 return。
- 真实本地 `CrossCorpusRuntime(device='cuda').search('hetero', v2_a02_t1, top_k=5)`（无 LLM，加载 26.4s）：rank 1 是 `hetero:api_peft_quicktour_0013`，rerank score 0.999384，标题 Quicktour，正文 `LoraConfig(... r=8, lora_alpha=32, lora_dropout=0.1)`。rank2 的 guides 是 alpha32/.05、rank4 package reference 是 alpha16/.1、rank5 FAQ 是 alpha32/.05，说明 v1 的歧义是真实的，v2 的 quicktour 词能召回唯一 gold。**这是原始题面直接搜的本地召回检查，不是 planner 重写后的真实运行，也不是准确率。**
- 主环境 `D:/anaconda/envs/minimind/python.exe tools/test_research_agent_mock.py`：**15/15 PASS**（原来 12 项 + 上述 3 项），exit 0。
- `.venv/Scripts/python.exe -B tools/test_chat_agent_mock.py`：**11 组 PASS**，exit 0（新增歧义兜底组；含澄清、不检索、预算/usage、SQLite 幂等旧回归）。stderr 的 `missing index in test` 是故意测试 runtime 缺失的预期异常。主 env 无 langchain_core，需用 .venv；用 `-B` 避开本机 .pyc 替换权限错误。
- `.venv/Scripts/python.exe -B tools/test_chat_pilot_helpers.py`：`CHAT PILOT HELPER TESTS PASSED (no API)`，exit 0。修改后的 research_agent/chat_agent 及测试 py_compile 通过。

## 3. 边界（不得夸大）

- prompt 与 fallback 只在 mock 上验过；真实 LLM 是否照新提示换库/澄清、是否以额外轮次换更高成本，一概未知。**尚无修复后 token、费用、通过率或准确率。**
- guard 只认窄的指代+单疑问词→resolved 扩成多对象的形状；其他歧义形式、模型提前 sufficient 仍可能漏。fallback 只在 insufficient 且模型有候选时运行，不纠正错误的 sufficient，不改变 max_rounds，不增加第二判官。
- v2 是为了去掉 v1 第二个歧义而事后重写的一道评测题：v2 不能与 v1 数字硬当同题 A/B；v1 旧结果保留作为历史记录。
- 真实本地 top5 只验证可用证据在首位，不替 LLM 判断/引用/生成背书。

## 4. 下一轮付费复测申报（写入时未获批准、未执行）

1. **做什么**：同一 `tools/run_chat_pilot.py`，用现在的 resolver/planner/assess 和 `data/chat_pilot_multiturn_v2.jsonl`，一遍旧 35 回归 + 一遍新多轮 11 线程/27 turn；新输出 `out/chat_pilot_v2_*`，不覆盖 v1；不重建 gate、不调阈值、不改 max_rounds=3/top_k=5/model。
2. **规模**：62 个真实 `/api/chat` 请求（35 单轮 + 27 多轮，多轮含澄清时 resolver-only），约 210–240 次模型调用（上一轮 213；新 fallback 可能多若干检索/评估/回答 call），一次整批，无后台续跑。
3. **token 与费用**：上轮实测 340,629 input + 13,193 output = 预算价 ¥0.786802（input ¥2/M、output ¥8/M，估算价非发票）。这轮提示词更长且可能多一轮 fallback，预计约 ¥0.8–1.2；沿用整个批次共享 `CostBudget` 硬上限 **¥2.00**（含 resolver+research），到限停止并报账，不追加调用。
4. **耗时**：上轮 wall 167.9s + 模型加载约 23s；这轮预计约 3–6 分钟（含加载、少量额外轮次，真实耗时取决于 API），单批不自动续跑。
5. **验收（运行前冻结）**：旧 35 保持上一轮门槛（35/35 gate retrieve；主20 success≥18、预期拒答2/2、invalid refs=0；MH15 final Coverage≥.70、AllGold≥8；读回一致、不中止）；新多轮 **11/11 线程、27/27 turn rubric 通过**，即 clear 6/6、truly ambiguous 3/3、cross-turn 2/2；特别是 `mt_a03.t2` 必须 clarify 且无 research/citation，`mt_a02.t3` 必须回答 quicktour 的 .1，`mt_x02.t3` 必须把 ResNet 数值与 rsLoRA 缩放都带合法引用答出。预算/HTTP 错、预算中止也算失败并如实报。
6. **仍不能声称**：即使全过，也只是单次小样、regex+citation existence 验收，不是语义正确率、不是所有歧义/多库问题皆已解决；v1 改 v2 后不是同题 A/B。失败保留归因，不自动复跑。
