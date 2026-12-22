# 056 · 跨场景多轮开发验证批：41/52 轮完整通过，花费 ¥0.677548

日期：2026-12-21 20:16（Asia/Shanghai）。用户 m06020「跑」只批准按 m06019 已申报的 24 线程 / 52 轮开发验证批，共享硬上限 ¥1.5；**本批只执行一次，最终 8×35=280 未生成未运行，旧 35 / 旧 27 未重跑。** 本文记录真实运行 + 零 API 失败归因，不修改冻结数据或评分规则。

## 1. 实际花费与运行完成情况

- 命令：`D:/anaconda/envs/minimind/python.exe -B -u tools/run_cross_scenarios.py --run --max-cost-cny 1.5 --max-rounds 3 --top-k 5 --device cuda --gate-device cpu`；dataset sha256 `1acf4995536635f2bb5c475edbd4b32d2a1de8e7d029d3ab384118b52f0e0fff`。
- **真实计费输入 292,634 + 输出 11,535 = 304,169 token，共 191 次模型调用；按预算价 input ¥2/百万 + output ¥8/百万估算 ¥0.677548**（非发票，未计缓存）。共享上限 ¥1.5，剩 ¥0.822452；rejected_calls=0、blocked=false、aborted=null。
- 调用拆分：resolver28 次，input 15,993 / output 1,696；research163 次，input 276,641 / output 9,839。research 内 planner49 次、assess65 次、answer49 次。
- **52/52 个请求成功、24/24 线程读回一致、run_clean=true、无检索错误事件、无无效引用。** 24 线程/52 轮；wall133s，模型准备 22.5s；20:13:43 开始，summary finished_at 为 2026-12-21 20:16:26。
- 输出：`out/cross_scenarios_v1_dev_results.jsonl`（1,588,759 B，sha256 7d9935ea14fb2016e80041b72cc38abc1eb3176a7b1849398ff2f8c1af394c8c）；summary`out/cross_scenarios_v1_dev_summary.json`（152,213 B，sha256 d4cd8487b92e875ca3a7b6c0241f938f483f6f2683b447309d3dcf4e941a158f）；checkpointsqlite`out/cross_scenarios_v1_dev_checkpoints.sqlite3`（34,840,576 B，sha256 8da8f6258a61352f96e716aeb0f0728696f98a644dbab5992a478e62086d39c7）；日志 `out/cross_scenarios_v1_dev_run.log`（15,738 B，sha256 c892765337ecf12994aec20c52401b61483057cfd61eb92ec26580c2a1b68a4b）。

## 2. 本批结果（事先固定的评测，没有事后改分）

| 层级 | 基础通过 | 完整通过 |
|---|---:|---:|
| 轮（52） | 45/52 | **41/52** |
| 线程（24） | 18/24 | **16/24** |

- 基础通过先看路由、状态、答案正则、预期澄清/拒答和引用存在性；完整通过再加证据是否足、是否按预期继续检索、是否收齐固定标准证据。**最终完整通过只有 41/52，不能把开发批叫通过，也不能把这数字当最终验收准确率。**
- 3 个澄清轮基础与完整都 3/3；43 个应答题轮基础 37/43、完整（基础与阶段都通过）34/43；要求拒答 6 轮基础 5/6。43 个应答题中有 42 轮最终被判「证据足够」；全部标准证据命中的应答题轮 37/43。预期第二轮补证 3 轮只补到 1 轮；发生多轮的轮次 9。
- 停止原因：证据足够 44 轮、达到最多 3 轮 3 轮、没有可继续查询的缺口 2 轮。
- **阶段 pass 只适用于 49 个检索轮：40 通过、9 不通过；3 个澄清轮没有阶段检查（null）。完整通过的 41 = 基础通过且阶段通过 38 + 3 个澄清轮。** 不要写成「阶段通过 44/52」。
- 应答题 43 轮的阶段覆盖：精排前候选池 .937984 → 精排前 20 .937984 → 精排后前 5 .910078 → 最终证据 .910078；第一轮证据 .867442。精排前 20 到前 5 平均下降 .027906；预期拒答 6 轮最终参考上下文平均 .583333。计划所选资料库对所需库的平均覆盖率 .979592；有 2 个检索轮缺一个计划中的资料库。
- 答案内引用标记 83 处、去重引用值 75 条，无效引用 0；引用校验只查该 id 是否在本轮证据内，不证明文字意思支持。

### 2.1 八组结果

| 组 | 线程（基础/完整） | 轮（基础/完整） | 花费 ¥ |
|---|---:|---:|---:|
| clear_reference | 3/3 · 3/3 | 6/6 · 6/6 | 0.046274 |
| true_ambiguity | 3/3 · 3/3 | 9/9 · 9/9 | 0.053580 |
| cross_turn_synthesis | 2/3 · 2/3 | 6/7 · 6/7 | 0.058512 |
| parallel_two_source | 2/3 · 2/3 | 5/6 · 5/6 | 0.067972 |
| bridge_two_source | 2/3 · 2/3 | 4/6 · 4/6 | 0.071800 |
| three_source | 2/3 · 1/3 | 5/6 · 4/6 | 0.100288 |
| gap_second_round | 2/3 · 1/3 | 5/6 · 3/6 | 0.148158 |
| insufficient_abstain | 2/3 · 2/3 | 5/6 · 4/6 | 0.130964 |

## 3. 11 个完整失败轮与归因

完整失败：dev_synthesis_01.t3、dev_parallel_02.t1、dev_bridge_03.t1、dev_bridge_03.t2、dev_three_02.t2、dev_three_03.t2、dev_gap_02.t1、dev_gap_03.t1、dev_gap_03.t2、dev_abstain_02.t1、dev_abstain_02.t2。其中基础已失败 7 轮；基础通过但阶段失败 4 轮。

### 3.1 证据判断说够用，回答步骤却固定拒答（4 轮相互矛盾）

- **dev_synthesis_01.t3**：问 PEFT LoRA Usage 示例 r=16、lora_alpha=16 时 rsLoRA 的缩放系数。首轮计划查询 `PEFT LoRA rsLoRA scaling formula rank r lora_alpha scaling factor`，目标块 `hetero:api_peft_package_reference_lora_0079` 在精排前排第 2，**精排后掉到第 6，被前 5 截掉**。最终证据仍有公式块 `hetero:..._0033`（写有 `lora_alpha / sqrt(r)` 和 r=8 的示例）；评估步骤判证据足够（sufficient），回答却准确输出 `INSUFFICIENT`。最终 gold coverage0。
- **dev_bridge_03.t1**：问百度向 Hinton 和他一名学生出价多少。第 1 轮只查 news，漏了组内要求的 book；前 5 证据第一条 `news:d027_c010` **原文已写** “Baidu offered Hinton and his students $US12 million ...”，评估步骤判够用，回答仍然 `INSUFFICIENT`。最终 gold coverage 1/3，计划库覆盖 .5。
- **dev_bridge_03.t2**：问拍卖到 4400 万美元时 Hinton 和学生想去哪家公司。证据第一条 `news:d027_c013` **原文已写** “at $US44 million ... they wanted to work for Google”；评估步骤判够用，回答仍 `INSUFFICIENT`。gold coverage 1，阶段只因回答拒答失败。
- **dev_abstain_02.t1**：问 AI Alliance 正式成员的确切数量。3 轮后评估步骤说证据足够，回答却正确输出 `INSUFFICIENT`。这是第 4 个「评估够用但回答拒答」记录。

合计 4 个 record 同时 `sufficient=true` 与 `abstain=true`；没有出现 `sufficient=false` 但回答非拒答。已核对回答节点的输入构建 `research_agent.py:405-412`：它把当前全部 evidence 交给回答提示。证据正文上述必要句子确实在最终 evidence 与提示输入文本中，**不是没检索到，也不是日志把正文丢了**；是 assess 和 answer 的模型输出互相矛盾。不能把它们合成一个「准确率」，也没有在此轮改提示或加第二次回答调用。

### 3.2 很可能是评测正则/标注问题（不改本轮正式分数）

- **dev_parallel_02.t1**：答案说 bias 可取 `none`、`all` 或「仅训练 LoRA 偏置参数」这三个值，意思对；正则只认 `lora_only` 或带 LoRA、bias 的英文组合，中文「仅训练 LoRA 偏置参数」不命中。阶段通过，基础失败。
- **dev_three_03.t2**：答案写“默认用 Kaiming-uniform 初始化权重 A、将权重 B 设为 0”，关键意思对；检查只认 `zero|零`，不认阿拉伯数字 `0`。阶段通过，基础失败。
- **dev_abstain_02.t2**：题面自己写「如果没有，就按资料不足处理并简述」。答案给了约 45 个组织、说明没有精确数字，并按资料不足处理，有合法引用；但检查只接受精确 `INSUFFICIENT` 且 abstain=true 这一种写法，基础失败。与此同时评估步骤又说证据足够。题面要求和评测口径冲突，下一版数据要二选一。
- **dev_three_02.t2**：答案包含 LeCun、Meta 首席 AI 科学家、说唱专辑（真名《Deep Learning》）；基础检查全过，固定 gold 5 条只命中 4 条。缺的 `news:d054_c002` 来自 **2023-11-21 另一篇报道**，题面限定的是 2023-12-05 TechCrunch 关于 AI Alliance 的文章，答案已引其 `news:d268_c004`。这一条更像是固定 gold 过严，不是缺答案，需审后再决定 final 标注。

### 3.3 检索/计划/多轮补证的失败

- **dev_gap_02.t1**：答 Sam Altman 的正则通过，3 轮后最终 gold coverage .5；gold 命中按轮是 {1:0, 2:0, 3:1}。是第 3 轮才补到，不满足事先「第 2 轮补回」的约束。
- **dev_gap_03.t1**：比较 The Independent 与 The Age 对 Taylor Swift 报道，答案正则通过但只用了 1 轮就停，最终 gold coverage .5，缺 `news:d044_c005`。已读两段：用了的 d044_c006 主要说不能确认恋情，不是题面要的「The Age 只报道到场、没提公开谈感情」；不能把它直接判为误伤。基础正则只看 yes，没有判断具体比较论证是否成立 → 基础通过也偏宽。
- **dev_gap_03.t2**：问上一轮答案里哪家媒体只报道 Swift 到场没提她公开谈感情，期望 The Age；3 轮后没有命中任何 gold，最终输出 `INSUFFICIENT`。第 2 轮扩展查询有 book、hetero 也有 news；沿用上一轮答案作为语境后未有效切到所需证据。这个要查多轮计划/证据续接，不能只怪最终回答。

## 4. 结论与下一步（未付费）

- 本轮是开发诊断，不是最终成绩；**只看事实：完整通过 41/52、基础 45/52、线程 16/24；开发批没有全过。** 不能外推为通用准确率，也不能用这个数字替代后面 280 的验收。
- 零 API 可先做：修两条明显漏匹配的正则（中文「仅训练 LoRA…」、「数字 0」）；修 dev_abstain_02.t2 的题面/检查冲突；复核 d054_c002 与 d044_c005 的 gold 定义。对 4 个评估/回答矛盾，先记录为失败，**不事后改分**；可筹备「评估说够用时，回答再核验，或在提示中明确必须用证据作答」的小改，但任何重新调模型仍需另报数据量、预算与验收并等批准。
- final8 类 ×35=280 线程还未写题、还未生成、未运行；按用户 m05582 仍需在开发批复盘后，另写独立新题、另报估算和硬上限、等明确批准。最后接本地对话页手测也不是这一批的产出。
- 尚未做 final 的预算申报；用户此前总预算 ≤¥10，本批 ¥0.677548 已用，不能自行预支后续。

## 5. 本轮复算提醒

- summary 是权威数据源；`summary.evaluation.overall.n_turns_full_pass=41`、`base_pass=45`。stage_pass 按 `turns[].stage_pass` 是 40 true / 9 false / 3 null；**之前对话里的 「stage_pass 44/52」 是错的，以这里或 summary 为准。**
- 逐轮检查失败原因见 `summary.evaluation.turns[*].{base_failures,stage_failures,answer_checks}`；逐轮证据 ids 在 `results.jsonl` 的 `response.research.retrieval_events[*].diagnostics`。
