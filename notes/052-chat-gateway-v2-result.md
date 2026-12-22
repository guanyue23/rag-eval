# 052 · Chat Gateway v2 复测结果：原三处通过，新出现两处过度澄清，验收未全过

日期：2026-12-21 18:41；按 m05013/m05014 对 051 §4 已申报方案的「继续」执行。整批硬上限 ¥2.00，只跑一遍，无自动续跑，不覆盖 v1。

## 一句话结论

**跑完，但不是全绿：ACCEPTANCE GO=False（runner exit 1）。旧 35 达标；多轮从上一轮 24/27 到 25/27，原先失败的 a03.t2、a02.t3、x02.t3 这次都过，但原 clear_reference 中 mt_c02.t2、mt_c05.t2 变成 clarify，clear 组 4/6 线程（10/12 turn），未达到预冻结的 27/27。不能称「修好了」。**

## 实际花费与规模（先报账）

- **200 次 LLM calls；input 345,119 + output 12,305 = 357,424 tokens；预算价估 ¥0.788678**（input ¥2/M、output ¥8/M，非发票）。共享 CostBudget 上限 ¥2.00，剩 ¥1.211322，占上限 39.43%。blocked=false、rejected_calls=0、aborted=null。
- 旧 35：¥0.605254；新多轮：¥0.183424。多轮分段：clear ¥0.080682、ambiguous ¥0.048824、cross ¥0.053918。62/62 HTTP 200。
- summary wall_seconds=140.6s。模型/gate/阈值/max_rounds3/top_k5 与 051 申报一致，v2 数据走同一新 runner。
- 上一轮（v1）：213 calls / 340,629 in / 13,193 out / ¥0.786802。这轮 calls 少 13、总 token 多 3,602、预算价多 ¥0.001876；不是同题同提示的 A/B：本次改过 resolver/planner/assess 提示并替换了 mt_a02 的题面与 oracle。
- 输出（全新，未覆盖 v1）：out/chat_pilot_v2_regression_results.jsonl（35 行）、out/chat_pilot_v2_multiturn_results.jsonl（27 行）、out/chat_pilot_v2_checkpoints.sqlite3、out/chat_pilot_v2_summary.json。原 v1 / data v1 未改。

## 预冻结验收结果

| 检查 | 本次 | 门槛 | 结论 |
|---|---:|---|---|
| 旧 35 gate/route=retrieve | 35/35 | 35/35 | 过 |
| 主 20 success | 20/20；可答 rubric 18/18；预期拒答 2/2 | ≥18 成功、拒答 2/2 | 过 |
| 无效引用 | 0 | 0 | 过 |
| MultiHop-15 final coverage | .7222（initial .6667），AllGold 8，multi-round6 | coverage≥.70、AllGold≥8 | 过事先门槛 |
| 读回一致；无预算/HTTP 中止 | true；62/62 200 | 必须 | 过 |
| 多轮总 | **25/27 turn；9/11 线程全过** | **27/27** | **不过** |
| clear_reference | **4/6 线程，10/12 turn** | 6/6 | **不过** |
| truly_ambiguous | 3/3 线程，9/9 turn | 3/3 | 过 |
| cross_turn | 2/2 线程，6/6 turn | 2/2 | 过 |

补充：旧 35 虽然过事先门槛，不能写成与上轮持平。MH15 上轮 final coverage .7889 / AllGold 9，本轮 .7222 / AllGold 8（上轮 sampling 也有小波动；本轮还改了提示，不能归因某一因素）。

## 原先三处现在怎样（本次单次证据）

- mt_a03.t2「那它到底是哪种分布？」本次 needs_clarification / clarify，check 通过；没进入 research/answer（满足「该问就问、不检索」验收）。
- mt_a02.t3「我问的是 lora_dropout。」在 v2 quicktour 单示例题面上 completed，rubric 通过（alpha32/dropout .1 唯一题面）。v1 该题 oracle 不唯一，不能与 v1 直接比。
- mt_x02.t3 本次 completed / route=retrieve、过验收；说明本次实际调用走到答案且含 ResNet 数值、rsLoRA 缩放、合法引用，不再 INSUFFICIENT。本轮是「改提示+fallback」整包，不能单由这次结果归因某一个具体步骤贡献；没有逐因素消融。

## 新出现两处失败（必须保留，不能改门槛）

### mt_c02.t2：「那 r 呢？」
- t1 问 PEFT 的 LoraConfig 示例 lora_alpha 和 lora_dropout；系统答 Quicktour alpha32/.1、LoRA 用法 alpha16/.1、量化指南 alpha8/.05，三个例子（v1 t1 也列三个）。
- t2 结果为 needs_clarification / route=clarify，clarification：「你问的是哪个示例里的 r？是 Quicktour 示例、LoRA 用法示例，还是量化指南示例？」没有检索。固定 rubric 期望 completed，r=16（anchor LoraConfig/PEFT/LoRA）。
### mt_c05.t2：「它主要用来消除哪种延迟？」
- t1 问 PEFT 哪个函数合并 adapter；系统答 merge_and_unload，同时说文档也提到 merge_adapter。
- t2 结果为 needs_clarification / route=clarify，clarification：「你问的“它”是指 merge_and_unload 还是 merge_adapter？…」没有检索。rubric 期望 completed，延迟结合 merge_and_unload 的推理/独立加载延迟，anchor merge_and_unload/LoRA/adapter。

### 诊断（不盖过 rubric）

- 两条 clarification 都是模型自己生成的问句，不是新增的 _is_broadened_singular_followup 固定兜底；轨迹是 resolver 单次调用→clarify，未进 gate/research。
- 051 把 RESOLVER_SYSTEM 规则 4 加严成「前答列多个有不同答案的备选、用户单数指代没选择→clarify」。本轮实际前答确实列了多个示例/函数，所以模型照新规则追问；一轮前在旧提示下两条 t2 都 completed 通过。**证据指向：修复 a03 的同一改法把分辨阈值推过头，牺牲了两条原先算 clear_reference 的题。**这是基于前后输出+提示的诊断，无额外对照实验。
- 同时这两条「clear」标注本身偏弱：前答已经给了多个对象，用户「那 r 呢／它」没说选哪一个。旧提示直接猜一个对象并答，v1 判过；按严格对话原则，新 resolve 追问是合理的。不能因为验收失败就把真实歧义硬改判通过；也不能宣称 2 条都是模型错。下一版应先决定数据口径：要么改 t1/追问让对象唯一（新数据版本并记录），要么把它们改标 expected clarify / 重设计问题。v2 数字仍照实记失败。

## 结论边界与下一步

- 本轮作为已批准的单次小批已完结，无后台任务；不自动复跑、不再调 API。
- 可讲：旧 35 过门槛；原三处症状这次都过 rubric；但多轮 25/27 未过，新暴露过度澄清；是很有面试价值的 badcase。
- 不可讲：全部修好 / 准确率提升 / 27/27 / 越澄清越好。regex + 引用存在性也只是弱验收。
- 建议下一步零 API：先审这两题的评测口径与 resolver 规则边界，决定重写题面/标签的新数据版本（或把规则收窄），设计可解释的对照验收；若要再付费跑，另报规模、预算上限、耗时、验收并等批准。本次不把任何额外试验包含进来。
