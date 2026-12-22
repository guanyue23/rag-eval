# 063 跨场景最终评测规则修正 v2（2026-12-22）

## 0. 一句话
- 按用户 m07958 批准，先修已确认的两类评分规则问题：35 条补证标签中首轮已全中的 24 条、34 条答案检查假阴性。**只对同一份已保存的 595 轮回答做离线重评，模型调用 0 次、输入/输出计费片段 0、预算价 ¥0.000000；未重跑任何题、未改任何回答，原正式 v1 文件未覆盖。**
- **新口径：轮基础通过 576/595、轮完整通过 503/595；线程基础通过 262/280、线程完整通过 202/280。** 新口径是修正后的机械规则值，不是语义正确率，也不是 RAGAS 分数。旧的 542/462、231/166 只保留为 v1 历史读数。
- 后续 tools/run_cross_scenarios.py 改为导入 tools/evaluate_cross_scenarios_v2.py；旧 evaluate_cross_scenarios.evaluate() 的默认 rules_version="v1" 保留用于复现旧口径。旧 data/cross_scenarios_v1_final.jsonl、results、summary 的 SHA-256 全部未变。

## 1. 改了什么

### 1.1 补证标签：首轮已经齐，不再硬要求第二轮
- v1 对每个 expect_gap 都要求 first_round_coverage < 1、round_count >= 2 且最终全覆盖。实际有 24 条首轮覆盖已=1、sufficient=true、只跑 1 轮，只因前提没出现被记阶段失败。
- v2：只有首轮覆盖 < 1 且到最终轮仍未恢复时，才记 “first-round gap did not recover by the final round”；首轮已全覆盖直接过。24 条现在完整通过。剩余 11 条真的首轮<1：7 条完整通过、4 条仍失败（final_gap03.t1、final_gap11.t1、final_gap19.t1、final_gap26.t1；final_gap26.t1 最终全覆盖但 sufficient=false）。
- 这个修正只动阶段/完整通过的判断，不改任何中间轮数、冻结回答、证据或预期标签。

### 1.2 答案检查：补同义写法、上标归一、两条错置检查
- answer_check 在 v2 先做 NFKC 再匹配，使 2×10⁻⁵ 与 2×10^-5 等价；并追加已人工确认的有限同义模式：如「仅训练 LoRA 的 bias/偏置」「两个」「同时使用」「表现力」「error」「16」「首次」「都快」「微软…lora」。
- 对 final_br_D6.t1 和 final_br_D7.t1：旧 checks 含与题面不符的 boom 检查。D6 改为查 cuda、cudnn、芯片；D7 改为查 cuda、gpu、460 万/4.6m、放缓。均为人工逐条读题面与回答后修正，不是按结果放水。
- 20 条此前被同义/格式挡住的回答通过；2 条错置检查通过。仍有 19 条基础失败：8 条只缺合法内联引用、6 条应回答却误澄清（没有答案）、4 条实际内容错误（final_amb_13.t3、final_br_C1.t1、final_br_C5.t1、final_three_04.t1）、1 条应拒答却作答（final_abstain_29.t2）。

### 1.3 自然语言拒答：语义上明确说了资料没有，也算拒答
- v1 只有精确输出 INSUFFICIENT 才算拒答。v2 新增 semantic_abstain：精确标记，或明确说资料/报道没有给出该信息（自然语言）。它只在 expected_abstain 分支参与通过判断，不用作全局语义分类器。
- 12 条明确说「资料未给出」的轮次由失败转基础通过；final_abstain_29.t2 实际回答了 Hinton 新闻问题，仍失败。12 条虽通过基础检查，但全部仍因记录的阶段字段（sufficient/ abstain 标记）不符，未转完整通过；完整通过 +41 的构成是 24 条补证前提修正 + 17 条答案检查修正。

## 2. 新数字

| 组（每类 70 轮、35 线程；真歧义 105 轮） | 轮基础 旧→新 | 轮完整 旧→新 | 线程基础 旧→新 | 线程完整 旧→新 |
|---|---:|---:|---:|---:|
| clear_reference | 63→68 | 56→60 | 28→33 | 24→27 |
| true_ambiguity | 98→99 | 89→89 | 28→29 | 24→24 |
| cross_turn_synthesis | 68→68 | 62→62 | 33→33 | 27→27 |
| parallel_two_source | 61→69 | 56→63 | 26→34 | 23→28 |
| bridge_two_source | 61→64 | 54→57 | 28→30 | 22→24 |
| three_source | 64→69 | 49→52 | 29→34 | 17→19 |
| gap_second_round | 70→70 | 42→66 | 35→35 | 7→31 |
| insufficient_abstain | 57→69 | 54→54 | 24→34 | 22→22 |
| **合计** | **542→576 /595** | **462→503 /595** | **231→262 /280** | **166→202 /280** |

- 基础通过 +34（+12 自然语言拒答、+20 同义/格式、+2 错置检查），完整通过 +41（其中 24 条是补证前提修正）；两个口径均无原通过变失败。
- 其他计数不变：澄清 35/35；应答题基础 472/490（原 450）、足够判定 464（原 464）、最终全覆盖 434（原 434）；预期拒答基础 69/70（原 57）；补到 8/35；多轮 137。
- **不要把 576/595 或 503/595 当语义正确率。** 576 是修正后的 base_pass；503 的 full_pass 还要求充足性字段和固定 gold 全覆盖。正则、引用存在性、覆盖都不是语义真值。

## 3. 新增/改动文件与证据

- data/cross_scenarios_v1_final_evalfix_v2.jsonl：347,686 字节，sha256 d4e9792387a9ac44a8223081b428081af9adca430f30e96a32490cb41b4dbf40。只改 37 轮的 checks；message、gold_cids、expected_abstain、route、status、expect_gap 等未改。说明 data/cross_scenarios_v1_final_evalfix_v2.design.json：1,778 字节，sha256 8e11631cd73edb38bb1fd2bf576e5141d51f125d52f862efa90b9a934b612c4f。
- 原 data/cross_scenarios_v1_final.jsonl 仍为 427aa9c905f386082f44dd97d38ed914ad134d9dbe4bd59123208ef4cc1c76d6；原 out/cross_scenarios_v1_final_results.jsonl 仍为 288ed18e96c0b8441b258904583e9d3814a984f47c278de1d7a731941d6cdf38；原 out/cross_scenarios_v1_final_summary.json 仍为 a122b34e2074aa5001be72ccf2464e389ab081a76308fb067ec04746239f5b56。
- 新 out/cross_scenarios_v1_final_evalfix_v2_summary.json：1,553,716 字节，sha256 7bbbe80823d180335bf4ad10f72502eb032e55a7c6300a6e6585766dd0956bb7；含 old/new overall、逐组、纯重评的完整 evaluation、usage 和 change_scope。
- tools/evaluate_cross_scenarios.py：evaluate_turn/evaluate 新增 rules_version='v2' 分支，默认仍 v1；新增 tools/evaluate_cross_scenarios_v2.py 包装为新入口；tools/run_cross_scenarios.py 已导入 v2。新增 tools/build_cross_scenarios_final_evalfix_v2.py（由 v1 生成 v2，校验 hash）、tools/rescore_cross_scenarios_final_evalfix_v2.py（只读 results + v2，写新 summary）、tools/test_cross_scenarios_evalfix_v2.py（32 assertions PASS）。
- 回归：test_cross_scenarios_eval.py 旧 26 assertions PASS；evalfix_v2 32 assertions PASS；test_cross_scenarios_v2_corrections.py PASS；final data 与 dev data 两个数据校验 PASS；py_compile PASS。

## 4. 只算最终答对怎么办？RAGAS 不是必需

- 若只交一个「终答正确率（最终答案是否答对）」：当前可先用修正后的 base_pass 当规则代理，576/595 = 96.81%（线程 262/280 = 93.57%）；它不检查证据是否齐全、sufficient 或检索过程，但仍检查引用是否存在、澄清/拒答形式等，不是纯语义的正确答案判别。
- 要真判「答案事实是否正确」：给每轮一条参考答案或「必须答中的要点」rubric，再让独立裁判只读问题、参考答案与系统最终答案，输出对/错或要点分。裁判是另一个模型，仍可能判错；要抽 50–100 条人工复核一致率。此步骤尚未做、需要另外的花费批准。
- RAGAS 是一个可选工具包，不是唯一标准，也不是「只看终答」的必需项。项目此前用它算的经典四指标是 faithfulness、answer_relevancy、context_precision、context_recall，里面没有单独的二元答案正确率。它可以算 answer correctness/ factual correctness 等，也要有参考答案与裁判模型，仍要花钱并校准。当前冻结数据没有独立参考文本答案，只有 checks 与 gold_cids，所以不能凭现有四条经典 RAGAS 分数回答「多少题答对」。
- 建议顺序：先用修正后的规则口径；若要更接近面试里「答对率」，先为 595 轮写参考答案/要点并跑独立裁判（下一笔预算），人工抽检；RAGAS 只作为可选评分器，不要同时把旧书 90 题的 RAGAS 分数嫁接到本轮。
