# 054 Chat Gateway v3 真复测结果（2026-12-21 19:12）

> 执行依据：m05313「跑」= 明确批准 m05312 的 v3-only 单批：11 线程/27 轮，不重跑旧 35；同 runner/模型/gate/max_rounds=3/top_k=5；硬上限 ¥0.50。
> 结论：事先冻结的验收条目全部 true，脚本打印 ACCEPTANCE GO=True。只是 27 轮单次小样、确定性 regex +引用存在性检查，不是语义正确率，也不是相对 v2 的同题 A/B。

## 1. 实际花费与运行

- 27 个 POST /api/chat（聊天入口）请求全部 HTTP 200；总 88 calls = resolver + research。
- input token81,558 = resolver 8,514 + research 73,044；output token3,913 = resolver 744 + research 3,169；合计 85,471 tokens。
- 预算价：81,558×¥2/百万 + 3,913×¥8/百万 = **¥0.194420**；上限 ¥0.50，剩 **¥0.305580**；rejected_calls=0、blocked=false、aborted=null。非发票，未计缓存折扣。
- summary 的 wall_seconds=57.9s；日志记 runtime 加载 26.2s，gate encoder 加载另计且总启动时间未单列。无自动续跑。
- 启动小插曲：第一次误用项目 `.venv` 解释器，在导入 jieba 时 ModuleNotFoundError，发生在 API 客户端创建前，**0 calls / ¥0**、未产生结果文件；日志改名为 `out/chat_pilot_v3_attempt1_import_error.log`。改用 runner 文档指定的主环境 `D:/anaconda/envs/minimind/python.exe` 后完整跑完；这一批只向模型付了一次费用。

## 2. 验收结果：27/27 通过

| 组 | 线程 | 轮次 | 通过轮 | calls | input | output | 预算价 ¥ |
|---|---:|---:|---:|---:|---:|---:|---:|
| clear_reference | 6 | 12 | 12/12 | 42 | 38,444 | 1,813 | 0.091392 |
| truly_ambiguous | 3 | 9 | 9/9 | 24 | 20,366 | 1,067 | 0.049268 |
| cross_turn | 2 | 6 | 6/6 | 22 | 22,748 | 1,033 | 0.053760 |
| 合计 | 11 | 27 | **27/27** | 88 | 81,558 | 3,913 | 0.194420 |

- 路由：retrieve24 轮、clarify3 轮；completed24、needs_clarification3。
- 真歧义组第 2 轮三条都是 clarify 且 research=null：mt_a01.t2、mt_a02.t2、mt_a03.t2；第 3 轮用户补对象后 9/9 轮通过。
- clear 两条刚纠正的题面均过：mt_c02.t2 问「LoRA 文档的 Usage 示例里，那 r 呢？」得到 r=16，引 `hetero:api_peft_package_reference_lora_0019`；mt_c05.t2 将「它」解析为 merge_and_unload，回答它消掉推理时延迟，引 `..._0203`。
- 前轮失败补项：mt_a02.t3 回答 quicktour 示例 lora_dropout=0.1，引 `hetero:api_peft_quicktour_0013`；mt_x02.t3 同时答 ResNet 2015 错误率 3.5% 与 rsLoRA 缩放 lora_alpha/math.sqrt(r)，共 3 条引用。
- 引用：24 轮有 research，共 31 条引用，0 条不在当轮 evidence 的 cid 集合内。注意这仅说明引文存在。
- 11 个线程读回全部 HTTP 200，问题与 turn_id 顺序各自相符，thread_id 唯一性检查 true（11/11）。

## 3. 为此批做的最小改动

- `tools/run_chat_pilot.py` 新增 `--skip-regression`（跳过旧35）：本批只 enumerate11 条线程/27 轮，汇总写 regression_rows=0；旧35 的 regression 输出文件未生成。config 记录 skip_regression=true。
- 同文件加入 skip 分支的 acceptance：要求 27 行全过、三组均 true、读回一致、multiturn invalid_refs=0；同时从 response.citations 与 response.research.evidence 的 cid 集合现算多轮引用合法性，写进 summary。标准（非 skip）分支口径不变。
- 未改 prompt、模型、gate、阈值、max_rounds、top_k、v3 题面。v1/v2 输入哈希仍为 a34628d7…4e1dc7 / 6eb5ce60…d51869c；v3 1d7b02d8…f402f144。旧 v1/v2 预算/结果全部不改。

## 4. 边界与不能说的话

- 这是 v3 修正题面的首次结果，不能作为「加严提示导致模型退步」的证据；v3 改了两条题面，27/27 也不能与 v2 的 25/27 作为同题 A/B，更不能单归因到某条修复或宣称准确率提升。
- **本批没跑旧35**，只沿用 v2 旧35达标的事实；不能把「本批全过」写成「旧35本轮也通过」或全套无回归。
- 验收是事先冻结的 regex + 引用存在性 + 读回检查，不是语义判分；未测其他题、其他模型、其他阈值，不外推。v2 已知数据/规则校正仍以 §4.24/033 为准。

## 5. 证据文件（均在项目的 out 下）

- `chat_pilot_v3_multiturn_results.jsonl`（27 行，sha256 a737dc36729c36de32ae0645087edf981b1e8c0229e5f48a89cf02b584483748）
- `chat_pilot_v3_summary.json`（sha256 d251f49893d7873ad01f84f59f4c964f871018725d2896ec91ad9f4d0a2c404c）
- `chat_pilot_v3_checkpoints.sqlite3`（sha256 8978e97dd6b9766dae01edf7c01402ad8b5aa83dd38147c207ec0925ac341180）
- `chat_pilot_v3_run.log`；`chat_pilot_v3_attempt1_import_error.log` 仅保存零 API 的 .venv 导入失败证据。
