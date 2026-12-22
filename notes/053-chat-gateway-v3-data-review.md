# 053 · Chat Gateway 多轮题面 v3：先纠正两条 clear 标签，再做零 API 检索检查（2026-12-21）

> 范围：用户 m05110「继续」只延续上一条消息里的零 API 数据口径审查。**本轮 LLM API 0 calls / 0 tokens / ¥0；没有 v3 真实运行结果，没有新准确率或费用。**

## 1. 重新读 v1 输出后，先纠正前一晚的归因

v2 的 25/27 里有两条 clear_reference 未通过：mt_c02.t2「那 r 呢？」和 mt_c05.t2「它主要用来消除哪种延迟？」。我上一轮把它们写成「提示词加严后过度澄清」，这个说法不准确，现记录两条证据：

- **mt_c02**：v1 的 t1 已经给出三个 LoraConfig 示例值：quicktour 的 lora_alpha=32、lora_dropout=0.1；package reference 的 alpha=16、dropout=0.1；quantization guide 的 alpha=8、dropout=0.05。v1 t2 的 resolver 把它改写成泛问「PEFT 的 LoraConfig 使用示例里，r 设成多少？」，最后一次答案落在 16 并只引用 `api_peft_package_reference_lora_0019`。旧规则只要答案匹配 `16` 就判过，所以通过记录掩盖了它悄悄选了其中一个例子。
- **mt_c05**：v1 的 t1 主要说 merge_and_unload，也明确提到 merge_adapter 也能合并权重。v1 t2 把「它」解析成 merge_and_unload，于是答推理或独立加载延迟并引用 `0203`，旧规则也判过。这说明 v1 的通过与 v2 的澄清用的是同一个含混前情；两份记录不能证明模型变差。

因此：**按严格语义，v1 的两条 clear 标注本就不成立，v2 的澄清是正确行为。** 这是人工验收标准与数据的漏洞，不是已经证实的模型过度澄清。不得把 v1 的 6/6 当成已解决歧义指代的证据，也不得把 v2 从 25/27 写成模型退步。

## 2. 不改 v2，另建 v3 题面

新文件 `data/chat_pilot_multiturn_v3.jsonl`：11 个 thread、27 个 turn，分组仍是 clear_reference 6 / truly_ambiguous 3 / cross_turn 2；分组、expect 检查、anchor 全部没改。v1 和 v2 的题面、输出都不改；v3 与旧结果不能混算。`data/chat_pilot_multiturn_design_v3.json` 记录哈希、逐条 before/after（改前/改后）和理由。

| 位置 | v2 原句 | v3 新句 | 期望 |
|---|---|---|---|
| mt_c02.t2 | 那 r 呢？ | LoRA 文档的 Usage 示例里，那 r 呢？ | completed、retrieve、r=16 |
| mt_c05.t1 | PEFT 的 LoRA 文档说，哪个函数能把训练好的 adapter 权重合并进 base model？ | PEFT 的 LoRA 文档中，merge_and_unload 与 merge_adapter 两个函数，哪个不会在内存中保留 adapter 权重？ | merge_and_unload；来自 `api_peft_package_reference_lora_0204` |

另外，mt_c05 的 scenario 改为「选择后再指代：merge_and_unload→延迟」；t2 文本「它主要用来消除哪种延迟？」不变。没有改 prompt、解析规则或答案阈值：v2 resolver 规则 4 本身是严格的，本轮只把测试问题的所指写清楚。mt_c05.t1 的旧正则检查「答案含 merge_and_unload」会与题面重复，属于弱检查；应保留这一限制。

哈希（SHA-256，文件内容摘要）：

- v3：`1d7b02d864f8df5e362bb5f56ef57736a05e8d26c4ad175fe7009ddff402f144`
- v2：`6eb5ce60ad937624a8d353fdc9bb624828f7ca6e5563be1a40a72d8a2d51869c`
- v1：`a34628d7e221d7f05f60a785c4c756a59cc7164c0f831adc559eb40d2a4e1dc7`

新增无 API 测试 `tools/test_chat_pilot_v3_data.py` 用 .venv 的 python -B 跑：exit 0，PASS，验证 11/27、只两处用户句改动、expect 未变、哈希和 9 个未动线程一致。命令：

```powershell
.venv\Scripts\python.exe -B tools\test_chat_pilot_v3_data.py
```

## 3. 本地原始检索检查（不是端到端准确率）

用真实 CrossCorpusRuntime 加载本地向量模型、只调 search 搜索按原文或候选改写句，未调 LLM 远端接口：

- v3 mt_c02.t2 原句搜 hetero 前五：`faq_f0131_0003`、`api_peft_package_reference_lora_0123`、`faq_f0131_0001`、**`api_peft_package_reference_lora_0019`**、`api_peft_guides_peft_model_config_0011`。候选改写句「PEFT 的 LoRA 文档 Usage 示例中，LoraConfig 的 r 设成多少？」把 0019 放第 3，不是第 1。原文没写 LoraConfig，能召回目标但排名不稳。
- v3 mt_c05.t1 原句搜 hetero 前五：**`api_peft_package_reference_lora_0204`**、0207、0217、0127、`faq_f0053_0018`。目标正文写明 merge_and_unload 不会把 adapter weights 保留在内存。
- 候选 mt_c05.t2 改写句「PEFT 的 LoRA 文档中，merge_and_unload 函数主要用来消除哪种延迟？」前五：0127、**0203（第 2）**、0207、`developer_guides_model_merging_0003`、0204；0203 是推理/独立加载延迟的目标原文。

模型加载约 22 秒，仅本地 GPU 推理；检查不调用 resolver、planner、assess、generator，所以不能当作真实多轮通过率或费用证据。

## 4. 已做的无 API 校验与待批复测

不带 --run 的校验（validation only，仅校验数据与参数、不调用 API）：

```powershell
.venv\Scripts\python.exe -B tools\run_chat_pilot.py --multiturn-questions data/chat_pilot_multiturn_v3.jsonl --reg-out out/chat_pilot_v3_regression_results.jsonl --mt-out out/chat_pilot_v3_multiturn_results.jsonl --summary out/chat_pilot_v3_summary.json --checkpoint-db out/chat_pilot_v3_checkpoints.sqlite3
```

exit 0，只打印 VALIDATION ONLY; no API called；没有生成 out/chat_pilot_v3_* 结果文件。临时检索探针脚本已删除。

**待用户批准的下一批（未执行）**：同 runner、同模型、同 gate、同 max_rounds=3/top_k=5，只跑 v3 的 11 线程 27 轮，不重跑旧 35（本轮无 prompt/代码变化，旧 35 在 v2 已达标）。由 v2 多轮子集对照：27 轮共 82 calls、input 77,128 + output 3,646 tokens，按预算价 ¥0.183424。预计本批 ¥0.15–0.30，**硬上限 ¥0.50；模型加载另计约几十秒、运行约 1–2 分钟**（以 runner 实测为准）。验收：v3 27/27 条 rubric 通过（含 clear 6/6 线程、truly ambiguous 3/3、cross-turn 2/2；a03.t2 应澄清且无 research，a02.t3 quicktour 0.1，x02.t3 两个事实都有合法引用）、引用合法、没有用旧结果冒充 v3。即便全过也只是新题面单次小样，不能和 v2 25/27 构成同题 A/B，不能宣称模型提升。

**本轮实际花费：0 次 LLM API 调用、0 token 输入输出、¥0。**