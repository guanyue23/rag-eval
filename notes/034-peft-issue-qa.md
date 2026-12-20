# 034 PEFT GitHub issue 真实问题回流（试水，2026-12-20 早）

## 动机
自造 135 题一直被质疑「题是自己出的，不像真实用户」。这次从已有语料对应的官方仓库 huggingface/peft 的 **closed issue** 回流：真实问题 → 维护者答案 → 对到现有文档 gold_chunks。

## 漏斗（2026-12-20 09:00）
| 步骤 | 数量 |
|---|---:|
| GitHub search 候选（how to / how can / how do / question label 等 union） | 63 |
| 拉到评论数组的线程（含 0 评论空数组） | 29（有真人回复 25） |
| 判定「有用答案 + 能对到文档」的好候选 | 11 |
| 写成题、有 gold_chunks | **8**（eval/questions_issues_peft_trial.jsonl，qid gi01–gi08） |

好候选：1142,1500,1545,1673,1750,2508,2601,2615,2188,2647,1749。
有答复但文档里查不到相关词（没入集）：1142（enable_input_require_grads 0 命中）、1673（lora_dropout in eval）、2508（get_peft_model_state_dict 0 命中）、2615（exclude_modules 0 命中）。
不可用：2216（维护者说看不懂问题）、1903（多卡并行，答的是要用 accelerate，未落到文档）、1712（whisper initial_prompt，维护者说不熟）、711（prompt tuning 位置，无文档）、773（custom loss，回复是 PEFT 不管 loss）。缺评论/抓取失败：184,1280,1693,1940,3800,4096；2181、1528 是 []。

## 试水集 8 题
| qid | issue | 题型 | 要点 | gold_chunks |
|---|---:|---|---|---|
| gi01 | 1500 | conditional | p-tuning 的 Llama2-7B checkpoint 推理时怎么加载 | api_peft_quicktour_0050, 0051 |
| gi02 | 1545 | conditional | LoRA 微调 MoE 怎么指定要训练的层；专家不是 nn.Linear 怎么办 | api_peft_package_reference_lora_0037, 0131 |
| gi03 | 1750 | semantic | Gemma 的 embed_tokens / lm_head 共享权重，想 LoRA 又保持 tying | api_peft_package_reference_lora_0150, 0151, 0165, 0137 |
| gi04 | 2601 | term | 每层 adapter 形状不同：按层设 rank/alpha 的字典参数叫什么 | api_peft_package_reference_lora_0105, 0106 |
| gi05 | 636 | conditional | LoRA 后保存 merged 完整模型，PEFT 提供什么做法 | api_peft_package_reference_lora_0203, 0204, 0207 |
| gi06 | 2647 | conditional | LoRA + 部分层全量微调，怎样让这些层随 adapter 保存并能一起 merge | api_peft_package_reference_lora_0018, 0019, 0204, 0207 |
| gi07 | 2188 | conditional | 模型加载后才想改 modules_to_save 还来得及吗；在哪一步改 | api_peft_guides_peft_model_config_0029, 0008, api_peft_quicktour_0040 |
| gi08 | 1749 | conditional | HQQ 量化模型的 LoRA：transformers 加载时传什么量化配置 | api_peft_developer_guides_quantization_0062–0068（HQQ 整节 7 块） |

每条带 reference、source_issue、source_url、note。

## 结果（n=8）
| 配置 | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Coverage@5 | AllGold@5 |
|---|---:|---:|---:|---:|---:|---:|
| 纯向量（bge-small） | .125 | .125 | .25 | .1562 | .0938 | 0 |
| 纯 BM25 | .125 | .625 | .75 | .3583 | .3289 | 0 |
| 混合 RRF（bge-small） | .25 | .375 | .625 | .3625 | .2515 | 0 |
| bge-m3 + BM25 + bge-reranker-base 20→5 | .25 | .375 | .75 | .4062 | .3140 | 0 |

逐题（精排后）：gi07 第1、gi08 第1、gi06 第2、gi01/gi02/gi03 第4，gi04/gi05 miss。
（未加精选前 n=5：vector .2/.2/.4/.25/.15；bm25 0/.4/.6/.2067/.2167；hybrid .2/.4/.4/.3/.2；rerank 0/0/.6/.15/.25）

**n=8，一题 12.5pp；只验证链路。不能与 135 的 .5926/.8296/.6841 横比**（样本、出题人、gold 都不同）。8 题里 6 题 conditional → 子集不均衡，不支持任何「真实题更难」的结论。

## 复现
```
& "D:/anaconda/envs/minimind/python.exe" src/eval_hetero.py --questions eval/questions_issues_peft_trial.jsonl --out out/eval_issues_peft_trial.json
& "D:/anaconda/envs/minimind/python.exe" src/eval_issues_peft_rerank.py
```
- src/eval_hetero.py 的 meta.corpus 原先写死 "hetero 6719 chunks" → 改为 len(chunk_ids)（6288）。
- src/eval_issues_peft_rerank.py（新）：HeteroAgentTools.search_kb（bge-m3 + BM25 + reranker + 父节展开）算 Hit。

## 边界/下一步
- 这 8 条是把 issue 原文改写成中文提问，gold 是按答复中的文档链接/术语手工对到 chunk 的，**不是官方 gold**。
- 配额：GitHub core 60/h（09:00 剩 53/h？reset 1797703667 到 10:07）；多数剩余候选的网络请求 30s 超时，没拿到。
- 下一步：若要扩到 30 题，需继续筛选（要人工看答复）；要写进简历还要谨慎（n=8 试水不作主要结论）。
