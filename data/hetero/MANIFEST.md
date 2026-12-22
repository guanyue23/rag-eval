# 异构数据清单（data/hetero）

> 说明：本目录存放多源异构语料，来源与许可如下；文件内不含日期字段。

## 1. api_docs/ 技术文档（PEFT / vLLM 官方文档，Markdown）

- 来源：GitHub `huggingface/peft`（docs/source）与 `vllm-project/vllm`（docs/），Apache-2.0。
- 获取方式：经镜像逐文件下载原文，保留原始相对路径。
- 文件：PEFT 12 份 + vLLM 11 份 = 23 份。

| 集合 | 文件 |
|---|---|
| peft | developer_guides/custom_models.md 15461B |
| peft | developer_guides/model_merging.md 9543B |
| peft | developer_guides/quantization.md 20889B |
| peft | guides/peft_model_config.md 7997B |
| peft | index.md 3191B |
| peft | methods/overview.md 7362B |
| peft | package_reference/auto_class.md 1688B |
| peft | package_reference/config.md 905B |
| peft | package_reference/lora.md 76258B |
| peft | package_reference/peft_model.md 1886B |
| peft | package_reference/tuners.md 1300B |
| peft | quicktour.md 13774B |
| vllm | configuration/conserving_memory.md 8796B |
| vllm | design/attention_backends.md 10043B |
| vllm | design/paged_attention.md 21272B |
| vllm | design/prefix_caching.md 13916B |
| vllm | features/automatic_prefix_caching.md 10395B |
| vllm | features/lora.md 27113B |
| vllm | features/quantization/auto_awq.md 3282B |
| vllm | features/quantization/bnb.md 1868B |
| vllm | features/quantization/online.md 24274B |
| vllm | features/quantization/README.md 13362B |
| vllm | features/speculative_decoding/README.md 20509B |

## 2. faq/ 技术问答（StackOverflow）

- 来源：Stack Exchange API（site=stackoverflow），标签 pytorch / huggingface-transformers / peft / vllm / lora / quantization / large-language-model / fine-tuning。
- 许可：CC BY-SA 4.0（保留 link 溯源字段）。
- 规模：faq_pairs.jsonl 共 150 条；字段 id/title/question/answer/tags/link/source/question_score/answer_score/accepted。
- 筛选规则：answer_score >= 2，标题长度 >= 15，答案正文 >= 300 字符；每问取 accepted 或最高分回答。

## 3. reports/ 技术报告（arXiv HTML，7 份）

- 来源：arXiv HTML（https://arxiv.org/html/<id>），CC BY / arXiv 许可；抓取日期 2026-12-18。
- 处理：HTML → 类 Markdown（# 标题、| 表格、图注、公式取 math alttext）→ hetero_chunk.py。
- 文件（文件名前缀 = arXiv id）：
  - 2309.06180_vllm.html — PagedAttention / vLLM
  - 2106.09685_lora.html — LoRA
  - 2305.14314_qlora.html — QLoRA
  - 2205.14135_flashattention.html — FlashAttention
  - 2302.13971_llama.html — LLaMA
  - 2310.06825_mistral.html — Mistral 7B
  - 2307.09288_llama2.html — Llama 2
-
- 只用于检索评测，未做任何人工改写。
