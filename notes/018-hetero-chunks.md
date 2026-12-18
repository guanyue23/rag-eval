> 后续：清洗见 019-hetero-clean.md（6849 → 6719 块，索引已重建）。

# 018 异构语料：统一 schema 与切块

日期：2026-12-18。状态：切块 + 向量索引已完成，评测题未写。

## 做了什么
- 三堆异构数据：`data/hetero/api_docs`（23 篇官方 Markdown，PEFT 12 + vLLM 11）、`data/hetero/faq/faq_pairs.jsonl`（150 条 Stack Overflow 问答）、`data/hetero/reports/`（7 篇 arXiv HTML）。
- 新脚本 `src/hetero_chunk.py`，统一输出 `out/hetero_chunks.jsonl`（6849 块，180 篇文档）与 `out/hetero_stats.json`。旧的 698 块书数据、旧评测集未动。
- 索引：`out/hetero_embeddings.npy`（6849×512，float32，L2 归一化）、`out/hetero_chunk_ids.json`，用 bge-small-zh-v1.5（与书一致）。

## 为什么另写脚本，不直接用 chunk.py
- chunk.py 靠 `partition_md` 认 `# / ##` 章节标题，吃的是书那种 `第N章 / N.M` 编号结构；API 文档是 MDX 带 code fence/表格，FAQ 是 JSONL（每条一问一答），报告是 arXiv HTML。三者的切块规则不一样，所以分别写。
- 共同约束：≤360 字（<512 token）、`MAX_CHARS=360 / NEW_AFTER=280 / OVERLAP=50`；代码块、表格整块不拆；块的 text 前面拼 `section_path` 作为上下文；满足 360 才硬切（在换行处）。

## 统计（实测）
| 类型 | 文档 | 块 | min | avg | max | 含代码 | 含表 |
|---|---:|---:|---:|---:|---:|---:|---:|
| api | 23 | 1486 | 29 | 272.0 | 360 | 314 | - |
| faq | 150 | 2010 | 46 | 290.9 | 360 | 595 | - |
| report | 7 | 3353 | 55 | 323.9 | 360 | 0 | 615 |
| 合计 | 180 | 6849 | | | | | |

各 report 块数：llama2 1445、lora 414、qlora 406、vllm 363、llama 353、flashattention 293、mistral 79。

## 统一 schema
```
id, doc_id, doc_type(api|faq|report), title, section, text, source, char_count, chunk_index, metadata
```
`metadata`：api 有 library/rel_path；faq 有 tags/link/source/question_score/answer_score/accepted；report 有 arxiv_id/url。

## 已知的脏块（先记录，不急着改）
- 极小噪声：`api_vllm_design_paged_attention_0086` = 'Paged Attention > LV\n??? code'（29 字）；`api_peft_developer_guides_model_merging_0010` = '<Tip warning={true}>'（49 字）；`api_peft_package_reference_peft_model_0002` = '[[autodoc]] PeftModel'。
- FAQ：2010 块里只有 151 块带 'A: '（A: 只在每个回答的第一块），所有块都有 'Q: '；不是丢答案，是切块把 A: 标记留在了首块。
- 空 text 0；重复 text 未统计。

## 下一步
1. 写异构评测题（api / faq / report 三类，各 8–10 道）+ gold（优先用 chunk id 或 doc_id+section）
2. 用这套 6849 块的索引跑 纯向量 / BM25 / 混合 基线，和书（698 块）的结果分开报告
3. 再写 notes 与 README，最后 git add/commit