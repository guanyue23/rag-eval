# 019 异构语料清洗：6849 → 6719 块

日期：2026-12-18。状态：清洗完成，索引已重建（异构数据仍未写评测题）。

## 一句话
对 `out/hetero_chunks.jsonl`（6849 块）做规则清洗 → 留 6719 块（删 130，改 615），重建 `out/hetero_embeddings.npy`（6719×512）与 `out/hetero_chunk_ids.json`。

## 做了什么（src/hetero_clean.py）
输入 `out/hetero_chunks.jsonl`，第一次运行时先把原始 6849 块备份成 `out/hetero_chunks_raw.jsonl`，然后按下面的顺序处理每一块（**只动正文，不碰 id / doc_id / section 等字段**）：

| # | 规则 | 删/改 | 例子 |
|---|---|---:|---|
| 1 | 正文含 `[[autodoc]]` → 整块删 | 34 | `api_peft_package_reference_peft_model_0002` = '[[autodoc]] PeftModel' |
| 2 | 删 MDX / MkDocs 残行：`??? ...`、整行的 `<hfoption ...>` / `<Tip ...>` | 改 42 块 | `api_vllm_design_paged_attention_0086` = 'Paged Attention > LV\n??? code' |
| 3 | 只在代码围栏之外，剥 HTML 白名单标签（div/p/span/a/img/table/code…），并 `html.unescape` | 含在 615 个 modified 里 | PEFT index / quicktour 的整段 `<div …>` |
| 4 | 清洗后正文 <15 字 → 整块删 | 37 | 只剩标签/标点的残渣 |
| 5 | 清洗后含半截 HTML 属性（`href=` / `class=` / `width=` / `src=` 等）→ 整块删 | 8 | `api_peft_quicktour_0005` = '…adapter_installation.png" width="100%"></div>'（切块切在标签中间，regex 修不了） |
| 6 | 清洗后正文重复 → 只留第一条 | 51 | `faq_f0109_*` 与 `faq_f0124_*` 同一题重复 |

**保护代码**：先按 `^```…^```$`（MULTILINE）找出代码围栏，围栏里原样保留（不清标签、不改空白）；只在围栏之外做 2–3 步。
**只剥白名单标签**：不用万能 `<…>` 正则 —— 实测会把 `<model-path>`、`<user_input>`、`<num_warps>` 这类占位符当标签删掉（v10 一次误伤 659 块）。白名单之外的 `<...>` 原样保留。
**重算**：每条 `char_count = len(text)`；按类型的统计写到 `out/hetero_clean_stats.json`。

## 清洗前后（实测）
| 类型 | 文档 | 块 | min | avg | max | 含代码 |
|---|---:|---:|---:|---:|---:|---:|
| api | 23 | 1486 → **1426** | 46 | 276.3 | 360 | 314 |
| faq | 150 → **148** | 2010 → **1943** | 65 | 292.2 | 360 | 578 |
| report | 7 | 3353 → **3350** | 55 | 324.1 | 360 | 0 |
| 合计 | 180 → 178 | 6849 → **6719** | 46 | | 360 | |

- 删除：`autodoc 34` + `too_short 37` + `duplicate 51` + `html_fragment 8` = **130**；`modified 615`。
- `over_420 = 0` 不变。
- 校验（重算后）：`autodoc 0`、`??? code 0`、`<Tip 0`、`<div 0`、`href= 0`；`char_count==len(text)` 6719/6719；`hetero_embeddings.npy` shape 6719×512 float32，每行 L2 范数 1.0；`hetero_chunk_ids.json` 6719 个，与 chunks 的 id 顺序完全一致。

## 残留（没删，留着）
- 最短的 3 块：`api_peft_package_reference_lora_0010`(46，'LoRA / This approach has a number of advantages:')、`api_vllm_features_quantization_online_0006`(50)、`report_2310_06825_0045`(55，表头 '| Chatbot Arena | | ELO Rating |') —— 是正文/表头，不是噪声，保留。
- 还有少量是切块切在 HTML 中间但没命中第 5 条属性的残片（如 quicktour 的 't use-cases on top of one model.'）；数量很少，不追了。
- FAQ 的 `A:` 只在回答的第一块（151/1943），不是丢答案。

## 文件
- `src/hetero_clean.py`（新增，本次清洗）
- `out/hetero_chunks.jsonl`（清洗后 6719） / `out/hetero_chunks_raw.jsonl`（原始 6849 备份）
- `out/hetero_clean_stats.json`（前后 + 删除原因） / `out/hetero_stats.json`（已更新为清洗后）
- `out/hetero_embeddings.npy`（6719×512） / `out/hetero_chunk_ids.json`

## 复现
```
cd D:\daima\python project\rag-eval
D:\anaconda\envs\minimind\python.exe src/hetero_clean.py
# 再用 embed.build(Path('out/hetero_chunks.jsonl'), Path('out/hetero_embeddings.npy'), Path('out/hetero_chunk_ids.json')) 重建索引
# 注意：重复跑清洗要把 hetero_chunks_raw.jsonl 先复制回 hetero_chunks.jsonl
```

## 下一步
1. 写异构评测题（api / faq / report 三类）+ gold
2. 在这个 6719 块索引上跑 纯向量 / BM25 / 混合 / 精排 基线，与书 90 题分开报
3. README 补一节 + git commit