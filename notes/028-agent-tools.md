# 028 Agent v1 · step 2：检索工具层 agent_tools.py

2026-12-19。接 026（small-to-big）与 027（父节生成/RAGAS），在 7528f7e 冻结 baseline 之后的第一步代码。
**这一步只有工具，没有 Agent Loop、没有 LLM 调用。**

## 文件

- 新增 `src/agent_tools.py`（约 9.2 KB）：
  - `HeteroAgentTools(device="cuda", m3_dir=None)`：一次加载 6719 块、bge-m3 1024 维向量、BM25 索引、bge-reranker-base、bge-m3 查询编码器（max_seq_length=512）。
  - `search_kb(query, top_k=5)`：与单轮 baseline **完全同一条链** ——
    bge-m3 dense + BM25 → RRF(k=60) → 候选 → bge-reranker-base(20→5) → top5 子块
    → `parent_child.expand_to_parents` 按 (doc_id, section) 去重、按 chunk_index 排序 → **父节全文**。
    返回每条：`doc_id / section / chunk_ids / char_count / text / hit_chunk_ids`。
    `hit_chunk_ids` 是额外标注（哪几个命中子块拉开这个父节），不参与排序，也不截断全文。
  - `read_section(doc_id, section)`：按 (doc_id, section) 返回同一份父节全文；找不到返回 None。
  - `EvidenceStore`：证据编号表（[n] 从 1 起，同一个 (doc_id, section) 只占一个号；`format_context` 与 generate.format_context 同格式 `[n] （section）\n正文`）。
  - CLI：`--qid ha01` 单题自测；`--check-all` 用冻结的 query 向量（out/hetero_qvecs_bge-m3.npy）逐题对账。

## 为什么不是“只返回命中子块”

见 026 / docs/异构135-父子块评估.md：small-to-big 是「子块检索、父节上下文」。
检索命中后送进 LLM 的是展开后的父节全文 —— 只给命中子块会把同节其它块的 gold 丢掉，等于回到 600 字预览的老问题。
项目 docs/notes 里没有 Agent 工具返回粒度的现成规定，这条是按 small-to-big 的定义与章节材料（all-in-rag 第 3 章句子窗口）推的。

## 验收

    python src/agent_tools.py --qid ha01
    python src/agent_tools.py --check-all

- 加载：6719 chunks / 682 个父节；加载 22.6–37.2 s（两次实测）。
- ha01：3 个父节（LoRA > Initialization 71 块 17287 字 / FAQ 26 块 7053 字 / PEFT config 12 块 3190 字），
  `equal_baseline=True`；`read_section` 得到 17287 字，与 frozen parent_sections 一致；不存在的 key 返回 None。
- `--check-all`：**135/135** 与 `out/eval_hetero_135_parent_child.json` 的 `parent_sections` 逐项一致
  （doc_id、section、chunk_ids 顺序、chars 全同）→ 工具输出 = 冻结的 baseline 上下文。

## 边界

- 这一步不改检索、不改题、不改 prompt、不调用 DeepSeek；只是在 baseline 之外包了一层可调用的工具。
- 上下文代价沿用 026：一次 search 返回的父节平均 10,377 字、最大 57,238（hr32）；多步循环要先看 tokens。
- 下一步（未做）：Agent Loop —— 第一轮上下文必须与 A（单轮 top5 父节）完全一致，才允许进 search/read 循环，最多 4 步。
