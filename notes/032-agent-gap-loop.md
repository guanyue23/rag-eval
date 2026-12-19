# 032 缺口驱动多轮检索（gap-driven loop，2026-12-19 夜）

## 为什么做

lazy-expansion 的 gate 是「模型看 5 个子块 → 自己决定要不要展开更多」。实验证明这个 gate 判不准（见 031）。
换一个检查点：**不问「够不够」，只问「问题拆开后的每个要点，当前证据的原文有没有支持 [n]」**。
有 → 回答；没有 → 把缺的要点拼成检索 query，再走一次同一套 search_kb（bge-m3 dense + BM25 → RRF → rerank 20→5 → 展开父节），
新命中的父节按 (doc_id, section) 去重追加进同一份 EvidenceStore，再检查，直到 done / 没新证据 / 到最大轮数。

## 实现

- 脚本：`src/agent_gap_loop.py`（新），模型 deepseek-chat，temperature 0。
- 第 0 轮证据 = 单轮基线 top5 子块展开的父节（与 `out/eval_hetero_135_parent_child.json` 的 parent_sections/chunk_ids 完全一致；contexts 来自 `out/hetero_135_parent_dataset.jsonl`）。
- 缺口检查器 prompt：把问题拆成 1–4 个必须回答的要点；只有证据原文能直接支持才 covered=true 并填 [n]；
  证据没写、只是看起来相关、要靠常识补 → covered=false；把缺失要点合并成 ≤60 字的 query（用文档术语）；
  只输出 JSON：`{"parts":[{"ask","covered","evidence"}],"missing":[],"done":bool,"query":""}`。
  程序兜底：只要还有 covered=false，就强制 done=false。
- 每个缺失 query 调 `HeteroAgentTools.search_kb(query, top_k=5)`；新父节按 (doc_id,section) 去重；max_rounds=2；总字符预算 max_new_chars=40000（超了那条父节不加）。
- 最后一轮用与基线同一段 `generate.SYSTEM_PROMPT`（把 [1]–[5] / 1–5 的编号上限换成证据数 n），基于全部证据作答；引用用 `generate.parse_answer` 解析。
- 输出：`out/agent_gap_dev.jsonl`（81 行，每行含 trace/usage/initial_coverage/final_coverage/all_gold/queries）、`out/agent_gap_dev_summary.json`。
  旧的 `out/agent_lazy_dev*.jsonl` 等全部未动。
- 复现：`python src/agent_gap_loop.py`（dev 81 全量）；`python src/agent_gap_loop.py --qid ha11 --debug` 看逐轮 trace。

## 结果（dev 81，同一题集、同一基线）

| 指标 | 基线（单轮 top5 父节） | gap 驱动（max_rounds=2） | 变化 |
|---|---:|---:|---|
| expanded_coverage | .9321 | **.9706** | +3.85pp |
| all_gold_expanded | 74/81 = .9136 | **77/81 = .9506** | +3.70pp（+3 题） |
| 平均证据父节数 | 2.63 | 2.93 | +0.30 |
| 平均 gap 检查次数 | 0 | 1.16 | — |
| 平均检索 query 数 | 0 | .16（全量 13 条） | — |
| 平均 input tokens | 3,136 | **7,663**（gap 4,221 + answer 3,442） | 2.44× |
| 平均 output tokens | 75 | 170（gap 94 + answer 76） | 2.27× |
| 平均延迟 | 675ms | 1,440ms | 2.13× |

- n_changed=11（11 题拿到新证据）。其中 **3 题从 all_gold=false 变成 true**：ha11（0→1，2 个 query，找到 `rank_pattern` / `alpha_pattern` 的 "Fine grained control over ranks and alpha" 小节）、hf32（.5→1，1 个 query，找到 contiguous 的解释）、hr25（.5→1，1 个 query，找到训练时间/硬件）。
- 部分提升 2 题：ha41（0→.6207，1 query；只到部分 gold）、hr22（0→.5，1 query）。
- 没动 2 题：hr17（0→0）、hr32（.5→.5）——**缺口检查器第 0 轮就判 done（漏报）**。ha41 第 1 轮也判 done 但仍有 gold 没覆盖（18/29）。
- 白花的：11 题拿到新证据里，6 题 coverage 没有任何提升（ha13, ha16, ha18, ha37, hf04, hf42）；13 条 query 中只有 5 题带来了 coverage 提升（3 全恢复 + 2 部分）。
- 没有题丢掉原来已覆盖的 gold（lost=[]）；但这只是 gold coverage，**不是答案质量**。本轮还没重跑 RAGAS（下一步）。
- 1 题拒答（与基线一样的量级）；no_citation=0。

## 归因

- 有效的 3 题：缺口是「具体参数名」「一个词的做法」「一个数字/硬件」→ LLM 能把缺失点说清楚并写出带术语的 query，search_kb 找得到。
- 失败的 hr17/hr32：缺口检查器自己把没回答的要点判成 covered（**判分器不是 oracle**）。说明「让 LLM 自我检查覆盖」依然有 falsy，只是比上次的 gate 更细一点。
- 成本：多轮让 input 2.44×；这是用「检查-再检索」的 2 次调换来的。该 method 有收益但不免费。

## 边界 / 下一步

- 只跑了一遍，没有抽 2 次重复；覆盖判定按 gold chunk 与 evidence 的 chunk_id 交集（不是答案对错）。
- 下一步可做：对 81 题 gap 答案跑 RAGAS（faithfulness 等是否随证据变多而变）；或收紧缺口 prompt（加「必须逐一点名问题要求的限定」）。
- 结论：缺口驱动在 dev 上 +3 题全 recovery，代价 2.4× input；保留为实验分支，不设为默认。
