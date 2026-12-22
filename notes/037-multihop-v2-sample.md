# 037 — MultiHop prompt v2 小样：引文 + claim/skeptic 复核（300 题）

日期：2026-12-20｜样本：out/mh_b2_v2_sample_qids.json（seed 20261220）
- early：从 B2-child 的 944 道 done 且 coverage<1 的题中随机抽 200；control：从 829 道 done 且 coverage==1 中随机抽 100。
- 初始证据、检索、bge-m3、reranker、max_rounds=2 全部与 B2-child 相同；只改「何时算 done」的 prompt + 校验：
  1) GAP_SYSTEM_V2：covered=true 必须给 evidence[n] + quotes[]（原文连续片段），代码做 substring 校验，不通过 → covered=false；
  2) done 后先作答（ANSWER_SYSTEM），再 CLAIM 复核（claims 必须有支持引文 + 是否回答问题的各个部分）；
  3) claim 通过后 SKEPTIC 复核（假设证据不够，找缺少的事实）；任一不通过可给一条新 query，继续检索（同样 max_rounds=2）。
- 脚本：src/mh_agent_loop_v2.py；结果：out/mh_b2_v2_sample.jsonl、out/mh_b2_v2_sample_summary.json

## 结果（同一 baseline = mh_b2_child_full.jsonl 中这 300 条）
| | baseline | v2 | Δ |
|---|---:|---:|---:|
| overall coverage | .6489 | .6811 | +.0322 |
| overall all_gold | .3333 | .3867 | +.0534 |
| early coverage (200) | .4733 | .5392 | +.0659 |
| early all_gold | 0 | .1100 | +.1100 |
| control coverage (100) | 1.0000 | .9650 | −.0350 |
| control all_gold | 1.0000 | .9400 | −.0600 |

- 逐题：44 better / 18 worse / 238 same（early 44/12；control 0/6）。control 掉的 6 题：q0071 q0323 q0476 q0770 q1063 q1591。
- stop_reason: done_verified 213, max_rounds 71, no_new_evidence 10, gap_parse_error 3, no_query 2, repeat_query 1。
- done_verified 213 题里 125 题 coverage<1（平均 .698）；未 verified 的 87 题平均 coverage .639。
- quote_stats：n_parts 1944，n_covered_true 1397，n_quote_valid 1395，n_demoted 2（仅 2 题各 1 条）→ 引文几乎都能 substring 匹配，但没让 done 变准。
- claim 触达 220 题，claim_ok 失败 6 题；skeptic 触达 216 题，skeptic_ok 失败 7 题。
- avg calls：gap 2.07，answer 1.05，claim .76，skeptic .74；总调用 1387 vs baseline 796 = 1.74×。
- usage：gap 1,296,226 / 120,374；ans 669,538 / 12,260；claim 500,023 / 31,225；skep 453,990 / 3,510。
  in 2,919,777 + out 167,369 = 3,087,146 tokens；按 ¥2/M input、¥8/M output 粗估 ¥7.18（缓存命中另计）。比 baseline（1,583,747 tokens）约 1.95×。

## 验收判定（均未达）
| 事先定 | 结果 | 判定 |
|---|---|---|
| early Coverage ≥.60 | .5392 | ✗（+.066但未到） |
| early AllGold ≥.20 | .11 | ✗ |
| control lost=0 | 6 题掉分 | ✗ |
| 额外调用 ≤1.5× | 1.74× | ✗ |

## 解读
- 方向对：整体 +3.2pp coverage、+5.3pp allgold；44 题改善、18 题变差。
- 三个没打中的地方：①早停组终点仍只有 .5392（更严的检验让 213 题「verified done」里仍有 125 题 coverage<1）——LLM 的「引文」能对齐原文却没对应上 gold 的 fact；②改 prompt 换了 query 路径，control 6 题因此丢掉原本命中的证据（evidence 只增不减 → 不是删证据，是走了不同的 query）；③调用 1.74× 超了 1.5× 的约定。
- quote guard 的数字：1397 个 covered 里有 1395 条 quote 真能在证据里找到（只有 2 条被降级）→ 「能抄原文」不等于「真的覆盖了缺失事实」。
