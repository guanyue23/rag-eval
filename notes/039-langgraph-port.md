# 039 · MultiHop-RAG v2 → LangGraph

日期：2026-12-20 晚。本轮只写代码 + mock 单测，**没有调用 LLM API，没有产生新实验数字，花费 ¥0**。

## 结论
- 把 `src/mh_agent_loop_v2.py` 的手写 `for rnd in range(max_rounds+1)` 控制流移植到 langgraph 1.2.25 的 `StateGraph`。
- prompt / JSON 校验器 / search 配置 / max_rounds=2 / coverage 计算 / summary 都原样复用，唯一变化是控制流由 LangGraph 的条件边调度。
- 尚未真实跑：不能承诺指标不变，只能说 mock 单测验证了分支行为与 record schema；预计同 300 题指标应在噪声内持平。

## 文件
- `src/mh_agent_loop_v2_langgraph.py` — 新 LangGraph 版。共用 v2 的 GAP_SYSTEM_V2 / CLAIM_SYSTEM / SKEPTIC_SYSTEM / validate_gap / verify_claim / _summ，共用 mh_agent_loop 的 ANSWER_SYSTEM 等。
- `tools/test_mh_agent_loop_v2_langgraph_mock.py` — 10 个纯 mock 单测（ScriptedAsk / ScriptedSearch，无网络、无 API），从 staging 和落盘后各跑一遍：10/10 PASS。
- `requirements.txt` — 追加 `langgraph==1.2.25`（BOM 已修成无 BOM UTF-8）。

## 图结构（每个问题一张状态，编译一次并发 invoke）
- `MHState(TypedDict, total=False)`：qid / question / question_type / gold_answer / facts / initial_coverage / n_evidence_initial / ev / usage / n_gap / n_ans / n_claim / n_skep / qstats / queries / trace / stop_reason / answer_text / pending_query / gate_from_gap / next_step / record。
- 节点：`gap_check → answer → claim_check → skeptic_check → query_gate → search → gap_check`，另有 `finalize → END`；START→gap_check。
- gap_check：GAP_SYSTEM_V2 → validate_gap；写 trace 同一组键（round,n_ev,done,raw_done,missing[:4],query,n_parts,n_covered,n_demoted,n_quote_valid）；done→answer；否则→query_gate。
- answer：ANSWER_SYSTEM；异常→answer_error→finalize；成功→claim_check。
- claim_check：CLAIM_SYSTEM → verify_claim；写 trace claim_ok/claim_n/claim_missing[:3]/claim_query；all_ok→skeptic_check；否则 q_next=cv['query'] or join(missing)[:300]→query_gate。
- skeptic_check：SKEPTIC_SYSTEM；sufficient→done_verified→finalize；否则 q_next→query_gate。
- query_gate：空→no_query 或 verify_no_query；重复→repeat_query；len(queries)>=max_rounds→max_rounds；否则→search。
- search：queries.append(q_next) → search(q_next,5) → 去重追加 ev（round=len(queries)）→ trace[-1]['added']；added 为空→no_new_evidence；否则→gap_check。
- finalize：final_cov=coverage(ev,facts)；stop != done_verified 再补一次 answer；record 字段与 v2 的 23 个键完全同序同名（已用实际 out/mh_b2_v2_sample.jsonl 第一行做 key 对比）。
- `build_graph(ask, search, text_by_id, sections, max_rounds=2)` 可注入纯函数；`make_initial_state(q, top_ids, text_by_id, sections)` 与 v2 的初始化等价。
- CLI 与 v2 相同，另加 `--limit`（默认 0=全部 300，仅取 ans_qs 前 N 用于 smoke）；默认输出改为 out/mh_b2_v2_langgraph_sample.jsonl 与 out/mh_b2_v2_langgraph_sample_summary.json，不改 v2 的 out 文件。

## 10 个 mock 单测（全过）
test_done_verified_first_round, test_gap_search_then_done, test_no_query_then_final_answer, test_gap_parse_error_then_final_answer, test_claim_fail_then_search_then_verified, test_no_new_evidence, test_repeat_query, test_max_rounds_zero, test_skeptic_fail_starts_new_round, test_record_keys_match_v2_record。

## 运行环境
- 主环境 `D:/anaconda/envs/minimind/python.exe` 有 torch/jieba/numpy，但没有 langgraph；项目 `.venv` 有 langgraph 1.2.25/langchain-core 1.7.7，但没有 torch/jieba。
- 新模块顶部把 `ROOT/.venv/Lib/site-packages` **append** 到 sys.path，所以用 minimind python 直接运行即可 import langgraph；已验证落盘后 ROOT 正确、从主环境 import 成功。
- 下一轮若要跑（须用户先明确批准；本轮未跑）：`& 'D:/anaconda/envs/minimind/python.exe' src/mh_agent_loop_v2_langgraph.py`（默认 300 题）；smoke 可加 `--limit 5`。

## 待批实跑（仅为提案）
- 同 300 题 sample、同 max_rounds=2、同 workers=8/model=deepseek-chat；预计与 v2 同量级：~1387 次调用、3.09M tokens、~¥7.18、约 130 秒（以实际 usage 为准）。
- 验收：300/300 完成无未处理异常；record 字段 schema 与 v2 一致；coverage/allGold/stop_reason/调用数与 v2 基线（.6811/.3867）持平不降（预期噪声内），并记录实际 usage/耗时。