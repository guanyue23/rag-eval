# 042 · D1：v2 最终证据邻块补全，只重答 300 题（2026-12-20）

> 用户 m01820「做D1」批准的唯一次运行：v2 300 题的成绩不变，只把最终 evidence 按同文档 chunk_index±1 补全，再用同样的 ANSWER prompt 重答一次。没有新增检索、没有扩量、没有改 prompt、没有跑 D2 或 LangGraph 对照。

## 1. 做了什么
- 输入：`out/mh_b2_v2_sample.jsonl` 300 条 + `out/mh_b2_v2_sample_replay_evidence.jsonl`（v2 trace 的 queries 重放后的最终 evidence，300/300 与记录一致）+ `out/mh_chunks.jsonl`。D1 复用 v2 的 `evidence_v2`，不重新生成查询或检索。
- 展开规则：对 v2 最终 evidence 的每个块，补同 doc_id 中 `chunk_index` 恰好 ±1 的块；只对原 evidence 快照展开（不递归），去重后按文档内 chunk_index 排序。`base=list(out)` 快照是关键——曾因边遍历边 append 变成递归扩到整篇文档（虚高 .8778 / 60.8 块），修正后与离线 oracle 精确一致。
- 重答 prompt 原样取 `src/mh_agent_loop.py` 的 `ANSWER_SYSTEM` / `ANSWER_USER` / `ANSWER_MAX_TOKENS=120`，temperature 0.0。model=`deepseek-flash`，**thinking 显式 disabled**（`extra_body={"thinking":{"type":"disabled"}}`）；不关思考默认 high，会与 v2 的非思考答案不可比且多出 reasoning tokens。
- 新脚本：`tools/run_mh_d1_adjacent_answer.py`；新数据 `out/mh_b2_v2_sample_replay_evidence.jsonl` 从工作区 `_v2_analysis/replay_evidence.jsonl` 复制。CLI：`--plan-only`、`--resume`、`--workers 8`、`--batch-size 24`、`--max-cost-cny 2.0`、`--limit N`。
- 成本守卫：按实际 usage 累计；`cache_miss*1 + ans_out*4` 的 idle 全未命中上界达到 `--max-cost-cny=2.0` 就 stop。开始只有 batch-only 的 bug，已修成累计。
- 执行：先 `--plan-only` 校验（不调 API）→ `--limit 3` 小样（q0016/q0029/q0042，2.0s）→ `--resume --workers 8` 跑剩余 297。300/300 ok、attempts 总计 300（无重试）、finish_reason 全 stop、errors 0、empty_answers 0。
- 时间：最后一条记录 mtime 2026-12-20 23:26:11 +08，全程周日晚空闲段。墙钟 = 小样 2.0s + 续跑 37.0s ≈ 39.0s；单次延迟合计 217,985 ms，均 726.6 ms。

## 2. 实际 usage 与费用（先看数字）

| 项 | 数值 |
|---|---:|
| answer calls / ok | 300 / 300 |
| input tokens | 1,395,555 |
| — cache_hit_in | 560,768（40.18%） |
| — cache_miss_in | 834,787 |
| output tokens | 12,125 |
| —— reasoning_out | 0 |
| total tokens | 1,407,680 |
| idle 估算（hit .02 / miss 1 / out 4 元每百万） | **¥0.894502** |
| idle 全未命中上界（预算口径） | ¥1.444055 |
| 若按高峰价估算（.04 / 2 / 8） | ¥1.789005 |
| 批准预算 / 结论 | ¥2 → 低 ¥1.1055；低于事前约 ¥1.55 的估计 |

- 费用拆分：cache hit ¥0.01121536（1.25%）+ miss ¥0.834787（93.32%）+ output ¥0.0485（5.42%）= ¥0.89450236。
- 输入/输出均取 API 返回的 `usage`；cache 两字段 300 条都满足 hit+miss=prompt_tokens。价格按 2026-12-20 读到的官方价目页（周日晚空闲）。这是根据 usage 的估算，不是平台发票；未做跨时段卡点。
- 实际 output 只有 12,125 tokens；reasoning_out=0、has_reasoning_content 全 false，确认 thinking disabled 生效。平均每题 input 4,651.9 / output 40.4；input 中位 4,575、min 1,645、max 8,912。

## 3. 结果：coverage 与准确率代理

确定性 evidence 指标（对 300 条回放 evidence 的机械计算，与 oracle 完全一致）：

| 指标 | v2 最终证据 | D1 加邻块后 | 变化 |
|---|---:|---:|---:|
| Coverage@5 | .681111 | **.759722** | +.078611（+7.86pp） |
| AllGold@5 | 116/300 = .386667 | **147/300 = .490000** | +31 题（+10.33pp） |
| avg evidence | 8.827 | 19.993 | +11.167 块 |
| avg context chars | 7,988.6 | 17,973.9 | +9,985.3 |
| coverage 提高 / 不变 | — | 57 / 243 | 未降 0 题 |

- 分组：early n200 Coverage .5392→.6458、AllGold 22→50；control n100 .9650→.9875、AllGold 94→97。
- 分类型：comparison n104 .8077→.8862（AllGold 64→79）；inference n114 .6374→.6820（27→31）；temporal n82 .5813→.7073（25→37）。
- 这些是**加了证据之后的覆盖率**，由输入 evidence 直接决定，不是模型答题变强的证据；它说明补邻块能机械回收这些 gold fact。

准确率（word-overlap 代理，与 `tools/eval_mh_accuracy.py` 同一实现；不是语义 judge）：

| 口径 | v2 答案（旧 evidence） | D1 答案（邻块 evidence） | 差 |
|---|---:|---:|---:|
| strict accuracy | 217/300 = .7233 | 226/300 = .7533 | **+9 题 / +3.00pp** |
| relaxed accuracy | 270/300 = .9000 | 271/300 = .9033 | +1 题 / +0.33pp |

- strict 换得 16 题、丢 7 题（net +9）；relaxed 4 得 3 丢（net +1）。186/300 条答案文本与 v2 不同；gold 字符串出现在答案中 274→277。
- 分类型 strict / relaxed：comparison 104 .5000→.5481 / .8750→.8654（relaxed 反降 1 题）；inference 114 .9825→.9912 / .9912→1.0000；temporal 82 .6463→.6829 / .8049→.8171。
- 分组 strict：early 159/200→161/200，control 58/100→65/100；relaxed：early 182→183，control 88→88。训练集效应不在此（这是样本分组名，不是训练数据）。
- 2 条 INSUFFICIENT：q2049、q2281，v2 也是 INSUFFICIENT。strict 丢失包括 q1658 和 q1726；所以词重叠代理对格式、改写敏感，升幅很小。

## 4. 验收与诚实边界
- 达到事前批准的五项验收：300/300 无错、Coverage .7597（oracle）、AllGold .49、strict 与 relaxed 都没有下降（实际微升）、总费¥0.8945 在¥2 预算内；耗时约39s 低于30–60s目标的上界。
- **这不是 v3 循环或端到端方案已成功**：D1 是事后在 v2 的最终 evidence 上补块，再用固定答案策略重答；没有继续跑 gap-check，也没有重做查询/检索。真正把邻块展开放进多轮循环（D2）需另批。
- **模型别名混杂**：v2 的答案由 `deepseek-chat` alias 生成，D1 明确用 `deepseek-flash`（thinking disabled）。即使服务器可能路由到同代模型，也没有官方确认，所以 accuracy 的差异混有模型 aliases 和 evidence 变化，不能归因于邻块单一变量。Coverage 是确定性 evidence 指标，不受 model alias影响。
- accuracy 是词重叠代理、非语义 judge，不是人工正确率；严格说验收里的 accuracy 不降只对这个代理口径成立。
- 没有做其他运行（D2、LangGraph同题对比、全量、baseline answer、重试）。总计未超批准范围；本轮花费就是上表 ¥0.894502（估算，不是发票）。

## 5. 文件
- 新脚本 `tools/run_mh_d1_adjacent_answer.py`。
- `out/mh_b2_d1_adjacent_answer.jsonl`（300 条）、`..._summary.json`、`out/mh_b2_d1_plan.json`、`out/mh_b2_d1_expanded_evidence.jsonl`、复用的 `out/mh_b2_v2_sample_replay_evidence.jsonl`。
- 供复核的原 `out/mh_b2_v2_sample.jsonl` 未改。README §24；记忆迁移 §4.13。
