# 041 · B2-parent 分层抽检 300 题：结果、usage 与费用（2026-12-20）

> 用户 m01358「按每种100题跑一遍」明确批准：只跑 B2-parent，每类型 100 题，共 300 题；不跑 baseline answer，不扩量。此文件记录这一批唯一运行的实际输出。

## 1. 做了什么
- 配置：`--init parent --max-rounds 2 --model deepseek-chat --workers 8`。B2-parent = B1 父节初始证据（top5 child 去重→parent union）+ gap 驱动多轮；口径同旧全量。
- 抽样：`tools/make_mh_b2_strat100_sample.py`，seed=20261220；每类型在 sorted qid 池用 `random.Random(seed).sample(pool, 100)`，最后 qids 排序。三类型各 100（inference_query / comparison_query / temporal_query）；qids_sha256 `f8013aece1a6b5202fb820c991cf4aaf34d996360ed40a0bc27174dbdee5efe2`。
- 命令：
```powershell
$env:PYTHONIOENCODING="utf-8"
$env:PYTHONDONTWRITEBYTECODE="1"
& "D:\anaconda\envs\minimind\python.exe" src\mh_agent_loop.py --qids-file out\mh_b2_strat100_qids.json --init parent --max-rounds 2 --model deepseek-chat --workers 8 --out out\mh_b2_parent_strat100.jsonl --summary out\mh_b2_parent_strat100_summary.json
```
- 任务 exit code 0，墙钟 `elapsed_sec=177.9`；log 里程碑 done100 46.2s / done200 93.6s / done300 145.1s。300/300 条记录，无 `__ERROR__`、无 gap_parse_error。
- 为了这次可复验，`src/mh_agent_loop.py` 新增 `--qids-file`（只保留给定 qid，顺序按原题序）和 `--plan-only`（不加载模型、不调 API，只打印规模）；默认行为不变。新增 `tools/make_mh_b2_strat100_sample.py` 与 `tools/eval_mh_accuracy.py`。没有重跑或修改旧全量。

## 2. 实际 usage 与粗估费用（先看数字）

| 阶段 | input tokens | output tokens | 粗估费用 (¥) | 占总费用 |
|---|---:|---:|---:|---:|
| gap-check | 1,669,579 | 69,097 | 3.8919 | 65.8% |
| final answer | 968,880 | 11,227 | 2.0276 | 34.2% |
| **合计** | **2,638,459** | **80,324** | **5.91951** | **100%** |

- 总 tokens = 2,718,783。粗估价沿用全量的假设：输入 ¥2 / 百万 token、输出 ¥8 / 百万 token → input ¥5.276918 + output ¥0.642592 = **¥5.92**（¥5.91951）。这是按记录 usage 的粗估，不是发票；未计缓存折扣，实际账单可更低。
- 批准预算 ¥6.04；少 ¥0.12049（−2.0%）。相对事前的 2.69M input / 82.8K output 估，实际少 51,541 input / 2,476 output。
- 没有调用 baseline answer、没有额外模型、没有重试扩量；因此没有另花此前提到的 ¥9.95 baseline 费用。这一批只用了已批准的 300 题额度。

## 3. 结果（首报数字）

| 类型 | n | Coverage 初→终 | AllGold 初→终 | strict accuracy | relaxed accuracy |
|---|---:|---:|---:|---:|---:|
| inference_query | 100 | .4983 → .6958 | .16 → .33 | .97 | .99 |
| comparison_query | 100 | .6600 → .8233 | .39 → .64 | .52 | .80 |
| temporal_query | 100 | .4983 → .6783 | .26 → .41 | .61 | .75 |
| **overall** | **300** | **.5522 → .7325** | **.2700 → .4600** | **.7000** | **.8467** |

- 总 Coverage +18.03pp，AllGold +19.00pp；125 题变好 / 0 题变差（按类型 gained：inference 48、comparison 34、temporal 43）。
- strict accuracy 命中 210/300；relaxed 254/300。`answer_has_error_marker=0`，`answer_insufficient=17`。
- 平均 gap calls 1.79、平均查询 0.86、平均最终 evidence 7.02 块；平均 latency 3,798.2 ms。
- 停止原因：done 239 / max_rounds 35 / no_new_evidence 21 / repeat_query 5；无 gap_parse_error。合计 gap calls 537、queries 258、最终 evidence 2105 块。

**分类型 usage / 费用**

| 类型 | input tokens | output tokens | avg input/题 | avg output/题 | 粗估 ¥ |
|---|---:|---:|---:|---:|---:|
| inference_query | 991,465 | 25,859 | 9,914.6 | 258.6 | 2.1898 |
| comparison_query | 810,547 | 24,118 | 8,105.5 | 241.2 | 1.8140 |
| temporal_query | 836,447 | 30,347 | 8,364.5 | 303.5 | 1.9157 |
| **合计** | **2,638,459** | **80,324** | **8,794.9** | **267.7** | **5.9195** |

## 4. 和旧全量 n=2255 的参考对照（不同题，仅看同量级）

| 指标 | 旧全量 B2-parent n=2255 | 本次分层抽检 n=300 | 差 |
|---|---:|---:|---:|
| final Coverage | .7272 | .7325 | +0.53pp |
| final AllGold | .4590 | .4600 | +0.10pp |
| strict accuracy | .7055 | .7000 | −0.55pp |
| relaxed accuracy | .8563 | .8467 | −0.96pp |

- 读法：300 题复验结果与旧全量同量级；这是分层抽检，**不是相同 300 题的前后 A/B**，本轮也没有 baseline_answer 字段，因此不能从这批数据报“较基线提升 +x pp”或做显著性结论，也不能把 .7325 当作全量精确值。
- accuracy 口径：strict = 从 `The answer to the question is "..."` 取答案（无 match 用全文），转小写按空白分词，prediction 词集合与 gold 词集合交集非空即 hit；relaxed = 去标点、压空白后再取词集合交集。它只是词重叠代理，不是语义 judge，且 stopword 等会放宽，不能叫真实正确率。公式和复算见 `tools/eval_mh_accuracy.py`；旧全量复算 `out/mh_b2_full_accuracy_check.json`（.5663→.7055 strict，.6780→.8563 relaxed，完全复现）。
- 自检：300 条 qid 集合与 qids 文件一致、三类型各 100、全部 `init_mode=parent`、无 `baseline_answer` 字段、答案非空。

## 5. 产物
- `out/mh_b2_parent_strat100.jsonl`（300 条）、`out/mh_b2_parent_strat100_summary.json`、`out/mh_b2_parent_strat100_accuracy.json`（含 usage 与 by_type）。
- `out/mh_b2_strat100_qids.json`、`out/mh_b2_strat100_manifest.json`、`out/mh_b2_parent_strat100.log`。
- README §23。旧全量文件没有改。

## 6. 结论与边界
- 结论：B2-parent 在每类型 100 的分层抽检上复现了旧全量的同量级指标（Cov .7325 / AllGold .46 / strict .70 / relaxed .8467），300/300 正常完成，费用低于事前批准预算。
- 下一步未定；任何相邻块补全、LangGraph 同题对照、全量复验都属于新实验，必须先申报规模/tokens/预算/耗时/验收并等用户批准。本次没有这些运行。
