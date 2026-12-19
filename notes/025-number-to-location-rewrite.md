# 025 · number 类 15 题改写为「定位题」（2026-12-19）

## 为什么改

旧异构 135 题的 15 道 number 全是**数值计算题**（算形状、查超参数、算 bit 数）；而教材 90 题的 number 里有一类是「6.1.2 讲了什么？」这种按编号/小节点位的题（d08 等）。异构的 number 与教材不同类，因此按用户决定（m08080）把它改回**定位题**。

## 改了什么

- 文件：`eval/questions_hetero_135.jsonl`（15 道 number）；旧版备份 `eval/questions_hetero_135.numeric_v1.jsonl`。
- 每题保留原 `question`/`gold_chunks` 在 `old_question` / `old_gold_chunks`，新增 `rewrite: "location"`；`type` 仍为 number（9 类×15 配比不变）。
- 新 gold = 目标小节**全部 chunk**（含子节）；rule: 同 `doc_id` 且 `section == 目标路径` 或 `section.startswith(目标路径 + " > ")`。
- 只有 ha41 有子节：`Quantization > LoraConfig` → 含 LoftQ/PiSSA/QLoRA-style 子节，共 29 块。其余 14 题无子节。
- gold 总数 195 → 332（15 道 number 从 19 → 156 块，平均 1.27 → 10.4）。因 gold 变大，**Coverage@5 / AllGold@5 新旧不可比**，只报 Hit@1/Hit@5/MRR。

## 15 道新题

| qid | 新题 | gold 块数 |
|---|---|---:|
| ha04 | vLLM 的 LoRA Adapters 文档里，Using Tips 下的「Configuring max_lora_rank」小节讲了什么？ | 3 |
| ha06 | vLLM 的 Paged Attention 文档里 Concepts 小节讲了什么？ | 14 |
| ha41 | PEFT 的 Quantization 文档里 LoraConfig 小节讲了什么？ | 29 |
| ha42 | PEFT 的 LoRA 文档里 Usage 小节讲了什么？ | 3 |
| ha43 | PEFT 的 LoRA 文档里「Memory efficient Layer Replication with LoRA」小节讲了什么？ | 8 |
| hf21 | StackOverflow 问题「Calculate the output size in convolution layer」讲了什么？ | 3 |
| hf22 | StackOverflow 问题「stack() vs cat() in PyTorch」讲了什么？ | 3 |
| hf23 | StackOverflow 问题「What's the difference between "hidden" and "output" in PyTorch LSTM?」讲了什么？ | 6 |
| hf24 | StackOverflow 问题「What is Adaptive Average Pooling and how does it work?」讲了什么？ | 4 |
| hf25 | StackOverflow 问题「Why do we "pack" the sequences in PyTorch?」讲了什么？ | 8 |
| hr01 | LoRA 论文的 4.2 节讲了什么？ | 13 |
| hr02 | QLoRA 论文的第 1 节 Introduction 讲了什么？ | 28 |
| hr05 | PagedAttention 论文的 Abstract 讲了什么？ | 6 |
| hr06 | Llama 2 论文的 A.2.1 节 Context Length 讲了什么？ | 13 |
| hr08 | Mistral 7B 论文的 2 节 Architectural details 讲了什么？ | 15 |

## 重跑结果（n=135，同 6719 块、同引擎）

### m3（主结果）+ hybrid RRF + bge-reranker-base

| 口径 | 改写前 Hit@1/Hit@5/MRR | 改写后 Hit@1/Hit@5/MRR |
|---|---|---|
| 全部 135 题 | .5704 / .8444 / .6785 | **.5926 / .8370 / .6878** |
| number 15 题 | .6667 / 1.0000 / .8167 | **.8667 / .9333 / .9000** |

### bge-small-zh-v1.5 + hybrid RRF + bge-reranker-base

| 口径 | 改写前 | 改写后 |
|---|---|---|
| 全部 135 题 | .4963 / .7037 / .5860 | **.5259 / .7111 / .6064** |
| number 15 题 | .6667 / .9333 / .7833 | **.9333 / 1.0000 / .9667** |

### 其他配置（全部 135 题，Hit@1/Hit@5/MRR）

| 配置 | 改写前 | 改写后 |
|---|---|---|
| m3 纯向量 | .5037/.7778/.5968 | .5037/.7630/.5912 |
| m3 hybrid | .4222/.7481/.5464 | .4370/.7481/.5569 |
| bge-small 纯向量 | .2815/.4815/.3578 | .2815/.5111/.3685 |
| bge-small BM25 | .3037/.5852/.4119 | .3481/.6000/.4446 |
| bge-small hybrid | .3185/.6222/.4344 | .3481/.6444/.4622 |

## 读数

1. **number 在 m3+精排 Hit@1 0.6667→0.8667（13/15），bge-small+精排 0.6667→0.9333（14/15）**：改成定位题后，字面匹配这类题的召回（BM25）明显占优，精排也有提升。
2. m3+精排仍有唯一 miss **ha41**（PEFT Quantization > LoraConfig）：LoraConfig 在量化文档的几十个代码块里到处都是，top5 是 HQQ/AQLM/TE/EETQ 等小节（score 更高）。bge-small 下 ha41 第 1 名命中。这与「定位题有编号/标题词就能对」并不矛盾：词太常见时仍会被别的小节抢走。
3. 因为 gold 扩成整节，**Coverage@5/AllGold@5 不能与旧表比**（例：hr02 gold 28 块，top5 最多覆盖 5/28，hit@1 已中但 coverage 只有 .1786）；只做 Hit@1/Hit@5/MRR 对比。
4. 其余 120 题（8 个题型）题面没动，分数逐位不变，故整体变化只来自 number 这 15 题。

## 产物

- `eval/questions_hetero_135.jsonl`（改写后）；`eval/questions_hetero_135.numeric_v1.jsonl`（旧版）
- `eval/number_to_location_rewrite.json`（15 题映射：旧题→新题、gold 块数、小节路径）
- `out/eval_hetero_135_bge-m3.json` / `out/eval_hetero_135.json` / `out/eval_hetero_135_rerank.json`（新结果）
- `out/*_numeric_v1.json` 三个旧结果备份；`out/eval_hetero_135_rewrite_summary.json`（before/after 汇总）
- `notes/025-number-to-location-rewrite.md`（本文）
