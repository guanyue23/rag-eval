# 029 表头修复：6719 → 6288 块（2026-12-19 晚）

## 问题
- 旧 `src/hetero_chunk.py` 对超长表格用 `_hard_split` 按字硬切：续块从表格中间开始、不带表头。
- 统计：487/6719 块是续块（report 397 / api 66 / faq 24），99 个 section 受影响；135 题 gold 里只有 hr06 的 3 块涉及续块。
- 例：hr06 的 Llama 2 表被切成 0704/0705，0705 从 `| (F1) | (acc) | ...` 开始，表头丢了。

## 改法（`src/hetero_chunk.py`）
- 加 `TABLE_MAX_CHARS = 600`；新增 `_is_table_row`、`_is_sep_row`、`_looks_numeric`、`_table_header_len`、`_split_table_block`。
- `_table_header_len`：标准 md 有 `|---|` 分隔行 → 表头 = 2 行；arXiv HTML 无分隔行 → 取首行数值行之前的行当表头（启发式）。
- `_split_table_block`：按行切、每块重复表头（+分隔行）；单行超预算回落 `_hard_split`。
- `pack_section`：`len(b)>budget` 且是表格块 → `_split_table_block(b, max(budget, TABLE_MAX_CHARS - len(prefix)), overlap)`；非表格仍 `_hard_split`。

## 结果（修前 → 修后）
- raw 6849 → 6446；clean 6719 → **6288**（api 1396 / faq 1943 / report 2949；docs 23/148/7，共 178）。
- 清洗：before 6446 → after 6288，modified 614；dropped = too_short 37 + duplicate 79 + html_fragment 8 + autodoc 34 = 158。
- 字符：api avg 285.7 / max 600；faq 292.2 / 360；report 344.4 / 600；over_420: api 55 + report 267。
- bge-m3 tokenizer 下 6446 块：max 345 token，avg 95.46，>512 的 0 个。
- gold 总数 332 → 329：hr06 的 5 个旧 gold（0704/0705/0706/0708/0709）→ Context Length 全节 10 块 report_2307_09288_0654..0663；hr30 → report_2302_13971_0040；其余 326 个旧 gold 文本在新块集里找到同 doc+section 同 text 的块。映射 `out/tablefix_gold_remap.json`。

| 配置（全 135 题） | Hit@1 修前→修后 | Hit@5 修前→修后 | MRR@5 修前→修后 |
|---|---:|---:|---:|
| bge-small 向量 | .2815→.2815 | .5111→.5259 | .3685→.3725 |
| bge-small BM25 | .3481→.3481 | .6000→.5926 | .4446→.4456 |
| bge-small 混合 | .3481→.3481 | .6444→.6444 | .4622→.4651 |
| bge-small 混合+精排 | .5259→.5407 | .7111→.7259 | .6064→.6190 |
| bge-m3 向量 | .5037→.5037 | .7630→.7778 | .5912→.5940 |
| bge-m3 混合 | .4370→.4444 | .7481→.7333 | .5569→.5557 |
| bge-m3 混合+精排 | .5926→.5926 | .8370→.8296 | .6878→.6841 |

修复后完整数字（Hit@1 / @3 / @5 / MRR / Coverage / AllGold）：
- bge-small vector .2815/.4444/.5259/.3725/.4103/.3259；bm25 .3481/.5259/.5926/.4456/.4934/.4074；hybrid .3481/.5778/.6444/.4651/.5264/.4370；hybrid+rerank .5407/.6963/.7259/.6190/.6251/.5407。
- bge-m3 vector .5037/.6519/.7778/.5940/.6704/.5778；hybrid .4444/.6593/.7333/.5557/.6301/.5407；hybrid+rerank .5926/.7556/.8296/.6841/.7323/.6444。

## 父子块（top5 父节）
- section_hit@1/@3/@5 = .7852/.9185/.9704（不变）；expanded_coverage@5 .942（前 .9457）；all_gold_expanded@5 .9185（前 .9259）。
- 平均 2.59 父节 / 34.4 块 / 10,051 字；中位 8,417；max 30,183（前 57,238）。
- 父节级仍 miss 4 道：ha11、ha41、hr17、hr22。
- 未命中 23 道 = recall_miss 11 + rerank_demoted 12 + other 0（修前 22 = 10 + 12）。

## 未重跑
- ~~§14 的生成 + RAGAS~~ 已用 6288 块重跑，见 notes/030；weighted RRF、英文题对照仍是修前 6719 块版本。

## 复跑命令
```
python src/hetero_chunk.py
rm out/hetero_chunks_raw.jsonl     # 让 hetero_clean 重新备份 raw
python src/hetero_clean.py
# gold 映射：见 workspace _tablefix_remap_gold.py → out/tablefix_gold_remap.json
python src/eval_hetero.py --questions eval/questions_hetero_135.jsonl --out out/eval_hetero_135.json
python src/eval_hetero_parent_child.py
# bge-m3: _hetero_embedding_swap.py --model-dir models/bge-m3 --name bge-m3
```