# 008 扩库实验：38 页 → 289 页（97 块 → 696 块）
目的：验证「检索链路的结论在更大语料上是否还成立」，而不是靠 97 块撑门面。

## 1. 做了什么（不改题目、不改指标、不改生成）

| 项 | 扩库前 | 扩库后 |
|---|---|---|
| 语料 | 第 6 章 p187–p224，38 页 | 第 1–8 章正文 p25–p313，289 页 |
| 字符 | 25,817 | 176,068（解析后）/ 194,687（PDF 抽取）|
| 段落 | 282（avg 86） | 2,151（avg 81）|
| 标题 | 27 | 205（1 级 8 章 + 2 级 197 节）|
| 块 | 97（avg 276，max 388） | 696（avg 273，max 525）|
| 每章块数 | — | 1:48 / 2:34 / 3:101 / 4:113 / 5:104 / 6:97 / 7:84 / 8:115 |
| 62 题 gold | 小节编号 | **完全不变**（这就是不返工的原因）|

管道：`clean_merge.py data/raw/book_body.pdf data/doc_full.txt` → `fix_headings.py data/doc_full.txt` → `chunk.py data/doc_full.txt out/chunks.jsonl` → `embed.py --build`。
三个脚本都改成了收命令行参数（默认行为不变）；`fix_headings` 新增 `MATH` 规则（标题含 `= < > + * / \ [ ]` 或 `>>>` 一律降级），把 `## 0.5 + x1 + x2 = 0分割开的两个空`、`## 设"2"为正确解 >>> ...` 两个假标题清掉（kept 205 / demoted 2）。

## 2. 主结果（42 题 dev+test，Hit@1 / Hit@3 / Hit@5 / MRR@5 / Cov@5 / AllGold@5）

| 配置 | 97 块 | 696 块（池 10） | 696 块（池 30） |
|---|---|---|---|
| A 路由+精排 | .714 / .881 / .905 / .804 / .818 / .738 | .690 / .857 / .929 / .788 / .823 / .738 | .690 / .881 / .905 / .787 / .818 / .738 |
| B A+节去重 | .714 / .929 / **.976** / .823 / .883 / .810 | .690 / .881 / .952 / .798 / .865 / .786 | .690 / .905 / .952 / .800 / .859 / .786 |
| C A+分解 | .714 / .881 / .905 / .804 / .841 / .786 | .690 / .857 / .929 / .788 / .847 / .786 | .690 / .881 / .905 / .787 / .841 / .786 |
| D C+B | .714 / .929 / .976 / .823 / **.895** / **.833** | .690 / .881 / .952 / .798 / .877 / .810 | .690 / .905 / .952 / .800 / .871 / .810 |

留出集 20 题：

| 配置 | 97 块 | 696 块（池 10） | 696 块（池 30） |
|---|---|---|---|
| A | .80 / .95 / .95 / .850 / .838 / .750 | .80 / .90 / .90 / .833 / .763 / .650 | .80 / .90 / .90 / .833 / .788 / .700 |
| D | .80 / .95 / .95 / .858 / **.913** / **.900** | .80 / .90 / .90 / .842 / .838 / .800 | .80 / .90 / .90 / .842 / .838 / .800 |

## 3. 四条发现

1. **干扰项 ×7 后，单题变难，但 top5 反而更容易「蹭到」**：A 的 Hit@1 从 .714 掉到 .690（-2.4pt）、Hit@3 -4.8pt、MRR -1.6pt；Hit@5 却从 .905 升到 .929（+2.4pt）。原因是同一小节在 696 块里有多个块，top5 放得下同节多块，命中任意一块就算 Hit —— 这正是坚持看 Coverage/AllGold 的理由（留出集上它们掉了 7–10pt，更接近真实难度）。
2. **节去重仍然是最稳的一招，且在大库上收益更大**：696 块下 B 让 Hit@5 .929→.952、Cov +4.2pt、AllGold +4.8pt，Hit@1 一分不降；conditional 的 Cov 从 .80 直接到 1.00。零成本、不改延迟。
3. **子查询分解（C）在 696 块下几乎失效**：C 与 A 除 Coverage 外完全相同。原因：对比题的两个定义段在更多干扰项里被压得更低，拆出的"X 是什么"子查询本身也会被同族章节的综述段抢位。
4. **「候选池太小」这个假设被推翻**：池 10→30 并没有救回 aggregation（Cov .65 不变）和 conditional（.80→.80），A 的 Hit@5 反而从 .929 掉到 .905。说明失败原因不是"gold 没进池"，而是**精排只认单段匹配**——综述段把两个实体放一起就高分，单侧定义段分数天生低。扩池只会给精排更多"看起来也行"的错项。

## 4. 已知局限

- dev/test 各 21 题、每类 1–4 题，Hit@1 的 95% CI ≈ ±0.13，**只有 ≥10pt 的差异才值得当结论**。
- 语料仍是单一书籍、单一领域；只验证了"规模"这一个变量，没有跨语料。
- `max=525` 有 1 块超过 bge-small 的 512 token 窗口（代码块被当标题切开），会截断尾部；数量 1/696，不影响结论但要知道。
- 池 30 与池 10 的候选集不是嵌套关系（精排输入不同），两列数字不能逐题比较，只能看总体趋势。

## 5. 复现命令

```powershell
$PY="python"
cd "D:\daima\python project\rag-eval"
& $PY src\clean_merge.py data\raw\book_body.pdf data\doc_full.txt
& $PY src\fix_headings.py data\doc_full.txt
& $PY src\chunk.py data\doc_full.txt out\chunks.jsonl
& $PY src\embed.py --build
& $PY src\hybrid.py --questions eval\questions_v3.jsonl --route --rerank --out out\v2_A.json
& $PY src\hybrid.py --questions eval\questions_v3.jsonl --route --rerank --dedup --out out\v2_B.json
& $PY src\hybrid.py --questions eval\questions_v3.jsonl --route --rerank --decomp --out out\v2_C.json
& $PY src\hybrid.py --questions eval\questions_v3.jsonl --route --rerank --decomp --dedup --out out\v2_D.json
# 池 30：加 --top-k 30 --rerank-in 30
# 留出集：把 --questions 换成 eval\questions_holdout.jsonl
```

产物：`out/chunks.jsonl`（519,275 bytes）、`out/embeddings.npy`（696×512）、`out/v2_{A,B,C,D,pA,pB,pC,pD,hA,hD,hpA,hpD}.json`。旧 97 块版本完整备份在 `out_38pages\`。
