# chunk.py —— 用 unstructured 的 chunk_by_title 为 RAG 做分块
# 输入：data/doc.txt（clean_merge.py 清洗后的书稿，保留 "# / ##" 标题）
# 输出：out/chunks.jsonl（一行一个 chunk，UTF-8，中文不转义）
# 依赖：pip install "unstructured[md]"（partition_md 依赖 markdown 包）
# 用法：在项目根目录执行 python src/chunk.py
import json  # 读写 JSONL：一行一条 chunk 记录
import re  # 用正则识别“第 6 章”这种一级标题
import sys  # 调整标准输出，避免 Windows 控制台遇到生僻字符就崩溃
from collections import Counter  # 统计每一章生成了多少 chunk
from pathlib import Path  # 统一处理 Windows / POSIX 路径
from unstructured.chunking.title import chunk_by_title  # 核心：按标题边界切块
from unstructured.partition.md import partition_md  # 把 Markdown 解析成 Title / Text 元素

sys.stdout.reconfigure(errors="replace")  # 打不出的字符用 ? 代替，而不是抛 UnicodeEncodeError
ROOT = Path(__file__).resolve().parents[1]  # 项目根目录：src/chunk.py 的上一级
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "doc.txt"  # 清洗后的输入文本
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "out" / "chunks.jsonl"  # 分块结果
try:  # 记录来源：能相对项目根就写相对路径，否则写绝对路径
    SOURCE = SRC.resolve().relative_to(ROOT).as_posix()
except ValueError:
    SOURCE = SRC.as_posix()
MAX_CHARS = 360  # 单块最多 360 字符（中文约 360 token，留出窗口余量）
NEW_AFTER = 280  # 写到 280 字符后，遇到段落边界就另起一块
OVERLAP = 50  # 长段落被硬切时，相邻块保留 50 字符重叠
CHAPTER_RE = re.compile(r"^第\s*\d+\s*章")  # 匹配“第6章 …”，用于识别章标题
HEADING_RE = re.compile(r"^(?:第\s*\d+\s*章|\d+(?:\.\d+){0,2})(?:\s|$)")  # 真标题必须有章/节编号

def is_real_heading(text: str) -> bool:  # 判断一个 Title 元素是不是真标题
    t = text.lstrip("#").strip()  # 去掉 markdown 的 # 前缀和空白
    if not t or len(t) > 40:  # 空标题、超长标题（多半是正文/代码被误判）
        return False  # 不算标题
    if ">>>" in t or " = " in t:  # 代码片段被误判成标题的典型特征
        return False  # 不算标题
    return bool(HEADING_RE.match(t))  # 必须长得像“第N章”或“N.N.N”

# ---------- 1. 按标题把整篇文档拆成“章 / 节” ----------
def split_sections(elements: list) -> list[dict]:  # 输入元素列表，输出分节列表
    sections: list[dict] = []  # 每个元素形如 {chapter, section, elements}
    chapter = ""  # 当前所在章标题
    section = ""  # 当前所在节标题
    buf: list = []  # 暂存当前节的正文元素

    def flush() -> None:  # 把 buf 收尾成上一节
        nonlocal buf  # 要重新绑定外层的 buf
        body = [el for el in buf if str(el).strip()]  # .strip() 是去掉首尾空格和换行，这样去掉空元素
        if body:  # 只有正文非空才记录
            sections.append({"chapter": chapter, "section": section, "elements": body})  # 保存一节
        buf = []  # 清空缓存，准备下一节

    for el in elements:  # 按文档顺序扫描所有元素
        if el.category == "Title" and is_real_heading(str(el)):  # 只有“像标题”的 Title 才分节
            text = str(el).strip()  # 取出标题文本
            if not text:  # 空标题没有意义
                continue  # 跳过
            flush()  # 新标题意味着上一节结束
            if CHAPTER_RE.match(text):  # “第6章 …”是一级标题
                chapter, section = text, ""  # 开新章并清空节
            else:  # 其余标题按二级节处理
                section = text  # 更新当前节标题
        else:  # 正文、列表、表格等元素（含被误判成 Title 的正文）
            buf.append(el)  # 归入当前节
    flush()  # 文档结束，收尾最后一节
    return sections  # 返回全部分节

# ---------- 2. 对每一节调用 unstructured 的 chunk_by_title ----------
def build_chunks(sections: list[dict]) -> list[dict]:  # 输入分节，输出 JSONL 记录
    records: list[dict] = []  # 最终要写出的全部 chunk
    for sec in sections:  # 逐节处理，保证 chunk 不跨节
        sec_name = sec["section"] or f"{sec['chapter']} · 章导语"  # 章导语没有小节名，补一个可读标签
        pieces = chunk_by_title(  # 用 unstructured 自带策略切这一节
            sec["elements"],  # 只传当前节的正文元素
            max_characters=MAX_CHARS,  # 单块字符上限
            new_after_n_chars=NEW_AFTER,  # 达到该长度后允许断块
            overlap=OVERLAP,  # 硬切时保留上下文重叠
        )  # 返回 CompositeElement / Table 列表
        prefix = " / ".join(x for x in (sec["chapter"], sec_name) if x)  # 拼接“章 / 节”面包屑
        for piece in pieces:  # 逐个 chunk 生成记录
            body = str(piece).strip()  # 取 chunk 文本并去掉首尾空白
            if not body:  # 空块没有检索价值
                continue  # 跳过
            text = f"{prefix}\n{body}" if prefix else body  # 把章节标题拼进正文，提升召回
            idx = len(records) + 1  # chunk 从 1 开始连续编号
            records.append({  # 组装一条 JSONL 记录
                "id": f"c{idx:04d}",  # 稳定、可读的 chunk id
                "text": text,  # 真正送去 embedding 的文本
                "chapter": sec["chapter"],  # 所属章，便于按章过滤
                "section": sec_name,  # 所属小节，便于引用出处
                "source": SOURCE,  # 来源文件
                "char_count": len(text),  # 字符数，便于统计长度分布
                "chunk_index": idx,  # 全局顺序号
            })  # 记录结束
    return records  # 返回全部 chunk

# ---------- 3. 写出 JSONL ----------
def write_jsonl(records: list[dict], path: Path) -> None:  # 把记录逐行写成 JSONL
    path.parent.mkdir(parents=True, exist_ok=True)  # 确保 out/ 目录存在
    with path.open("w", encoding="utf-8") as fh:  # 覆盖写入，显式 UTF-8
        for rec in records:  # 一次写一条，方便流式读取
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")  # 中文保持原样，行尾换行

# ---------- 4. 主流程 ----------
def main() -> None:  # 解析 -> 分节 -> 切块 -> 写文件 -> 打印报告
    elements = partition_md(filename=str(SRC))  # 解析 Markdown，标题会变成 Title 元素
    titles = sum(1 for el in elements if el.category == "Title")  # 数一下识别到多少标题
    print(f"elements={len(elements)} titles={titles}")  # 打印解析概况
    sections = split_sections(elements)  # 按标题把元素分到各节
    records = build_chunks(sections)  # 逐节调用 chunk_by_title
    if not records:  # 防止输入为空却静默成功
        raise SystemExit("没有生成任何 chunk，请检查 data/doc.txt 的标题格式")  # 明确报错
    write_jsonl(records, OUT)  # 写出 out/chunks.jsonl
    lengths = [r["char_count"] for r in records]  # 收集长度用于统计
    per_chapter = Counter(r["chapter"] for r in records)  # 统计每章块数
    print(f"sections={len(sections)} chunks={len(records)}")  # 打印节数和块数
    print(f"chars min={min(lengths)} avg={sum(lengths)//len(lengths)} max={max(lengths)}")  # 打印长度分布
    print("每章 chunk 数:", dict(per_chapter))  # 打印各章块数
    print(f"saved: {OUT} ({OUT.stat().st_size} bytes)")  # 打印输出文件大小
    print("---- 前 2 块预览 ----")  # 分隔线
    for rec in records[:2]:  # 只预览前两块
        print(f"[{rec['id']}] {rec['section']} ({rec['char_count']} chars)")  # 打印块 id 和小节
        print(rec["text"][:200].replace("\n", " "))  # 打印正文前 200 字

if __name__ == "__main__":  # 只有直接运行脚本时才执行
    main()  # 启动主流程
