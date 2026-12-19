"""hetero_chunk.py — 异构语料（API 文档 / FAQ / 技术报告）的解析与切块

输入（data/hetero/）：
  api_docs/**/*.md          PEFT / vLLM 官方 Markdown 文档
  faq/faq_pairs.jsonl       StackOverflow QA（150 条）
  reports/*.html            arXiv HTML 技术报告

输出：
  out/hetero_chunks.jsonl   统一 schema 的 chunk 记录
  out/hetero_stats.json     按文档类型的统计

和鱼书主线的区别（设计点）：
  - API 文档：标题层级建 section_path；代码围栏整块保留（不切在代码中间）
  - FAQ：一题多块时，每题都带标题（问题）作前缀；metadata 保留 link/tags
  - 报告：HTML 里的标题→# 标记；表格→"| ... |" 文本；数学公式用 alttext
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HETERO = ROOT / "data" / "hetero"
OUT_PATH = ROOT / "out" / "hetero_chunks.jsonl"
STATS_PATH = ROOT / "out" / "hetero_stats.json"

MAX_CHARS = 360
NEW_AFTER = 280
TABLE_MAX_CHARS = 600  # 表格块：表头必须随每块重复，360 装不下宽表 → 允许到 600 字（仍需 <512 token）
OVERLAP = 50
FENCE = chr(96) * 3

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


# ---------------- 通用：Markdown 文本 → blocks ----------------

def md_blocks(text: str) -> list[str]:
    """把一段 markdown 文本拆成块：代码围栏整块、表格整块、其余按空行分段。"""
    lines = text.splitlines()
    blocks: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            b = "\n".join(buf).strip()
            if b:
                blocks.append(b)
        buf.clear()

    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith(FENCE):
            flush()
            j = i + 1
            code = [lines[i]]
            while j < len(lines):
                code.append(lines[j])
                if lines[j].strip().startswith(FENCE):
                    j += 1
                    break
                j += 1
            blocks.append("\n".join(code).strip())
            i = j
            continue
        if s.startswith("|") and s.endswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip())
                i += 1
            blocks.append("\n".join(rows))
            continue
        if not s:
            flush()
            i += 1
            continue
        buf.append(lines[i])
        i += 1
    flush()
    return [b for b in blocks if b.strip()]


def parse_md_sections(text: str) -> tuple[str, list[tuple[str, str]]]:
    """按 markdown 标题把文档切节。返回 (doc_title, [(section_path, body_text)])。"""
    lines = text.splitlines()
    stack: list[tuple[int, str]] = []
    sections: list[tuple[str, str]] = []
    cur: list[str] = []
    doc_title = ""
    in_code = False

    def flush() -> None:
        nonlocal cur
        body = "\n".join(cur).strip()
        if body:
            path = " > ".join(t for _, t in stack) if stack else doc_title
            sections.append((path, body))
        cur = []

    for line in lines:
        s = line.strip()
        if s.startswith(FENCE):
            in_code = not in_code
            cur.append(line)
            continue
        m = None if in_code else HEADING_RE.match(line)
        if m:
            flush()
            level = len(m.group(1))
            title = m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            if level == 1 and not doc_title:
                doc_title = title
            continue
        cur.append(line)
    flush()
    return doc_title, sections


def _is_table_row(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and s.endswith("|")


def _is_sep_row(line: str) -> bool:
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return bool(cells) and all(c and set(c) <= set(":-") and "-" in c for c in cells)


def _looks_numeric(cell: str) -> bool:
    s = re.sub(r"\s+", "", cell)
    return bool(s) and any(ch.isdigit() for ch in s) and not re.search(r"[A-Za-z\u4e00-\u9fff]", s)


def _table_header_len(rows: list[str]) -> int:
    """表头行数：标准 md 用分隔行；arXiv HTML 表（无分隔行）用“第一行数值行之前”的启发式。"""
    if len(rows) >= 2 and _is_sep_row(rows[1]):
        return 2
    for i in range(0, min(4, len(rows))):
        cells = [c.strip() for c in rows[i].strip().strip("|").split("|")]
        if sum(1 for c in cells if _looks_numeric(c)) >= max(1, (len(cells) + 1) // 2):
            return max(1, i)
    return 1


def _split_table_block(block: str, budget: int, overlap: int) -> list[str]:
    """超长表格块：按行切，每块重复表头（+ 分隔行），保证不丢列名。"""
    rows = [r.rstrip() for r in block.splitlines() if r.strip()]
    h = _table_header_len(rows)
    head = "\n".join(rows[:h])
    data = rows[h:]
    if not head or not data or len(head) + 40 > budget:
        return _hard_split(block, budget, overlap)  # 表头自己都装不下：退回原来的硬切
    out: list[str] = []
    cur: list[str] = []
    cur_len = len(head)
    for r in data:
        if cur and cur_len + 1 + len(r) > budget:
            out.append(head + "\n" + "\n".join(cur))
            cur = []
            cur_len = len(head)
        if cur_len + 1 + len(r) > budget:
            out.extend(_hard_split(head + "\n" + r, budget, overlap))
            continue
        cur.append(r)
        cur_len += 1 + len(r)
    if cur:
        out.append(head + "\n" + "\n".join(cur))
    return out


def _hard_split(text: str, limit: int, overlap: int) -> list[str]:
    """把一个超长 block 按字符硬切，尽量在换行处断，带 overlap。"""
    out: list[str] = []
    n = len(text)
    start = 0
    while start < n:
        end = min(start + limit, n)
        if end < n:
            nl = text.rfind("\n", start + max(1, limit // 2), end)
            if nl > start:
                end = nl
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        if end >= n:
            break
        nxt = end - overlap
        start = nxt if nxt > start else start + 1
    return out


def pack_section(section_path: str, blocks: list[str], limit: int = MAX_CHARS,
                 new_after: int = NEW_AFTER, overlap: int = OVERLAP) -> list[str]:
    """按块把一节打包成 ≤limit 字符的 chunk；每块带 section 前缀。"""
    prefix = (section_path + "\n") if section_path else ""
    if len(prefix) > limit // 2:
        prefix = prefix[: limit // 2].rstrip() + "\n"
    budget = limit - len(prefix)
    out: list[str] = []
    buf: list[str] = []
    cur_len = 0

    def flush() -> None:
        nonlocal buf, cur_len
        if buf:
            out.append(prefix + "\n".join(buf).strip())
        buf = []
        cur_len = 0

    for b in blocks:
        b = b.strip()
        if not b:
            continue
        if len(b) > budget:
            flush()
            lines = [x for x in b.splitlines() if x.strip()]
            is_table = len(lines) >= 2 and all(_is_table_row(x) for x in lines)
            pieces = _split_table_block(b, max(budget, TABLE_MAX_CHARS - len(prefix)), overlap) if is_table else _hard_split(b, budget, overlap)
            for piece in pieces:
                out.append(prefix + piece)
            continue
        if cur_len and cur_len + 1 + len(b) > budget:
            flush()
        buf.append(b)
        cur_len += len(b) + (1 if cur_len else 0)
        if cur_len >= new_after:
            flush()
    flush()
    return out


# ---------------- 1. API 文档 ----------------

def build_api_chunks() -> list[dict]:
    records: list[dict] = []
    root = HETERO / "api_docs"
    for path in sorted(root.rglob("*.md")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        text = text.replace("\ufeff", "")
        text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
        rel = path.relative_to(root).as_posix()
        doc_id = "api_" + re.sub(r"[^0-9A-Za-z]+", "_", rel[:-3]).strip("_")
        doc_title, sections = parse_md_sections(text)
        if not doc_title:
            doc_title = path.stem
        library = rel.split("/")[0]
        idx = 0
        for sec_path, body in sections:
            blocks = md_blocks(body)
            if not blocks:
                continue
            for c in pack_section(sec_path, blocks):
                idx += 1
                records.append({
                    "id": f"{doc_id}_{idx:04d}",
                    "doc_id": doc_id,
                    "doc_type": "api",
                    "title": doc_title,
                    "section": sec_path,
                    "text": c,
                    "source": "data/hetero/api_docs/" + rel,
                    "char_count": len(c),
                    "chunk_index": idx,
                    "metadata": {"library": library, "rel_path": rel},
                })
    return records


# ---------------- 2. FAQ ----------------

def build_faq_chunks() -> list[dict]:
    records: list[dict] = []
    fp = HETERO / "faq" / "faq_pairs.jsonl"
    for line in fp.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        qid = str(r.get("id", ""))
        title = (r.get("title") or "").strip()
        q = (r.get("question") or "").strip()
        a = (r.get("answer") or "").strip()
        if q.startswith(title):
            q = q[len(title):].strip()
        body = ("Q: " + q if q else "") + ("\n\nA: " + a if a else "")
        blocks = md_blocks(body)
        if not blocks:
            continue
        doc_id = "faq_" + re.sub(r"[^0-9A-Za-z]+", "_", qid)
        header = "FAQ: " + (title or qid)
        tags = r.get("tags")
        meta = {
            "tags": tags,
            "link": r.get("link", ""),
            "source": r.get("source", ""),
            "question_score": r.get("question_score"),
            "answer_score": r.get("answer_score"),
            "accepted": r.get("accepted"),
        }
        for idx, c in enumerate(pack_section(header, blocks), 1):
            records.append({
                "id": f"{doc_id}_{idx:04d}",
                "doc_id": doc_id,
                "doc_type": "faq",
                "title": title,
                "section": title,
                "text": c,
                "source": r.get("link", ""),
                "char_count": len(c),
                "chunk_index": idx,
                "metadata": meta,
            })
    return records


# ---------------- 3. arXiv HTML 技术报告 ----------------

def _html_text(el) -> str:
    """取 HTML 元素文字：math 用 alttext，避免 LaTeX 双份文本。"""
    if el is None:
        return ""
    el = el.__copy__()
    for m in el.find_all("math"):
        alt = m.get("alttext", "")
        m.replace_with(alt)
    s = el.get_text(" ", strip=True)
    return re.sub(r"\s+", " ", s).strip()


def _table_md(tbl) -> str:
    rows = []
    for tr in tbl.find_all("tr"):
        cells = tr.find_all(["th", "td"], recursive=False)
        if not cells:
            continue
        rows.append("| " + " | ".join(_html_text(c) for c in cells) + " |")
    return "\n".join(rows).strip()


def _html_to_md(soup) -> str:
    """arXiv HTML → 带 # 标题和 | 表格的类 markdown 文本。"""
    article = soup.find("article") or soup.find("main") or soup
    out: list[str] = []

    def walk(node) -> None:
        for ch in node.children:
            if not getattr(ch, "name", None):
                continue
            name = ch.name
            if name in ("script", "style", "nav", "footer"):
                continue
            if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
                out.append("\n" + "#" * int(name[1]) + " " + _html_text(ch) + "\n")
                continue
            if name == "table":
                out.append("\n" + _table_md(ch) + "\n")
                continue
            if name == "figure":
                cap = ch.find(class_="ltx_caption")
                if cap:
                    out.append("\n" + _html_text(cap) + "\n")
                for t in ch.find_all("table"):
                    out.append("\n" + _table_md(t) + "\n")
                continue
            if name in ("p", "li"):
                out.append("\n" + _html_text(ch) + "\n")
                continue
            if name in ("div", "section", "article", "main", "span"):
                walk(ch)
                continue
            # 其他标签（a、math 等）跳过，避免重复
    walk(article)
    return "\n".join(out)


def build_report_chunks() -> list[dict]:
    from bs4 import BeautifulSoup

    records: list[dict] = []
    root = HETERO / "reports"
    for path in sorted(root.glob("*.html")):
        html = path.read_text(encoding="utf-8", errors="ignore")
        soup = BeautifulSoup(html, "lxml")
        h1 = soup.find("h1")
        doc_title = _html_text(h1) if h1 else path.stem
        arxiv_id = path.stem.split("_")[0]
        md = _html_to_md(soup)
        _title2, sections = parse_md_sections(md)
        doc_id = "report_" + arxiv_id.replace(".", "_")
        idx = 0
        for sec_path, body in sections:
            low = sec_path.lower()
            if "references" in low.split(" > ")[-1][:20] or "bibliography" in low:
                continue
            blocks = md_blocks(body)
            if not blocks:
                continue
            for c in pack_section(sec_path, blocks):
                idx += 1
                records.append({
                    "id": f"{doc_id}_{idx:04d}",
                    "doc_id": doc_id,
                    "doc_type": "report",
                    "title": doc_title,
                    "section": sec_path,
                    "text": c,
                    "source": "https://arxiv.org/html/" + arxiv_id,
                    "char_count": len(c),
                    "chunk_index": idx,
                    "metadata": {"arxiv_id": arxiv_id, "url": "https://arxiv.org/abs/" + arxiv_id},
                })
    return records


# ---------------- main ----------------

def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    api = build_api_chunks()
    faq = build_faq_chunks()
    rep = build_report_chunks()
    all_records = api + faq + rep

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8", newline="\n") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_type: dict[str, dict] = {}
    for t in ("api", "faq", "report"):
        rs = [r for r in all_records if r["doc_type"] == t]
        lens = [r["char_count"] for r in rs]
        docs = len(set(r["doc_id"] for r in rs))
        by_type[t] = {
            "docs": docs,
            "chunks": len(rs),
            "char_min": min(lens) if lens else 0,
            "char_avg": round(sum(lens) / len(lens), 1) if lens else 0,
            "char_max": max(lens) if lens else 0,
            "over_420": sum(1 for x in lens if x > 420),
            "with_code": sum(1 for r in rs if FENCE in r["text"]),
        }
    stats = {
        "total_chunks": len(all_records),
        "total_docs": len(set(r["doc_id"] for r in all_records)),
        "by_type": by_type,
    }
    STATS_PATH.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    for t in ("api", "faq", "report"):
        rs = [r for r in all_records if r["doc_type"] == t]
        print("\n=== sample", t, "===")
        for r in rs[:2]:
            print(r["id"], "|", r["section"][:60], "|", r["char_count"])
            print(r["text"][:200].replace("\n", " ")[:200])


if __name__ == "__main__":
    main()
