"""hetero_clean.py — 异构语料（API 文档 / FAQ / 技术报告）的规则清洗

输入：out/hetero_chunks.jsonl（hetero_chunk.py 切出来的 6849 块）
输出：out/hetero_chunks.jsonl（原地覆盖，已清洗）
      out/hetero_clean_stats.json（清洗前后计数、删除原因）
      out/hetero_chunks_raw.jsonl（第一次运行时备份的原始块，之后不变）

清洗的五类问题（都是 probe 里数出来的）：
  1. [[autodoc]]：mkdocstrings 的自动生成指令，整块删（34 块）
  2. MDX 组件 / MkDocs 折叠块：<Tip ...>、<hfoption ...>、??? code 等残留行
  3. HTML 版式标签：PEFT 的 index / quicktour 等页面把整段 <div>…</div> 带进来了
     —— 只在代码围栏之外剥，并且只剥白名单里的 HTML 标签，避免误伤 <model-path> 这类占位符
  4. 清洗后正文太短（<15 字）的残渣：整块删
  5. 清洗后正文重复的块：只留第一次出现（按清理后的正文比对）

代码围栏（```）里的内容原样保留，不做任何替换。
"""
from __future__ import annotations

import html
import json
import re
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
CHUNKS = OUT / "hetero_chunks.jsonl"
RAW = OUT / "hetero_chunks_raw.jsonl"
CLEAN_STATS = OUT / "hetero_clean_stats.json"

# 只剥常见的 HTML 版式标签；不在这张表里的 <...>（如 <model-path>）当正文保留
HTML_TAGS = {
    "div", "p", "span", "br", "img", "a", "h1", "h2", "h3", "h4", "h5", "h6",
    "ul", "ol", "li", "table", "thead", "tbody", "tr", "td", "th", "code", "pre",
    "strong", "em", "b", "i", "iframe", "figcaption", "figure", "details", "summary",
    "source", "video", "svg", "path", "section", "header", "footer", "article",
    "aside", "button", "input", "label", "select", "option", "script", "style",
    "link", "meta", "center",
}
TAG = re.compile(r"</?([A-Za-z][^>]*)>", re.S)
NOISE_LINE = re.compile(
    r"^[ \t]*(?:</?(?:hfoption|hfoptions|Tip)[^>]*>|\?\?\?.*|\[\[autodoc\]\].*)[ \t]*$", re.M
)
CODE = re.compile(r"^```[^\n]*\n.*?^```[ \t]*$", re.M | re.S)
LEFTOVER_ATTR = re.compile(r"\b(?:href|src|class|style|width|height|alt)\s*=\s*[\"\']")


def _strip_tags(seg: str) -> str:
    def repl(m):
        inner = m.group(1).split()
        name = inner[0].split("/")[0].strip().lower() if inner else ""
        return "" if name in HTML_TAGS else m.group(0)
    return TAG.sub(repl, seg)


def clean_body(body: str) -> str:
    """清理一块的正文（保留代码围栏原样）。"""
    out, pos = [], 0
    for m in CODE.finditer(body):
        pre = body[pos:m.start()]
        out.append(_strip_tags(NOISE_LINE.sub("", pre)))
        out.append(m.group(0))  # 代码块整段原样保留
        pos = m.end()
    out.append(_strip_tags(NOISE_LINE.sub("", body[pos:])))
    text = html.unescape("".join(out))
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def main() -> None:
    if not RAW.exists():
        shutil.copyfile(CHUNKS, RAW)
        print(f"备份原始块 → {RAW}")
    records = load_jsonl(CHUNKS)
    before = len(records)
    dropped = Counter()
    kept: list[dict] = []
    seen: set[str] = set()
    modified = 0
    for rec in records:
        text = rec["text"]
        i = text.find("\n")
        head, body = (text[:i], text[i + 1:]) if i >= 0 else ("", text)
        if "[[autodoc]]" in body:
            dropped["autodoc"] += 1
            continue
        nb = clean_body(body)
        if len(nb) < 15:
            dropped["too_short"] += 1
            continue
        if LEFTOVER_ATTR.search(nb):  # 切在 HTML 标签中间留下的半截属性
            dropped["html_fragment"] += 1
            continue
        new_text = (head + "\n" + nb) if head else nb
        if new_text in seen:
            dropped["duplicate"] += 1
            continue
        if nb != body.strip():
            modified += 1
        seen.add(new_text)
        r = dict(rec)
        r["text"] = new_text
        r["char_count"] = len(new_text)
        kept.append(r)
    # 按 doc_type 重新统计
    by_type: dict[str, dict] = {}
    for r in kept:
        d = by_type.setdefault(r["doc_type"], {"docs": set(), "chunks": 0, "chars": []})
        d["docs"].add(r["doc_id"])
        d["chunks"] += 1
        d["chars"].append(len(r["text"]))
    stats_out = {}
    for t, d in by_type.items():
        chars = d["chars"]
        stats_out[t] = {
            "docs": len(d["docs"]), "chunks": d["chunks"],
            "char_min": min(chars), "char_avg": round(sum(chars) / len(chars), 1),
            "char_max": max(chars), "over_420": sum(1 for c in chars if c > 420),
            "with_code": sum(1 for r in kept if r["doc_type"] == t and "```" in r["text"]),
        }
    with CHUNKS.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {
        "total_before": before, "total_after": len(kept), "modified": modified,
        "dropped": dict(dropped), "by_type": stats_out,
    }
    CLEAN_STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()