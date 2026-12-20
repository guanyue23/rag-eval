"""mh_chunk.py — MultiHop-RAG 语料切块（英文，句子边界，字符预算）

输入: data/multihop/corpus.json   (609 篇新闻)
输出: out/mh_chunks.jsonl         child chunk (>0 字符, <=MAX_CHARS 含前缀)
      out/mh_parents.jsonl        B1 用的 parent（相邻 child 拼成 ~2000 字符）
      out/mh_chunk_stats.json

设计:
  - 旧的 360/280/50 是给中文 bge-small (512 token) 定的；英文 360 字符只有约 60 词。
  - 官方 baseline: SentenceSplitter(256 token, overlap 25 token)，约 900-1100 字符。
  - 本脚本: MAX_CHARS=1000, OVERLAP=100, 句子边界; 每块前缀 title | source | date。
  - 有 583 道 temporal_query 要靠 published_at，所以日期写进前缀+元数据。
"""
from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "multihop"
CHUNKS = ROOT / "out" / "mh_chunks.jsonl"
PARENTS = ROOT / "out" / "mh_parents.jsonl"
STATS = ROOT / "out" / "mh_chunk_stats.json"

MAX_CHARS = 1000
OVERLAP = 100
PARENT_TARGET = 2000
PARENT_MAX = 2500

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'“”‘’(\[]?[A-Z0-9])")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def split_units(body: str) -> list[str]:
    """按段落 + 句子边界切成 unit。"""
    units: list[str] = []
    for para in str(body).splitlines():
        para = para.strip()
        if not para:
            continue
        for p in SENT_SPLIT.split(para):
            p = p.strip()
            if p:
                units.append(p)
    return units


def hard_split(s: str, limit: int) -> list[str]:
    out = []
    while len(s) > limit:
        cut = s.rfind(" ", 0, limit)
        if cut < limit // 2:
            cut = limit
        out.append(s[:cut].strip())
        s = s[cut:].strip()
    if s:
        out.append(s)
    return [x for x in out if x]


def chunk_units(units: list[str], budget: int) -> list[str]:
    """贪心装句子：下一句装不下就 flush，并带上一块末尾 <=OVERLAP 的句子当重叠。"""
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for u0 in units:
        parts = hard_split(u0, budget) if len(u0) > budget else [u0]
        for u in parts:
            if cur and cur_len + 1 + len(u) > budget:
                chunks.append(" ".join(cur))
                tail: list[str] = []
                t = 0
                for s in reversed(cur):
                    if t + len(s) + 1 <= OVERLAP:
                        tail.insert(0, s)
                        t += len(s) + 1
                    else:
                        break
                while tail and len(" ".join(tail)) + 1 + len(u) > budget:
                    tail.pop(0)
                cur = tail
                cur_len = len(" ".join(cur))
            if cur:
                cur_len += 1
            cur.append(u)
            cur_len += len(u)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def main() -> None:
    corpus = load_json(DATA / "corpus.json")
    questions = load_json(DATA / "questions.json")
    chunks: list[dict] = []
    parents: list[dict] = []

    for di, doc in enumerate(corpus):
        doc_id = f"d{di:03d}"
        title = str(doc.get("title") or "").strip()
        source = str(doc.get("source") or "").strip()
        date = str(doc.get("published_at") or "")[:10]
        prefix = f"{title} | {source} | {date}"
        budget = MAX_CHARS - len(prefix) - 1
        if budget < 300:
            budget = 300
        units = split_units(doc.get("body") or "")
        texts = chunk_units(units, budget)
        doc_chunks: list[dict] = []
        for ci, body in enumerate(texts):
            text = prefix + "\n" + body
            rec = {
                "id": f"{doc_id}_c{ci:03d}",
                "doc_id": doc_id,
                "doc_index": di,
                "chunk_index": ci,
                "text": text,
                "char_count": len(text),
                "title": title,
                "source": source,
                "published_at": str(doc.get("published_at") or ""),
                "category": str(doc.get("category") or ""),
                "url": str(doc.get("url") or ""),
                "author": doc.get("author"),
            }
            doc_chunks.append(rec)
            chunks.append(rec)

        # ---- B1 parent: 相邻 child 拼成 ~2000 字符（不是整篇文章） ----
        group: list[dict] = []
        glen = 0
        pidx = 0

        def finalize() -> None:
            nonlocal group, glen, pidx
            if not group:
                return
            pid = f"{doc_id}_p{pidx:02d}"
            ptext = "\n".join(c["text"] for c in group)
            parents.append({
                "id": pid, "doc_id": doc_id, "parent_index": pidx,
                "chunk_ids": [c["id"] for c in group],
                "char_count": len(ptext), "text": ptext,
                "title": title, "source": source,
                "published_at": str(doc.get("published_at") or ""),
                "url": str(doc.get("url") or ""),
            })
            for c in group:
                c["parent_id"] = pid
            pidx += 1
            group = []
            glen = 0

        for c in doc_chunks:
            if group and glen + len(c["text"]) + 1 > PARENT_MAX:
                finalize()
            group.append(c)
            glen += len(c["text"]) + 1
            if glen >= PARENT_TARGET:
                finalize()
        finalize()

    with CHUNKS.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    with PARENTS.open("w", encoding="utf-8") as fh:
        for p in parents:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    lens = [c["char_count"] for c in chunks]
    plens = [p["char_count"] for p in parents]
    stats = {
        "n_docs": len(corpus), "n_chunks": len(chunks), "n_parents": len(parents),
        "chunk_chars": {"min": min(lens), "avg": round(statistics.mean(lens), 1),
                        "median": statistics.median(lens), "max": max(lens)},
        "parent_chars": {"min": min(plens), "avg": round(statistics.mean(plens), 1),
                         "median": statistics.median(plens), "max": max(plens)},
        "params": {"MAX_CHARS": MAX_CHARS, "OVERLAP": OVERLAP,
                   "PARENT_TARGET": PARENT_TARGET, "PARENT_MAX": PARENT_MAX},
    }

    # ---- 用 evidence fact 的子串检查 gold 能不能落到 chunk 上 ----
    facts = []
    for q in questions:
        if q.get("question_type") == "null_query":
            continue
        for e in q.get("evidence_list") or []:
            facts.append(str(e.get("fact") or ""))
    alltext = "\n".join(c["text"] for c in chunks)
    # 逐条从全部 chunk 找（O(n^2) 但 6000 条 x 6000 行 ~ 可以接受）
    hit = sum(1 for f in facts if f and f in alltext)
    # 更严格：fact 必须完整出现在某一个 chunk 内部
    hit_one = sum(1 for f in facts if f and any(f in c["text"] for c in chunks))
    stats["gold_coverage"] = {
        "facts": len(facts), "found": hit_one,
        "found_alltext": hit,
        "not_found": len(facts) - hit_one,
    }
    STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
