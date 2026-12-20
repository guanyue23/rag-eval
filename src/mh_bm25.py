"""mh_bm25.py — MultiHop-RAG 的英文 BM25 索引（jieba → 英文正则分词）

和旧 bm25.py 的差别:
  - 分词: 不用 jieba; 英文/数字正则 (保留带撇号的词) + 小写 + 英文停用词
  - 索引: 倒排 posting list（每 term 只碰有该 term 的文档），2556 个 query 才跑得动
  - 其余公式不变: idf = ln(1 + (N-df+0.5)/(df+0.5)), k1=1.2, b=0.75
  - search() 的返回形态与旧 bm25.BM25Index 一致 -> 可直接交给 hybrid.build_candidates
"""
from __future__ import annotations

import math
import re
from collections import defaultdict

TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?")

STOPWORDS = frozenset("""
a about above after again against all am an and any are aren't as at be because been before being below between both but by can't cannot could couldn't did didn't do does doesn't doing don't down during each few for from further had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers herself him himself his how how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most mustn't my myself no nor not of off on once only or other ought our ours ourselves out over own same shan't she she'd she'll she's should shouldn't so some such than that that's the their theirs them themselves then there there's these they they'd they'll they're they've this those through to too under until up very was wasn't we we'd we'll we're we've were weren't what what's when when's where where's which while who who's whom why why's with won't would wouldn't you you'd you'll you're you've your yours yourself yourselves
""".split())


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for tok in TOKEN_RE.findall(str(text or "")):
        t = tok.lower().replace("’", "'")
        if t in STOPWORDS:
            continue
        out.append(t)
    return out


class BM25Index:
    def __init__(self, chunks: list[dict], k1: float = 1.2, b: float = 0.75):
        self.chunk_ids = [str(c["id"]) for c in chunks]
        self.sections = [str(c.get("section") or c.get("title") or "") for c in chunks]
        self.k1 = k1
        self.b = b
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, c in enumerate(chunks):
            toks = tokenize(c["text"])
            self.doc_len.append(len(toks))
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            for t, f in tf.items():
                self.postings[t].append((i, f))
        self.N = len(chunks)
        self.avgdl = sum(self.doc_len) / max(1, self.N)
        self._idf: dict[str, float] = {}

    def idf(self, term: str) -> float:
        v = self._idf.get(term)
        if v is None:
            df = len(self.postings.get(term, ()))
            v = math.log(1.0 + (self.N - df + 0.5) / (df + 0.5))
            self._idf[term] = v
        return v

    def search(self, query: str, top_k: int = 20) -> list[tuple[str, str, float]]:
        qterms = list(dict.fromkeys(tokenize(query)))
        scores: dict[int, float] = defaultdict(float)
        k1, b = self.k1, self.b
        for term in qterms:
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf(term)
            for i, f in plist:
                dl = self.doc_len[i]
                denom = f + k1 * (1.0 - b + b * dl / self.avgdl)
                scores[i] += idf * f * (k1 + 1.0) / denom
        best = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return [(self.chunk_ids[i], self.sections[i], s) for i, s in best]
