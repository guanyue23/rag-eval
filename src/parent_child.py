"""small-to-big（父子块）: 用子块检索，命中后把其所属的整个父节作为上下文。

约定：父节 = (doc_id, section) 完全相同的一组 chunk（section 是标题路径，
不能只用 section 名，不同文档会有同名 Abstract）。父节内按 chunk_index 排序。
本模块只做“展开”，不改检索、不改排名、不算分。
"""
from __future__ import annotations


def parent_key(chunk: dict) -> tuple[str, str]:
    return (str(chunk.get("doc_id") or ""), str(chunk.get("section") or ""))


def index_parents(chunks: list[dict]) -> dict[tuple[str, str], list[dict]]:
    """(doc_id, section) -> 该父节的全部 chunk（按 chunk_index 升序）。"""
    groups: dict[tuple[str, str], list[dict]] = {}
    for chunk in chunks:
        groups.setdefault(parent_key(chunk), []).append(chunk)
    for group in groups.values():
        group.sort(key=lambda c: int(c.get("chunk_index") or 0))
    return groups


def expand_to_parents(
    top_chunks: list[dict],
    parent_index: dict[tuple[str, str], list[dict]],
) -> list[dict]:
    """把 top5 子块展开成去重后的父节列表（按子块名次出现的顺序）。

    返回每条：doc_id / section / chunk_ids / char_count / text。
    同一个父节只出现一次。
    """
    picked: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for chunk in top_chunks:
        key = parent_key(chunk)
        if key in seen:
            continue
        seen.add(key)
        kids = parent_index.get(key, [chunk])
        picked.append({
            "doc_id": key[0],
            "section": key[1],
            "chunk_ids": [str(k["id"]) for k in kids],
            "char_count": sum(len(str(k.get("text") or "")) for k in kids),
            "text": "\n\n".join(str(k.get("text") or "") for k in kids),
        })
    return picked


def expanded_ids(parents: list[dict]) -> set[str]:
    """父节展开后覆盖到的全部 chunk id。"""
    return {cid for p in parents for cid in p["chunk_ids"]}
