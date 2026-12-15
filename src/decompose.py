"""复合问题判定与分解：只为 comparison 生成子查询。

设计边界（诚实版）：
- comparison：按"和/与/跟"拆出两个实体，各生成一条定义型子查询。
- aggregation：题面里的实体是"哪几种"，必须先拿到目录才知道拆什么，
  静态模板拆不出来，因此这里不处理，回落到基线配置（在评测里会按类型单独看）。
"""
from __future__ import annotations

import re

COMPARE_SEP = re.compile(r"(和|与|跟|vs\.?|VS)")
AGG_HINT = re.compile(r"(有哪几种|哪几种|几种|哪些|分别是什么)")
BOUNDARY = re.compile(r"[在的都分别，,。；;能会]")
LEADING = re.compile(r"^(?:书里|书上|这一章|本章|这章|那个|请问)[,，\s]*")
TRAILING = re.compile(r"(?:分别|都|各自)$")
SECTION_NO = re.compile(r"\d+\.\d+")
NOT_ENTITY = re.compile(r"(什么|怎么|哪|关系|讲|做|吗|呢|吧|如何|为什么)")


def is_compare(question: str) -> bool:
    return bool(COMPARE_SEP.search(question))


def is_aggregation(question: str) -> bool:
    return bool(AGG_HINT.search(question))


def is_compound(question: str) -> bool:
    return is_compare(question) or is_aggregation(question)


def split_entities(question: str) -> list[str]:
    """从"A 和 B 有什么区别"里切出 A、B；失败返回空列表。"""
    q = LEADING.sub("", question.strip())
    if SECTION_NO.search(q):
        return []  # "6.1.1 那节讲了什么…和…有什么关系" 这类不是实体对比
    parts = COMPARE_SEP.split(q, maxsplit=1)
    if len(parts) < 3:
        return []
    left = TRAILING.sub("", parts[0].strip())
    right = parts[2].strip()
    m = BOUNDARY.search(right)
    if m:
        right = right[: m.start()]
    right = TRAILING.sub("", right.strip())
    ents = [x.strip() for x in (left, right) if x.strip()]
    if len(ents) != 2 or any(len(e) > 20 for e in ents):
        return []
    if any(NOT_ENTITY.search(e) for e in ents):
        return []
    return ents


def build_subqueries(question: str) -> list[str]:
    """给 comparison 生成两条定义型子查询；其它类型返回空列表。"""
    ents = split_entities(question)
    if len(ents) != 2:
        return []
    return [f"{e} 是什么" for e in ents]
