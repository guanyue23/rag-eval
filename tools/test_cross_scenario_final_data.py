"""Offline schema and integrity checks for cross_scenarios_v1_final (no model, no LLM API)."""
from __future__ import annotations
import hashlib, json, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "cross_scenarios_v1_final.jsonl"
EXPECTED_SHA = "427aa9c905f386082f44dd97d38ed914ad134d9dbe4bd59123208ef4cc1c76d6"
# User m07609 had these English-term Chinese gloss parentheticals removed from message fields.
GLOSS_PARENTHETICALS = {
    "计费片段", "键值缓存", "显卡", "分组查询注意力", "批次", "分词器", "注意",
    "恒等变换", "涨势", "用法", "排序缩放 LoRA", "合并并卸载", "初始化",
    "关闭默认初始化", "双重量化", "分块与重算", "perplexity", "引言",
    "推测解码", "配置字段表", "英伟达", "热潮", "一家模型审计公司",
}
COLLECTIONS = ("book", "hetero", "news")
GROUP_ORDER = ("clear_reference", "true_ambiguity", "cross_turn_synthesis", "parallel_two_source", "bridge_two_source", "three_source", "gap_second_round", "insufficient_abstain")
GROUP_THREADS = {g: 35 for g in GROUP_ORDER}
GROUP_TURNS = {"clear_reference":70, "true_ambiguity":105, "cross_turn_synthesis":70, "parallel_two_source":70, "bridge_two_source":70, "three_source":70, "gap_second_round":70, "insufficient_abstain":70}

def load_chunk_ids():
    out = {}
    for col, name in (("book", "chunks.jsonl"), ("hetero", "hetero_chunks.jsonl"), ("news", "mh_chunks.jsonl")):
        with (ROOT / "out" / name).open(encoding="utf-8") as fh:
            out[col] = {str(json.loads(line)["id"]) for line in fh if line.strip()}
    return out

def main():
    raw = DATASET.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    assert got == EXPECTED_SHA, ("dataset hash changed", got)
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    assert len(rows) == 280
    assert sum(len(row["turns"]) for row in rows) == 595
    assert Counter(row["group"] for row in rows) == Counter(GROUP_THREADS)
    assert Counter({g: sum(len(r["turns"]) for r in rows if r["group"] == g) for g in GROUP_ORDER}) == Counter(GROUP_TURNS)
    assert len({row["thread_id"] for row in rows}) == 280
    chunks = load_chunk_ids()
    counts = Counter()
    seen = set()
    for row in rows:
        assert set(row) == {"thread_id", "group", "scenario", "turns"}
        g = row["group"]
        assert g in GROUP_THREADS and row["scenario"].strip()
        assert len(row["turns"]) == (3 if g == "true_ambiguity" else 2)
        for i, turn in enumerate(row["turns"]):
            assert set(turn) == {"turn_id", "message", "expect"}
            assert turn["turn_id"] == f"t{i+1}"
            assert (row["thread_id"], turn["turn_id"]) not in seen
            seen.add((row["thread_id"], turn["turn_id"]))
            assert turn["message"].strip() and "并简述" not in turn["message"]
            parens = re.findall(r"（([^）]+)）", turn["message"])
            assert not (set(parens) & GLOSS_PARENTHETICALS), ("gloss parenthesis remains", row["thread_id"], turn["turn_id"])
            e = turn["expect"]
            base = {"status", "route", "expected_abstain", "required_collections", "gold_cids", "checks"}
            assert set(e) - base <= {"anchor_any", "clarification_any", "expect_gap"}
            assert e["route"] in {"retrieve", "clarify"}
            assert (e["status"] == "needs_clarification") == (e["route"] == "clarify")
            assert isinstance(e["expected_abstain"], bool) and isinstance(e["checks"], list)
            for c in e["checks"]:
                assert set(c) == {"name", "any_regex"} and c["name"] and c["any_regex"]
                for pat in c["any_regex"]: re.compile(pat)
            for field in ("anchor_any", "clarification_any"):
                for pat in e.get(field, []): re.compile(pat)
            counts[e["route"]] += 1
            if e["route"] == "clarify":
                assert g == "true_ambiguity" and i == 1
                assert e["required_collections"] == [] and e["gold_cids"] == [] and e["clarification_any"]
                assert not e["expected_abstain"] and not e.get("anchor_any") and not e.get("expect_gap")
            else:
                cols = e["required_collections"]
                assert cols and set(cols) <= set(COLLECTIONS) and len(cols) == len(set(cols)) and e["gold_cids"]
                for cid in e["gold_cids"]:
                    col, rid = cid.split(":", 1)
                    assert col in cols and rid in chunks[col], ("bad gold", cid)
                if e["expected_abstain"]:
                    counts["abstain"] += 1
                    assert g == "insufficient_abstain" and not e["checks"] and not e.get("anchor_any")
                if e.get("expect_gap"):
                    counts["gap"] += 1
                    assert g == "gap_second_round" and i == 0 and not e["expected_abstain"]
    assert counts["clarify"] == 35 and counts["abstain"] == 70 and counts["gap"] == 35, counts
    assert sum(counts[k] for k in ("retrieve", "clarify")) == 595
    assert sum(1 for r in rows if r["group"] == "true_ambiguity" for e in [r["turns"][1]["expect"]] if e["route"] == "clarify") == 35
    assert all(t["expect"]["route"] == "clarify" for r in rows if r["group"] == "true_ambiguity" for t in [r["turns"][1]])
    assert all(t["expect"]["expected_abstain"] for r in rows if r["group"] == "insufficient_abstain" for t in r["turns"])
    assert all(t["expect"].get("expect_gap") for r in rows if r["group"] == "gap_second_round" for t in [r["turns"][0]])
    print(f"FINAL SCENARIO DATA TESTS PASSED: 280 threads / 595 turns / 8 groups, sha256={got}")
    print(f"clarify={counts['clarify']} abstain={counts['abstain']} gap_t1={counts['gap']} bytes={len(raw)} (no model load, no LLM API)")
    return 0

if __name__ == "__main__": sys.exit(main())
