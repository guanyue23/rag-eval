"""Offline schema and integrity checks for cross_scenarios_v1_dev (no models, no LLM API)."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "cross_scenarios_v1_dev.jsonl"
EXPECTED_SHA = "1acf4995536635f2bb5c475edbd4b32d2a1de8e7d029d3ab384118b52f0e0fff"
COLLECTIONS = ("book", "hetero", "news")
GROUP_THREADS = {
    "clear_reference": 3,
    "true_ambiguity": 3,
    "cross_turn_synthesis": 3,
    "parallel_two_source": 3,
    "bridge_two_source": 3,
    "three_source": 3,
    "gap_second_round": 3,
    "insufficient_abstain": 3,
}
GROUP_TURNS = {
    "clear_reference": 6,
    "true_ambiguity": 9,
    "cross_turn_synthesis": 7,
    "parallel_two_source": 6,
    "bridge_two_source": 6,
    "three_source": 6,
    "gap_second_round": 6,
    "insufficient_abstain": 6,
}


def load_chunk_ids() -> dict[str, set[str]]:
    out = {}
    for collection, name in (("book", "chunks.jsonl"), ("hetero", "hetero_chunks.jsonl"), ("news", "mh_chunks.jsonl")):
        ids = set()
        with (ROOT / "out" / name).open(encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                ids.add(str(row["id"]))
        out[collection] = ids
    return out


def main() -> int:
    raw = DATASET.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    assert got == EXPECTED_SHA, ("dataset hash changed", got)
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    assert len(rows) == 24, len(rows)
    assert sum(len(row["turns"]) for row in rows) == 52
    assert Counter(row["group"] for row in rows) == Counter(GROUP_THREADS)
    assert Counter(g for row in rows for _ in row["turns"] for g in [row["group"]]) == Counter(GROUP_TURNS)
    thread_ids = [row["thread_id"] for row in rows]
    assert len(thread_ids) == len(set(thread_ids)) == 24
    chunk_ids = load_chunk_ids()
    clarify = abstain = gap = 0
    seen_turn_ids = set()
    for row in rows:
        assert set(row) == {"thread_id", "group", "scenario", "turns"}
        assert row["group"] in GROUP_THREADS and row["scenario"].strip()
        assert 2 <= len(row["turns"]) <= 3
        for i, turn in enumerate(row["turns"]):
            assert set(turn) == {"turn_id", "message", "expect"}
            assert turn["turn_id"] == f"t{i + 1}"
            assert (row["thread_id"], turn["turn_id"]) not in seen_turn_ids
            seen_turn_ids.add((row["thread_id"], turn["turn_id"]))
            assert turn["message"].strip()
            e = turn["expect"]
            base = {"status", "route", "expected_abstain", "required_collections", "gold_cids", "checks"}
            extra = set(e) - base
            assert extra <= {"anchor_any", "clarification_any", "expect_gap"}, extra
            assert e["route"] in {"retrieve", "clarify"}
            assert e["route"] == ("clarify" if e["status"] == "needs_clarification" else "retrieve")
            assert isinstance(e["expected_abstain"], bool) and isinstance(e["checks"], list)
            for field in ("checks",):
                for c in e.get(field, []):
                    assert set(c) == {"name", "any_regex"} and c["name"]
                    assert isinstance(c["any_regex"], list) and c["any_regex"]
                    for pat in c["any_regex"]:
                        re.compile(pat)
            for field in ("anchor_any", "clarification_any"):
                for pat in e.get(field, []):
                    re.compile(pat)
            if e["route"] == "clarify":
                clarify += 1
                assert e["required_collections"] == [] and e["gold_cids"] == []
                assert not e["expected_abstain"] and e.get("clarification_any")
                assert not e.get("anchor_any") and not e.get("expect_gap")
            else:
                cols = e["required_collections"]
                assert cols and set(cols) <= set(COLLECTIONS) and len(cols) == len(set(cols))
                assert e["gold_cids"]
                for cid in e["gold_cids"]:
                    col, raw_id = cid.split(":", 1)
                    assert col in COLLECTIONS and col in cols
                    assert raw_id in chunk_ids[col], ("gold chunk not found", cid)
                abstain += int(e["expected_abstain"])
                gap += int(e.get("expect_gap", False))
                if e.get("expect_gap"):
                    assert i == 0
    assert (clarify, abstain, gap) == (3, 6, 3), (clarify, abstain, gap)
    print(f"DEV SCENARIO DATA TESTS PASSED: 24 threads / 52 turns / 8 groups, sha256={got}")
    print(f"clarify={clarify} abstain={abstain} gap_t1={gap} (no model load, no LLM API)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
