"""No-API invariants for the frozen Chat Gateway multiturn v3 dataset.

Run: .venv/Scripts/python.exe -B tools/test_chat_pilot_v3_data.py
This reads local JSON/JSONL only; it never imports the runtime or calls an LLM.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

VALID_SHA = "1d7b02d864f8df5e362bb5f56ef57736a05e8d26c4ad175fe7009ddff402f144"
V2_SHA = "6eb5ce60ad937624a8d353fdc9bb624828f7ca6e5563be1a40a72d8a2d51869c"
V1_SHA = "a34628d7e221d7f05f60a785c4c756a59cc7164c0f831adc559eb40d2a4e1dc7"


def load(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha_ok(path, expected):
    actual = digest(path)
    assert actual == expected, (str(path), actual, expected)
    print("sha256 OK:", path.name)


def main():
    data = ROOT / "data"
    v3p = data / "chat_pilot_multiturn_v3.jsonl"
    v2p = data / "chat_pilot_multiturn_v2.jsonl"
    v1p = data / "chat_pilot_multiturn.jsonl"
    sha_ok(v3p, VALID_SHA)
    sha_ok(v2p, V2_SHA)
    sha_ok(v1p, V1_SHA)
    v3, v2, v1 = load(v3p), load(v2p), load(v1p)
    assert len(v3) == 11 and sum(len(t["turns"]) for t in v3) == 27
    assert sum(len(t["turns"]) for t in v2) == 27 and len(v1) == 11
    groups = {g: sum(t["group"] == g for t in v3) for g in ("clear_reference", "truly_ambiguous", "cross_turn")}
    assert groups == {"clear_reference": 6, "truly_ambiguous": 3, "cross_turn": 2}, groups
    # Same ids, group order, message/expect except exactly two turns; scenario strings may change.
    changed = []
    for old, new in zip(v2, v3):
        assert old["thread_id"] == new["thread_id"] and old["group"] == new["group"]
        assert len(old["turns"]) == len(new["turns"])
        assert old["scenario"] == new["scenario"] or old["thread_id"] in ("mt_c02", "mt_c05")
        for a, b in zip(old["turns"], new["turns"]):
            assert a["turn_id"] == b["turn_id"]
            if a["message"] != b["message"]:
                changed.append((new["thread_id"], b["turn_id"], a["message"], b["message"]))
            assert a["expect"] == b["expect"], (new["thread_id"], b["turn_id"])
    assert [(x[0], x[1]) for x in changed] == [("mt_c02", "t2"), ("mt_c05", "t1")], changed
    by_id = {t["thread_id"]: t for t in v3}
    assert by_id["mt_c02"]["turns"][1]["message"] == "LoRA 文档的 Usage 示例里，那 r 呢？"
    assert by_id["mt_c05"]["turns"][1]["message"] == "它主要用来消除哪种延迟？"
    t1 = by_id["mt_c05"]["turns"][0]["message"]
    assert "merge_and_unload" in t1 and "merge_adapter" in t1 and "哪个不会" in t1
    design = json.loads((data / "chat_pilot_multiturn_design_v3.json").read_text(encoding="utf-8"))
    assert design["v3_sha256"] == VALID_SHA and design["derived_from_v1_sha256"] == V1_SHA
    assert design["derived_from"].find(V2_SHA) != -1
    assert [(x["thread_id"], x["turn_id"]) for x in design["change_log"]] == [("mt_c02", "t2"), ("mt_c05", "t1")]
    for x in design["change_log"]:
        assert x["before"] != x["after"]
    assert len(design["unchanged_threads"]) == 9
    print("PASS v3 data invariants: 11 threads / 27 turns; exactly 2 user-turn edits; checks unchanged; v1/v2 hashes intact (no LLM API)")


if __name__ == "__main__":
    main()
