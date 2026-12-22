"""Build the v2 final scenario data with human-reviewed rubric corrections.

The original final v1 dataset is never modified.  Only answer-check patterns
and two misplaced checks change; questions, gold cids, expected routes,
expected abstention and gap flags are copied exactly.  No model is called.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "data" / "cross_scenarios_v1_final.jsonl"
V2 = ROOT / "data" / "cross_scenarios_v1_final_evalfix_v2.jsonl"
V1_SHA = "427aa9c905f386082f44dd97d38ed914ad134d9dbe4bd59123208ef4cc1c76d6"

# Additions apply to checks with this name wherever they occur.  They encode
# accepted paraphrases confirmed against the saved answers; all old patterns
# are retained.  Two turns (both, and the misplaced news checks) are per-turn.
ADD_BY_CHECK_NAME = {
    "bias_lora_only": [r"仅训练\s*LoRA\s*(?:的\s*)?(?:bias|偏置)(?:参数)?"],
    "at_least_two": ["两个"],
    "low_diversity": ["表现力"],
    "error": [r"\berror\b"],
    "first_r": ["首次"],
    "faster": ["都快"],
    "repo": ["微软.*lora"],
}
REPLACE_BY_CHECK_NAME = {
    "usage_r_16": (r"\b16\b", r"(?<!\d)16(?!\d)"),
}

D6_T1_CHECKS = [
    {"name": "cuda", "any_regex": ["cuda"]},
    {"name": "cudnn", "any_regex": ["cudnn"]},
    {"name": "chips", "any_regex": ["chip|芯片"]},
]
D7_T1_CHECKS = [
    {"name": "cuda", "any_regex": ["cuda"]},
    {"name": "gpu", "any_regex": ["gpu|图形处理器"]},
    {"name": "revenue_4_6m", "any_regex": [r"460\s*万美元|4\.6\s*(?:million|m\b|百万)|4,?600,?000"]},
    {"name": "slowing", "any_regex": ["放缓|减速|趋缓|slow(?:ing|down)"]},
]


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def build(v1_threads):
    threads = copy.deepcopy(v1_threads)
    for th in threads:
        for turn in th["turns"]:
            exp = turn["expect"]
            key = th["thread_id"] + "." + turn["turn_id"]
            if key == "final_clear_21.t2":
                for chk in exp.get("checks") or []:
                    if chk["name"] == "both" and "同时使用" not in chk["any_regex"]:
                        chk["any_regex"].append("同时使用")
            if key == "final_br_D6.t1":
                assert exp["checks"][0]["name"] == "cuda" and exp["checks"][1]["name"] == "boom"
                exp["checks"] = copy.deepcopy(D6_T1_CHECKS)
            if key == "final_br_D7.t1":
                assert exp["checks"][0]["name"] == "cuda" and exp["checks"][1]["name"] == "boom"
                exp["checks"] = copy.deepcopy(D7_T1_CHECKS)
            for chk in exp.get("checks") or []:
                name = chk.get("name")
                for pat in ADD_BY_CHECK_NAME.get(name, []):
                    if pat not in chk["any_regex"]:
                        chk["any_regex"].append(pat)
                if name in REPLACE_BY_CHECK_NAME:
                    old, new = REPLACE_BY_CHECK_NAME[name]
                    chk["any_regex"] = [p.replace(old, new) if old in p else p for p in chk["any_regex"]]
    return threads


def inspect_diff(v1_threads, v2_threads):
    changes = []
    for a, b in zip(v1_threads, v2_threads):
        assert a["thread_id"] == b["thread_id"]
        for ta, tb in zip(a["turns"], b["turns"]):
            assert ta["turn_id"] == tb["turn_id"]
            if ta != tb:
                assert {**ta, "expect": {**ta["expect"], "checks": tb["expect"]["checks"]}} == tb
                changes.append({"key": a["thread_id"] + "." + ta["turn_id"],
                                "old_checks": ta["expect"].get("checks"),
                                "new_checks": tb["expect"].get("checks")})
    return changes


def main():
    raw = V1.read_bytes()
    assert _sha(raw) == V1_SHA, "frozen final v1 dataset changed"
    v1 = [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
    v2 = build(v1)
    changes = inspect_diff(v1, v2)
    text = "\n".join(json.dumps(x, ensure_ascii=False) for x in v2) + "\n"
    V2.write_text(text, encoding="utf-8", newline="\n")
    print("wrote", V2, "bytes", V2.stat().st_size, "sha256", _sha(V2.read_bytes()))
    print("changed turns", len(changes))
    for c in changes:
        print(c["key"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
