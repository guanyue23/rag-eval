"""Zero-API regression checks for cross_scenarios_v1_dev_v2 corrected expectations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import evaluate_cross_scenarios as ev  # noqa: E402
from run_cross_scenarios import validate_dataset  # noqa: E402

V1 = ROOT / "data" / "cross_scenarios_v1_dev.jsonl"
V2 = ROOT / "data" / "cross_scenarios_v1_dev_v2.jsonl"
RESULTS = ROOT / "out" / "cross_scenarios_v1_dev_results.jsonl"
SUMMARY = ROOT / "out" / "cross_scenarios_v1_dev_v2_rescore_summary.json"
V1_SHA = "1acf4995536635f2bb5c475edbd4b32d2a1de8e7d029d3ab384118b52f0e0fff"
V2_SHA = "0315794ae50728a8ff4e0620f773ae151fe17d393c110128dabc6e04fdf74137"
RESULT_SHA = "7d9935ea14fb2016e80041b72cc38abc1eb3176a7b1849398ff2f8c1af394c8c"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    assert sha(V1) == V1_SHA, "frozen v1 dataset changed"
    assert sha(V2) == V2_SHA, "unexpected v2 dataset"
    assert sha(RESULTS) == RESULT_SHA, "paid result rows changed"
    v1, v2 = ev.load_jsonl(V1), ev.load_jsonl(V2)
    assert validate_dataset(v2)["n_threads"] == 24
    old = {(th["thread_id"], t["turn_id"]): t for th in v1 for t in th["turns"]}
    new = {(th["thread_id"], t["turn_id"]): t for th in v2 for t in th["turns"]}
    assert old.keys() == new.keys() and len(new) == 52
    changed = sorted(key for key in old if old[key] != new[key])
    assert changed == [
        ("dev_abstain_02", "t2"), ("dev_parallel_02", "t1"),
        ("dev_three_02", "t2"), ("dev_three_03", "t2"),
    ], changed
    p = new[("dev_parallel_02", "t1")]["expect"]
    bias = next(c for c in p["checks"] if c["name"] == "bias_lora_only")
    assert bias["any_regex"][1] == r"仅训练\s*LoRA\s*偏置(?:参数)?"
    assert ev._regex_any(bias["any_regex"], "可取 none、all 或仅训练 LoRA 偏置参数")
    z = new[("dev_three_03", "t2")]["expect"]
    zm = next(c for c in z["checks"] if c["name"] == "b_zero")
    assert ev._regex_any(zm["any_regex"], "将权重 B 设为 0")
    assert not ev._regex_any(zm["any_regex"], "将权重 B 设为 10")
    assert "news:d054_c002" in old[("dev_three_02", "t2")]["expect"]["gold_cids"]
    assert "news:d054_c002" not in new[("dev_three_02", "t2")]["expect"]["gold_cids"]
    assert "news:d054_c002" in new[("dev_bridge_02", "t1")]["expect"]["gold_cids"]
    assert "并简述" in old[("dev_abstain_02", "t2")]["message"]
    assert "并简述" not in new[("dev_abstain_02", "t2")]["message"]
    # Offline rescore of the SAME paid output rows: no model, no new result rows.
    rows = ev.load_jsonl(RESULTS)
    e1, e2 = ev.evaluate(rows, v1), ev.evaluate(rows, v2)
    a, b = e1["overall"], e2["overall"]
    assert (a["n_turns_base_pass"], a["n_turns_full_pass"]) == (45, 41)
    assert (b["n_turns_base_pass"], b["n_turns_full_pass"]) == (47, 44)
    assert (a["n_threads_base_pass"], a["n_threads_full_pass"]) == (18, 16)
    assert (b["n_threads_base_pass"], b["n_threads_full_pass"]) == (20, 19)
    t1 = {t["thread_id"] + "." + t["turn_id"]: t for t in e1["turns"]}
    t2 = {t["thread_id"] + "." + t["turn_id"]: t for t in e2["turns"]}
    moved = sorted(k for k in t1 if t1[k]["full_pass"] != t2[k]["full_pass"])
    assert moved == ["dev_parallel_02.t1", "dev_three_02.t2", "dev_three_03.t2"], moved
    assert all(t2[k]["full_pass"] for k in moved)
    assert not t2["dev_abstain_02.t2"]["base_pass"], "corrected wording was not sent to a model"
    saved = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert saved == e2, "saved corrected summary differs from offline recomputation"
    print("V2 CORRECTED-EXPECTATION TESTS PASSED: 4 changed turns only; 45/52->47/52 base, 41/52->44/52 full on the same saved rows; no API")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
