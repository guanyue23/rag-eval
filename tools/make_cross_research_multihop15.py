"""Build a deterministic 15-question MultiHop-RAG supplement for the cross-agent pilot.

Source: out/mh_b2_full.jsonl (2255 non-null MultiHop-RAG questions). Stratify by
question_type and take five each from inference / comparison / temporal with a
fixed seed. Null-type questions are already excluded by the B2 full result.
This script reads local files only: no API calls.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261221
PER_TYPE = 5
TYPES = ("inference_query", "comparison_query", "temporal_query")


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    original = json.loads((ROOT / "data" / "multihop" / "questions.json").read_text(encoding="utf-8"))
    b2 = _jsonl(ROOT / "out" / "mh_b2_full.jsonl")
    assert len(b2) == 2255, len(b2)
    by_qid = {r["qid"]: r for r in b2}
    groups = defaultdict(list)
    for rec in b2:
        groups[rec["question_type"]].append(rec["qid"])
    assert all(len(groups[t]) >= PER_TYPE for t in TYPES)
    rng = random.Random(SEED)
    chosen = []
    for t in TYPES:
        ids = sorted(groups[t])
        rng.shuffle(ids)
        chosen.extend(ids[:PER_TYPE])
    out = []
    manifest_rows = []
    for i, source_qid in enumerate(chosen, 1):
        rec = by_qid[source_qid]
        idx = int(source_qid[1:])
        orig = original[idx]
        assert orig["query"] == rec["question"], source_qid
        assert orig["question_type"] == rec["question_type"], source_qid
        facts = [str(e["fact"]) for e in orig.get("evidence_list") or [] if e.get("fact")]
        assert facts, source_qid
        qid = f"mhsp{i:02d}"
        out.append({
            "qid": qid,
            "category": rec["question_type"],
            "question": rec["question"],
            "required_collections": ["news"],
            "gold_by_collection": {},
            "checks": [],
            "expected_abstain": False,
            "evidence_facts": facts,
            "source_qid": source_qid,
            "source_index": idx,
            "source_gold_answer": rec.get("gold_answer", ""),
            "note": "MultiHop-RAG supplement for checking retrieval coverage and whether the gap loop ever triggers; evaluated only with mechanical substring coverage, not the author-written cross-research rubric.",
        })
        manifest_rows.append({"qid": qid, "source_qid": source_qid, "question_type": rec["question_type"],
                              "question": rec["question"], "n_facts": len(facts)})
    qp = ROOT / "data" / "cross_research_multihop15_questions.jsonl"
    qp.write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in out) + "\n", encoding="utf-8")
    manifest = {"seed": SEED, "source": "out/mh_b2_full.jsonl", "source_n": len(b2),
                "method": "original Python random.Random(seed).shuffle within each question_type; first 5 per type",
                "counts_by_type_in_source": {t: len(groups[t]) for t in TYPES},
                "n_selected": len(out), "selected": manifest_rows,
                "measurement": "coverage = fraction of source evidence_list fact strings appearing as exact substrings in evidence text; not a semantic-answer score"}
    (ROOT / "out" / "cross_research_multihop15_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("MULTIHOP15 SAMPLE", len(out), "seed", SEED)
    for row in manifest_rows:
        print(row["qid"], row["source_qid"], row["question_type"], "facts", row["n_facts"], "|", row["question"][:110].replace("\n", " "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())