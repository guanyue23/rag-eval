"""Draw a reproducible B2-parent stratified sample: 100 items per MultiHop question type."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261220
PER_TYPE = 100
QUESTION_TYPES = ("inference_query", "comparison_query", "temporal_query")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", default=str(ROOT / "out" / "mh_b2_full.jsonl"))
    ap.add_argument("--qids-out", default=str(ROOT / "out" / "mh_b2_strat100_qids.json"))
    ap.add_argument("--manifest-out", default=str(ROOT / "out" / "mh_b2_strat100_manifest.json"))
    args = ap.parse_args()

    rows = [json.loads(line) for line in Path(args.full).read_text(encoding="utf-8").splitlines() if line.strip()]
    by_type = {}
    for r in rows:
        by_type.setdefault(r["question_type"], []).append(r["qid"])
    expected = {"inference_query": 816, "comparison_query": 856, "temporal_query": 583}
    if Counter(r["question_type"] for r in rows) != expected:
        raise SystemExit("source counts changed; refusing to sample")

    rng = random.Random(SEED)
    picked = []
    picked_by_type = {}
    for typ in QUESTION_TYPES:
        pool = sorted(by_type[typ])
        drawn = rng.sample(pool, PER_TYPE)
        picked_by_type[typ] = sorted(drawn)
        picked.extend(drawn)
    picked.sort()
    if len(picked) != 300 or len(set(picked)) != 300:
        raise SystemExit("sample is not exactly 300 unique qids")

    Path(args.qids_out).write_text(json.dumps(picked, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "seed": SEED,
        "method": "for each question_type in fixed order: sorted qids -> random.Random(seed).sample(pool, 100); final qids sorted",
        "source": str(Path(args.full)),
        "source_n": len(rows),
        "n": len(picked),
        "by_type_n": {k: len(v) for k, v in picked_by_type.items()},
        "qids_file": str(Path(args.qids_out)),
        "qids_sha256": hashlib.sha256(("\n".join(picked) + "\n").encode("utf-8")).hexdigest(),
    }
    Path(args.manifest_out).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"n": len(picked), "by_type": {k: len(v) for k, v in picked_by_type.items()}, "seed": SEED}, ensure_ascii=False))


if __name__ == "__main__":
    main()