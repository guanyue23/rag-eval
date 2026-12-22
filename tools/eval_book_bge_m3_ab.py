"""Local-only 90-question single-factor A/B: bge-small-zh-v1.5 -> bge-m3 book index.

Our approved change is only the book retrieval encoder (same 698 chunks, BM25, RRF, reranker,
dedup, frozen LLM router/rewrite outputs). This script:
  1. replays the old six baselines from disk, without calling any API, and asserts they match
     the frozen result JSON (per-question top5 id order + summary);
  2. reruns the same six configs against out/book_embeddings_bge-m3.npy with m3 query vectors
     WITHOUT the bge-small Chinese query prefix;
  3. writes new result files only and a compact AB summary.

It blocks router._client and generate.build_client; missing cache entries abort before eval.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import bm25
import embed
import hybrid
import rewrite
import router

OUT = ROOT / "out"
RES = ROOT / "results"
QUESTIONS = ROOT / "eval" / "questions_v6.jsonl"
M3_EMB = OUT / "book_embeddings_bge-m3.npy"
M3_META = OUT / "book_embeddings_bge-m3.meta.json"
REWRITE_DUAL_CACHE = rewrite.CACHE_PATH.with_name("rewrite_cache_dual.json")
CORE = ("hit@1", "hit@3", "hit@5", "mrr@5", "coverage@5", "all_gold@5")

CONFIGS = [
    {"name": "A_route_hybrid", "base": "90q_A_route_hybrid.json", "new": "90q_m3_A_route_hybrid.json", "route": True, "rerank": False, "dedup": False, "router": False, "dual": False},
    {"name": "B_rerank_dedup", "base": "90q_B_rerank_dedup.json", "new": "90q_m3_B_rerank_dedup.json", "route": True, "rerank": True, "dedup": True, "router": False, "dual": False},
    {"name": "dual_norerank", "base": "90q_dual_norerank.json", "new": "90q_m3_dual_norerank.json", "route": False, "rerank": False, "dedup": False, "router": False, "dual": True},
    {"name": "dual_rerank_dedup", "base": "90q_dual_rerank_dedup.json", "new": "90q_m3_dual_rerank_dedup.json", "route": False, "rerank": True, "dedup": True, "router": False, "dual": True},
    {"name": "router_norerank", "base": "../out/eval_v6_router.json", "new": "../out/eval_v6_m3_router.json", "route": False, "rerank": False, "dedup": False, "router": True, "dual": False},
    {"name": "router_rerank_dedup", "base": "../out/eval_v6_router_rd.json", "new": "../out/eval_v6_m3_router_rd.json", "route": False, "rerank": True, "dedup": True, "router": True, "dual": False},
]


class M3QueryEncoder:
    """Same bge-m3 call convention as the existing hetero runtime: no QUERY_PREFIX."""

    def __init__(self, model_dir: Path, device: str):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(str(model_dir), device=device)
        self.model.max_seq_length = 512
        self.device = device
        self.cache: dict[str, np.ndarray] = {}

    def encode(self, texts: list[str], *, is_query: bool = True) -> np.ndarray:
        # is_query is accepted for API compatibility only. bge-m3 uses raw queries.
        for text in texts:
            if text in self.cache:
                continue
            v = self.model.encode([text], batch_size=1, normalize_embeddings=True,
                                  convert_to_numpy=True, show_progress_bar=False)[0]
            v = np.asarray(v, dtype=np.float32)
            if v.shape != (1024,) or not np.isfinite(v).all():
                raise RuntimeError(f"bad m3 query vector: {v.shape}")
            self.cache[text] = v
        return np.stack([self.cache[t] for t in texts], axis=0).astype(np.float32)


class ForbiddenAPI:
    @staticmethod
    def __call__(*args, **kwargs):
        raise RuntimeError("LLM API call blocked: this is a cache-only local evaluation")


def preflight_caches(questions: list[dict], router_on: bool, dual_on: bool) -> None:
    if router_on:
        cache = router.load_cache(router.CACHE_PATH)
        missing, invalid = [], []
        for q in questions:
            if router.regex_action(q["question"]) is not None:
                continue
            hit = cache.get(q["question"])
            if hit is None:
                missing.append(q["qid"])
            elif hit.get("action") not in router.LLM_ACTIONS:
                invalid.append(q["qid"])
        if missing or invalid:
            raise SystemExit(f"router cache is incomplete: missing={missing} invalid={invalid}")
    if dual_on:
        cache = rewrite.load_cache(REWRITE_DUAL_CACHE)
        missing = [q["qid"] for q in questions if q["question"] not in cache]
        if missing:
            raise SystemExit(f"dual rewrite cache is incomplete: missing={missing}")


def prepare(questions: list[dict], cfg: dict) -> list[dict]:
    rows = [dict(q) for q in questions]
    if cfg["router"]:
        rows = router.apply_router(rows, dry_run=True, verbose=False)
    if cfg["dual"] or cfg["router"]:
        rows = rewrite.apply_rewrite(rows, cache_path=REWRITE_DUAL_CACHE, dry_run=True,
                                     verbose=False, style="dual", gate=False)
    return rows


def diff_metrics(a: dict, b: dict) -> dict[str, float]:
    return {k: round(float(b[k]) - float(a[k]), 12) for k in CORE}


def validate_frozen(name: str, got: dict, frozen: dict) -> list[str]:
    problems: list[str] = []
    for k in CORE:
        if abs(float(got["summary"][k]) - float(frozen["summary"][k])) > 1e-10:
            problems.append(f"summary {k}: replay={got['summary'][k]} frozen={frozen['summary'][k]}")
    if got["summary"].get("n") != frozen["summary"].get("n"):
        problems.append("n differs")
    if len(got["results"]) != len(frozen["results"]):
        problems.append("result count differs")
    for old, new in zip(frozen["results"], got["results"]):
        oids = [x["id"] for x in old.get("top5", [])]
        nids = [x["id"] for x in new.get("top5", [])]
        if old["qid"] != new["qid"] or oids != nids:
            problems.append(f"{old['qid']} top5 ids: frozen={oids} replay={nids}")
        if old.get("hit_rank") != new.get("hit_rank"):
            problems.append(f"{old['qid']} hit_rank frozen={old.get('hit_rank')} replay={new.get('hit_rank')}")
    return problems


def changed_hits(old: dict, new: dict) -> dict:
    oh = {r["qid"]: r.get("hit_rank") for r in old["results"]}
    nh = {r["qid"]: r.get("hit_rank") for r in new["results"]}
    return {
        "hit@1_gain": sum(1 for q in oh if nh[q] == 1 and oh[q] != 1),
        "hit@1_loss": sum(1 for q in oh if oh[q] == 1 and nh[q] != 1),
        "hit@5_gain": sum(1 for q in oh if nh[q] is not None and oh[q] is None),
        "hit@5_loss": sum(1 for q in oh if oh[q] is not None and nh[q] is None),
        "top5_exact_same": sum(1 for o, n in zip(old["results"], new["results"]) if [t["id"] for t in o["top5"]] == [t["id"] for t in n["top5"]]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--no-old-replay", action="store_true")
    args = ap.parse_args()

    old_emb_hash = __import__("hashlib").sha256((OUT / "embeddings.npy").read_bytes()).hexdigest()
    if old_emb_hash != "673324a2c9dcd5cb382c81d4a689a5cd96c5a61e2411eadc14c5656e424d2c8c":
        raise SystemExit("old bge-small index hash changed; refusing comparison")
    if not M3_EMB.is_file():
        raise SystemExit("missing bge-m3 book embeddings; run tools/book_bge_m3_embeddings.py")
    meta = json.loads(M3_META.read_text(encoding="utf-8"))
    if meta["n_chunks"] != 698 or meta["dim"] != 1024:
        raise SystemExit("bad bge-m3 book embedding metadata")
    old_emb = np.load(OUT / "embeddings.npy", allow_pickle=False)
    m3_emb = np.load(M3_EMB, allow_pickle=False)
    if old_emb.shape != (698, 512) or m3_emb.shape != (698, 1024):
        raise SystemExit(f"bad shapes: old={old_emb.shape} m3={m3_emb.shape}")

    # Defensive blocks: any attempted API path fails instead of quietly spending money.
    router._client = ForbiddenAPI()
    import generate
    generate.build_client = ForbiddenAPI()

    questions = bm25.load_questions(QUESTIONS)
    if len(questions) != 90:
        raise SystemExit(f"expected 90 questions, got {len(questions)}")
    chunks, ids, _, sections = hybrid.load_index_data()  # old path only for chunks/sections; hashes guarded
    if len(chunks) != 698:
        raise SystemExit("bad chunk count")
    bm25_index = bm25.BM25Index(chunks)

    rerank_model = hybrid.load_reranker(hybrid.RERANK_MODEL_DIR, args.device) if not args.no_old_replay or any(c["rerank"] for c in CONFIGS if c["name"]) else None
    # Load lazily only if a config really reranks (always true here).
    if rerank_model is None:
        rerank_model = hybrid.load_reranker(hybrid.RERANK_MODEL_DIR, args.device)

    summary = {"n": 90, "embedding": {"old": "bge-small-zh-v1.5", "new": "BAAI/bge-m3"},
               "m3_meta": meta, "configs": {}}
    orig_encode = embed.encode_texts
    m3 = M3QueryEncoder(Path(meta["model_dir"]), args.device)
    t_all = time.perf_counter()

    for cfg in CONFIGS:
        name = cfg["name"]
        print(f"\n=== {name} ===", flush=True)
        base_path = (RES / cfg["base"]).resolve()
        new_path = (RES / cfg["new"]).resolve()
        frozen = json.loads(base_path.read_text(encoding="utf-8"))
        rows = prepare(questions, cfg)
        primary = [q["question"] for q in rows]
        dual_texts = [q.get("search_text") or q["question"] for q in rows] if (cfg["dual"] or cfg["router"]) else None
        dual_terms = [q.get("dual_terms", "") for q in rows] if (cfg["dual"] or cfg["router"]) else None
        actions = [q["router_action"] for q in rows] if cfg["router"] else None

        def run(enc, emb):
            nonlocal rerank_model
            qvecs = enc(primary, is_query=True)
            embed.encode_texts = enc
            try:
                payload, _ = hybrid.evaluate(
                    chunks, ids, emb, sections, rows, qvecs, bm25_index,
                    fusion="rrf", route=cfg["route"], rerank_model=rerank_model if cfg["rerank"] else None,
                    rerank_in=hybrid.RERANK_TOP_IN, dedup=cfg["dedup"],
                    dual_texts=dual_texts, dual_terms=dual_terms, actions=actions,
                )
            finally:
                embed.encode_texts = orig_encode
            return payload

        t0 = time.perf_counter()
        old_got = None if args.no_old_replay else run(orig_encode, old_emb)
        old_elapsed = time.perf_counter() - t0
        if old_got is not None:
            problems = validate_frozen(name, old_got, frozen)
            if problems:
                print("BASELINE REPLAY MISMATCH:")
                for p in problems[:30]:
                    print("  ", p)
                raise SystemExit(1)
            print("old replay MATCHES frozen (summary, top5 ids, hit_rank)", flush=True)
        t1 = time.perf_counter()
        new_got = run(m3.encode, m3_emb)
        new_elapsed = time.perf_counter() - t1
        if new_path == base_path or new_path.resolve() in {p.resolve() for p in (OUT / 'eval_v6_router.json', OUT / 'eval_v6_router_rd.json')}:
            raise SystemExit("refusing to overwrite frozen baseline")
        new_path.parent.mkdir(parents=True, exist_ok=True)
        new_path.write_text(json.dumps(new_got, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        bs = frozen["summary"] if args.no_old_replay else old_got["summary"]
        ns = new_got["summary"]
        print("old", {k: round(bs[k], 4) for k in CORE}, flush=True)
        print("new", {k: round(ns[k], 4) for k in CORE}, flush=True)
        print("delta", {k: round(ns[k] - bs[k], 4) for k in CORE}, flush=True)
        item = {
            "name": name, "old_file": str(base_path), "new_file": str(new_path),
            "old": {k: bs[k] for k in CORE}, "new": {k: ns[k] for k in CORE},
            "delta": diff_metrics(bs, ns), "hit_changes": changed_hits(frozen if args.no_old_replay else old_got, new_got),
            "old_elapsed_s": round(old_elapsed, 2), "new_elapsed_s": round(new_elapsed, 2),
            "by_type_old": bs.get("by_type"), "by_type_new": ns.get("by_type"),
        }
        summary["configs"][name] = item

    winner = summary["configs"]["router_rerank_dedup"]
    summary["acceptance"] = {
        "criterion": "current best config (router+rerank+dedup) must not be below old on any of the six metrics",
        "pass_nonregression": all(float(winner["new"][k]) >= float(winner["old"][k]) - 1e-12 for k in CORE),
        "winner_old": winner["old"], "winner_new": winner["new"],
    }
    summary["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)
    summary["api_calls"] = 0
    summary["query_encoder"] = "bge-m3 raw query, no prefix, max_seq_length=512, batch_size=1 per unique text"
    out_summary = RES / "90q_m3_ab_summary.json"
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\nACCEPTANCE", json.dumps(summary["acceptance"], ensure_ascii=False))
    print("WROTE", out_summary)


if __name__ == "__main__":
    main()
