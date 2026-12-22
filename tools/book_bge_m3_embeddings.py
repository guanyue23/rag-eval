"""Rebuild the book index with bge-m3 (698 docs, no LLM API, new files only).

This is the approved single-factor embedding swap validation for the textbook used by the
book RAG path. It reads out/chunks.jsonl exactly (order and ids cross-checked against
out/chunk_ids.json) and writes a NEW out/book_embeddings_bge-m3.npy, leaving the old
bge-small embeddings.npy untouched. Queries are NOT encoded here.

Run: python tools/book_bge_m3_embeddings.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
DEFAULT_MODEL = Path(os.environ.get("RAG_EVAL_BGE_M3_DIR", r"D:/DSH-data/workspace_history_chat/models/bge-m3"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Build bge-m3 book document embeddings (no API)")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out", type=Path, default=OUT / "book_embeddings_bge-m3.npy")
    ap.add_argument("--meta", type=Path, default=OUT / "book_embeddings_bge-m3.meta.json")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    if args.out.resolve() == (OUT / "embeddings.npy").resolve():
        raise SystemExit("refusing to overwrite the frozen bge-small index")
    if not args.model_dir.is_dir():
        raise SystemExit(f"bge-m3 model dir not found: {args.model_dir}")

    os.environ["HF_HUB_OFFLINE"] = "1"  # before importing sentence_transformers / huggingface
    import torch
    from sentence_transformers import SentenceTransformer

    chunks = [json.loads(line) for line in (OUT / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [str(x) for x in json.loads((OUT / "chunk_ids.json").read_text(encoding="utf-8"))]
    if not (len(chunks) == len(ids) == 698):
        raise SystemExit(f"unexpected book corpus shape: chunks={len(chunks)} ids={len(ids)} (expected 698)")
    chunk_ids = [str(c["id"]) for c in chunks]
    if chunk_ids != ids:
        raise SystemExit("chunks.jsonl order != chunk_ids.json; refusing to mismap vectors")
    texts = [str(c["text"]) for c in chunks]
    if any(not t.strip() for t in texts):
        raise SystemExit("empty chunk text")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    model = SentenceTransformer(str(args.model_dir), device=device)
    model.max_seq_length = 512
    emb = model.encode(
        texts,
        batch_size=args.batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    emb = np.asarray(emb, dtype=np.float32)
    elapsed = time.perf_counter() - t0
    if emb.ndim != 2 or emb.shape != (len(chunks), 1024):
        raise SystemExit(f"unexpected bge-m3 embedding shape: {emb.shape}")
    if not np.isfinite(emb).all():
        raise SystemExit("non-finite embedding values")
    norms = np.linalg.norm(emb, axis=1)
    if float(norms.min()) < 0.999 or float(norms.max()) > 1.001:
        raise SystemExit(f"unnormalized vectors: min={norms.min()} max={norms.max()}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    with tmp.open("wb") as fh:
        np.save(fh, emb, allow_pickle=False)
    os.replace(tmp, args.out)

    meta = {
        "model_dir": str(args.model_dir),
        "model_name": "BAAI/bge-m3",
        "device": device,
        "max_seq_length": 512,
        "batch_size": args.batch_size,
        "normalize_embeddings": True,
        "n_chunks": len(chunks),
        "dim": int(emb.shape[1]),
        "dtype": str(emb.dtype),
        "l2_norm_min": float(norms.min()),
        "l2_norm_max": float(norms.max()),
        "l2_norm_mean": float(norms.mean()),
        "elapsed_s": round(elapsed, 3),
        "cuda_peak_mem_mb": round(torch.cuda.max_memory_allocated() / 1048576, 1) if device == "cuda" else None,
        "chunks_sha256": sha256(OUT / "chunks.jsonl"),
        "chunk_ids_sha256": sha256(OUT / "chunk_ids.json"),
        "old_small_embeddings_sha256": sha256(OUT / "embeddings.npy"),
        "vectors_sha256": sha256(args.out),
        "note": "document embeddings only, no QUERY_PREFIX; old bge-small index preserved",
    }
    args.meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"SAVED {args.out}  shape={emb.shape}  dim={emb.shape[1]}  elapsed={elapsed:.1f}s")


if __name__ == "__main__":
    main()
