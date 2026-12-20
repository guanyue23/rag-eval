"""mh_embed.py — 用 bge-m3 编码 MultiHop-RAG 的 chunks 与 2556 个问题.

输出:
  out/mh_embeddings.npy   (8198 x 1024 float32, L2 normalized)
  out/mh_qvecs.npy        (2556 x 1024 float32, 与 questions.json 原顺序一一对应)
  out/mh_embed_meta.json

环境: D:/anaconda/envs/minimind/python.exe (torch + sentence-transformers)
用法: python src/mh_embed.py [--batch 8] [--max-seq 512]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
CHUNKS = OUT / "mh_chunks.jsonl"
QUESTIONS = ROOT / "data" / "multihop" / "questions.json"
DEFAULT_M3 = Path(os.environ.get("RAG_EVAL_BGE_M3_DIR", r"D:/DSH-data/workspace_history_chat/models/bge-m3"))


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(DEFAULT_M3))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-seq", type=int, default=512)
    ap.add_argument("--skip-docs", action="store_true")
    ap.add_argument("--skip-queries", action="store_true")
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    chunks = load_jsonl(CHUNKS)
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    print("chunks", len(chunks), "questions", len(questions), flush=True)

    import torch
    from sentence_transformers import SentenceTransformer

    print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)
    t0 = time.time()
    model = SentenceTransformer(args.model_dir, device="cuda" if torch.cuda.is_available() else "cpu")
    model.max_seq_length = args.max_seq
    print(f"model loaded {time.time()-t0:.1f}s dim={model.get_sentence_embedding_dimension()} max_seq={model.max_seq_length}", flush=True)

    emb_path = OUT / "mh_embeddings.npy"
    qv_path = OUT / "mh_qvecs.npy"

    if not args.skip_docs or not emb_path.exists():
        t = time.time()
        texts = [c["text"] for c in chunks]
        emb = model.encode(texts, batch_size=args.batch, normalize_embeddings=True,
                           show_progress_bar=True, convert_to_numpy=True).astype("float32")
        np.save(emb_path, emb)
        print(f"encoded docs {emb.shape} in {time.time()-t:.1f}s", flush=True)
    else:
        emb = np.load(emb_path)
        print("reuse emb", emb.shape, flush=True)

    if not args.skip_queries or not qv_path.exists():
        t = time.time()
        qv = model.encode([q["query"] for q in questions], batch_size=max(args.batch, 16),
                          normalize_embeddings=True, show_progress_bar=True,
                          convert_to_numpy=True).astype("float32")
        np.save(qv_path, qv)
        print(f"encoded queries {qv.shape} in {time.time()-t:.1f}s", flush=True)
    else:
        qv = np.load(qv_path)

    meta = {
        "model": args.model_dir, "dim": int(emb.shape[1]),
        "n_chunks": int(emb.shape[0]), "n_questions": int(qv.shape[0]),
        "max_seq_length": args.max_seq, "batch_size": args.batch,
        "normalized": True,
    }
    (OUT / "mh_embed_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
