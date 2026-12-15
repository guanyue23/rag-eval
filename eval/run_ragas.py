"""用 RAGAS 4 指标评估 90 题生成侧结果（judge=DeepSeek，嵌入用本地 bge-small-zh-v1.5）。

用法（在项目根目录，用 .venv 的 python）:
    .venv\Scripts\python.exe eval\run_ragas.py --limit 2     # 冒烟
    .venv\Scripts\python.exe eval\run_ragas.py               # 全量 90 题
输出:
    out/ragas_scores.jsonl   每题 4 个指标
    out/ragas_summary.json   总体 + 按 9 类汇总
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DS_PATH = ROOT / "eval" / "ragas_dataset.jsonl"
OUT_PATH = ROOT / "out" / "ragas_scores.jsonl"
SUM_PATH = ROOT / "out" / "ragas_summary.json"
EMBED_SERVER = ROOT / "eval" / "embed_server.py"
EMBED_PY = Path(os.environ.get("RAG_EMBED_PY") or getattr(sys, "_base_executable", sys.executable))

sys.path.insert(0, str(ROOT / "src"))


def load_env_key() -> str:
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("DEEPSEEK_API_KEY"):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return os.environ.get("DEEPSEEK_API_KEY", "")


class LocalBgeEmbedding:
    """BaseRagasEmbedding 的本地实现：通过子进程调用装有 sentence-transformers 的 python 环境。"""


def make_embedding():
    from ragas.embeddings import BaseRagasEmbedding

    class LocalBge(BaseRagasEmbedding):
        def __init__(self):
            super().__init__()
            env = dict(os.environ)
            env.update({
                "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
                "USERNAME": env.get("USERNAME", "关月"),
                "USERPROFILE": env.get("USERPROFILE", r"C:\Users\关月"),
                "HOME": env.get("HOME", r"C:\Users\关月"),
            })
            self._proc = subprocess.Popen(
                [str(EMBED_PY), str(EMBED_SERVER)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, encoding="utf-8", env=env,
            )
            self._lock = threading.Lock()

        def _call(self, texts):
            with self._lock:
                self._proc.stdin.write(json.dumps({"texts": texts}, ensure_ascii=False) + "\n")
                self._proc.stdin.flush()
                line = self._proc.stdout.readline()
                return json.loads(line)["vecs"]

        def embed_text(self, text, **kwargs):
            return self._call([text])[0]

        async def aembed_text(self, text, **kwargs):
            return self.embed_text(text)

        def close(self):
            try:
                self._proc.stdin.write("QUIT\n"); self._proc.stdin.flush()
            except Exception:
                pass
            self._proc.terminate()

    return LocalBge()


def build_metrics(emb):
    from openai import OpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    client = OpenAI(api_key=load_env_key(), base_url="https://api.deepseek.com")
    llm = llm_factory("deepseek-chat", client=client)
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=emb),
        "context_precision": ContextPrecision(llm=llm),
        "context_recall": ContextRecall(llm=llm),
    }


def score_one(metrics, row, retries=2):
    ctx = row.get("retrieved_contexts") or []
    user = row.get("user_input") or row.get("question")
    resp = row.get("response") or ""
    ref = row.get("reference") or ""
    out = {}
    def s(metric, fn):
        for i in range(retries + 1):
            try:
                r = fn()
                return float(r.value) if hasattr(r, "value") else float(r)
            except Exception as e:
                if i == retries:
                    return None
                time.sleep(2 * (i + 1))
        return None
    out["faithfulness"] = s(metrics["faithfulness"], lambda: metrics["faithfulness"].score(user_input=user, response=resp, retrieved_contexts=ctx))
    out["answer_relevancy"] = s(metrics["answer_relevancy"], lambda: metrics["answer_relevancy"].score(user_input=user, response=resp))
    out["context_precision"] = s(metrics["context_precision"], lambda: metrics["context_precision"].score(user_input=user, reference=ref, retrieved_contexts=ctx))
    out["context_recall"] = s(metrics["context_recall"], lambda: metrics["context_recall"].score(user_input=user, retrieved_contexts=ctx, reference=ref))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--sum", default=str(SUM_PATH))
    args = ap.parse_args(argv)

    rows = [json.loads(l) for l in DS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    print(f"待评估 {len(rows)} 题", flush=True)

    emb = make_embedding()
    metrics = build_metrics(emb)

    results = {}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(score_one, metrics, r): r for r in rows}
        for fut in as_completed(futs):
            r = futs[fut]
            sc = fut.result()
            rec = {
                "qid": r["qid"], "type": r["type"], "split": r.get("split"),
                "expected_behavior": r.get("expected_behavior"), "scores": sc,
            }
            results[r["qid"]] = rec
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done = len(results)
            if done % 5 == 0 or done == len(rows):
                print(f"[{done}/{len(rows)}] {r['qid']} {r['type']} {sc} ({time.time()-t0:.0f}s)", flush=True)

    # 汇总
    keys = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    def mean(vals):
        vals = [v for v in vals if v is not None]
        return round(sum(vals) / len(vals), 4) if vals else None
    ordered = [results[r["qid"]] for r in rows if r["qid"] in results]
    summary = {"n": len(ordered), "overall": {k: mean([x["scores"].get(k) for x in ordered]) for k in keys}, "by_type": {}}
    for t in sorted({x["type"] for x in ordered}):
        sub = [x for x in ordered if x["type"] == t]
        summary["by_type"][t] = {"n": len(sub), **{k: mean([x["scores"].get(k) for x in sub]) for k in keys}}
    Path(args.sum).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    emb.close()


if __name__ == "__main__":
    main()
