"""独立嵌入服务：由装有 sentence-transformers 的 python 环境启动，从 stdin 读 JSON 行、向 stdout 写 JSON 行。
请求: {"texts": ["a", "b"]}
响应: {"vecs": [[...], [...]]}
"""
import json
import os
import sys

sys.stdin.reconfigure(encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from sentence_transformers import SentenceTransformer  # noqa: E402

model = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cpu")

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    if line == "QUIT":
        break
    req = json.loads(line)
    texts = req.get("texts") or []
    vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    sys.stdout.write(json.dumps({"vecs": [v.tolist() for v in vecs]}) + "\n")
    sys.stdout.flush()
