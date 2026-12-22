FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 \
    RAG_EVAL_BGE_M3_DIR=/models/bge-m3 \
    RAG_SERVICE_RERANKER_DIR=/models/bge-reranker-base \
    RAG_SERVICE_CHECKPOINT_DB=/data/rag_service_checkpoints.sqlite3

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU torch separately, then the rest; requirements-service keeps torch>=2.0 satisfied.
COPY requirements-service.txt ./
RUN pip install --upgrade pip \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements-service.txt

COPY src ./src
# MultiHop child index only: 11 MB chunks + 34 MB embeddings. Models are mounted at runtime.
COPY out/mh_chunks.jsonl out/mh_embeddings.npy ./out/
RUN mkdir -p /data

VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health').read()"

CMD ["uvicorn", "rag_service.app:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
