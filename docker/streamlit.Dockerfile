# Streamlit RAG application (Sentence Transformers + ChromaDB client + MLflow-served Qwen)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10 \
    HF_HOME=/models/hf SENTENCE_TRANSFORMERS_HOME=/models/st \
    EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2 \
    PDF_PATH=/app/data/real_estate.pdf METRICS_PORT=8001

WORKDIR /app

# CPU-only PyTorch keeps the image ~2 GB smaller than the default CUDA build
RUN --mount=type=cache,target=/root/.cache/pip pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
COPY app/requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt

# Bake the embedding model into the image so containers start offline
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}')"
ENV HF_HUB_OFFLINE=1

COPY app/ /app/
COPY data/real_estate.pdf /app/data/real_estate.pdf

RUN useradd -m -u 1000 appuser && chown -R appuser /app /models
USER appuser

EXPOSE 8501 8001
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
