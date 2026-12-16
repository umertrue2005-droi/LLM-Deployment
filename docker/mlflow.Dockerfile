# MLflow image: tracking server + model registry, registration/fine-tuning jobs, and model serving.
# The same image runs as different services by changing the command.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10 \
    HF_HOME=/models/hf MLFLOW_HOME=/mlflow

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/mlops
RUN --mount=type=cache,target=/root/.cache/pip pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
COPY mlflow/requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt

COPY mlflow/*.py mlflow/serve.sh /opt/mlops/
COPY data/qa_pairs.jsonl /opt/mlops/data/qa_pairs.jsonl
RUN chmod +x /opt/mlops/serve.sh && mkdir -p /mlflow/artifacts /mlflow/metrics /models/hf

EXPOSE 5000 5001 8002

# Default: tracking server with SQLite backend, proxied artifact store and Prometheus /metrics
CMD ["sh", "-c", "mlflow server --host 0.0.0.0 --port 5000 \
      --backend-store-uri sqlite:////mlflow/mlflow.db \
      --artifacts-destination /mlflow/artifacts --serve-artifacts \
      --expose-prometheus /mlflow/metrics --workers 2 \
      --gunicorn-opts '--timeout 1800 --worker-class gthread --threads 8'"]
