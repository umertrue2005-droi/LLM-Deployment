#!/bin/sh
# Serve the registered Qwen model with MLflow Model Serving once it exists in the registry.
set -e
MODEL_URI="models:/${MODEL_NAME:-qwen-1.5b-rag}@${MODEL_ALIAS:-production}"

echo "Waiting for ${MODEL_URI} in the registry at ${MLFLOW_TRACKING_URI} ..."
until python - <<'EOF'
import os, sys
from mlflow import MlflowClient
try:
    MlflowClient().get_model_version_by_alias(os.getenv("MODEL_NAME", "qwen-1.5b-rag"), os.getenv("MODEL_ALIAS", "production"))
except Exception:
    sys.exit(1)
EOF
do
  sleep 15
done

echo "Serving ${MODEL_URI} on port ${SERVING_PORT:-5001}"
exec mlflow models serve -m "${MODEL_URI}" -h 0.0.0.0 -p "${SERVING_PORT:-5001}" --env-manager local -w 1
