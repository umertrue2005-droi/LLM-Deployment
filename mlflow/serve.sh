#!/bin/sh
# Serve the registered Qwen model with MLflow Model Serving once it exists in the registry.
set -e
NAME="${MODEL_NAME:-qwen-1.5b-rag}"; ALIAS="${MODEL_ALIAS:-production}"
MODEL_URI="models:/${NAME}@${ALIAS}"

echo "Waiting for ${MODEL_URI} in the registry at ${MLFLOW_TRACKING_URI} ..."
# Lightweight REST check (no Python/MLflow import on every poll)
until curl -sf "${MLFLOW_TRACKING_URI}/api/2.0/mlflow/registered-models/alias?name=${NAME}&alias=${ALIAS}" >/dev/null; do
  sleep 15
done

echo "Serving ${MODEL_URI} on port ${SERVING_PORT:-5001}"
exec mlflow models serve -m "${MODEL_URI}" -h 0.0.0.0 -p "${SERVING_PORT:-5001}" --env-manager local -w 1
