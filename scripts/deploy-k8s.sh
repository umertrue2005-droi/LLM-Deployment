#!/usr/bin/env bash
# Deploy the whole stack to the current kubectl context (Minikube).
# Used both manually and by the Jenkins "Deploy to Kubernetes" stage.
#   IMAGE_TAG     image tag to roll out (default: latest)
#   PULL_REGISTRY registry address as seen from the cluster (default: host.minikube.internal:5005)
#   WAIT          set to 0 to skip waiting for the rollouts
set -euo pipefail
cd "$(dirname "$0")/.."

NS=llm-deployment
IMAGE_TAG="${IMAGE_TAG:-latest}"
PULL_REGISTRY="${PULL_REGISTRY:-host.minikube.internal:5005}"
WAIT="${WAIT:-1}"

echo ">> Applying namespace, config and workloads"
kubectl apply -f k8s/00-namespace.yaml
kubectl apply -f k8s/01-config.yaml

# Monitoring config files -> ConfigMaps (single source of truth in monitoring/)
cm() { kubectl -n "$NS" create configmap "$1" "${@:2}" --dry-run=client -o yaml | kubectl apply -f -; }
cm prometheus-config          --from-file=monitoring/prometheus/prometheus.yml
cm blackbox-config            --from-file=monitoring/blackbox/blackbox.yml
cm grafana-datasources        --from-file=monitoring/grafana/provisioning/datasources/datasource.yml
cm grafana-dashboard-provider --from-file=monitoring/grafana/provisioning/dashboards/dashboards.yml
cm grafana-dashboards         --from-file=monitoring/grafana/dashboards/

kubectl apply -f k8s/02-chromadb.yaml -f k8s/03-mlflow.yaml \
              -f k8s/05-mlflow-serving.yaml -f k8s/06-streamlit.yaml -f k8s/07-monitoring.yaml
# Jobs are immutable: recreate the registration job. It is idempotent and exits in seconds once
# qwen-1.5b-rag@production exists, so re-running it on every deploy is cheap.
kubectl -n "$NS" delete job mlflow-register --ignore-not-found
kubectl apply -f k8s/04-mlflow-register-job.yaml

PUSH_REGISTRY="${PUSH_REGISTRY:-localhost:5005}"
# Roll a deployment to IMAGE_TAG only if the image content changed: compare the digest of the pushed
# image with the digest the running pod was started from (avoids reloading the LLM for no reason).
roll() {  # deployment container image
  local dep=$1 ctr=$2 img=$3 have
  have=$(kubectl -n "$NS" get pods -l app="$dep" -o jsonpath='{.items[0].status.containerStatuses[0].imageID}' 2>/dev/null \
         | grep -o 'sha256:[a-f0-9]*' || true)
  if [ -n "$have" ] && docker image inspect --format '{{range .RepoDigests}}{{println .}}{{end}}' \
       "${PUSH_REGISTRY}/${img}:${IMAGE_TAG}" 2>/dev/null | grep -q "$have"; then
    echo "   ${dep}: image unchanged (${have:0:19}...), no rollout"
  else
    kubectl -n "$NS" set image deployment/"$dep" "$ctr=${PULL_REGISTRY}/${img}:${IMAGE_TAG}"
  fi
}
if [ "$IMAGE_TAG" != "latest" ]; then
  echo ">> Rolling out images tagged ${IMAGE_TAG} (only where the content changed)"
  roll mlflow mlflow llm-mlflow
  roll mlflow-serving serving llm-mlflow
  roll streamlit streamlit llm-streamlit
fi
# Pick up changed ConfigMaps
kubectl -n "$NS" rollout restart deployment/prometheus deployment/grafana deployment/blackbox-exporter

if [ "$WAIT" = "1" ]; then
  echo ">> Waiting for rollouts"
  for d in chromadb mlflow streamlit prometheus grafana blackbox-exporter; do
    kubectl -n "$NS" rollout status deployment/"$d" --timeout=600s
  done
  echo ">> Waiting for model registration job (downloads Qwen on first run)"
  kubectl -n "$NS" wait --for=condition=complete job/mlflow-register --timeout=3600s
  kubectl -n "$NS" rollout status deployment/mlflow-serving --timeout=3600s
fi
kubectl -n "$NS" get pods,svc
