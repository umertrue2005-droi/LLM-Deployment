#!/usr/bin/env bash
# Writes jenkins/kubeconfig: the Minikube context with the API server address reachable from the
# Jenkins container (which joins the `minikube` Docker network). The file holds cluster credentials
# and is git-ignored.
set -euo pipefail
cd "$(dirname "$0")"
IP="$(minikube ip)"
kubectl config view --raw --minify --flatten --context minikube \
  | sed -E "s#server: https://[^ ]+#server: https://${IP}:8443#" > kubeconfig
echo "wrote jenkins/kubeconfig (API server https://${IP}:8443)"
