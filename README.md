# LLM-Deployment: Containerized RAG with Qwen 1.5B, MLflow, Jenkins, Minikube & Grafana

A real-estate question-answering assistant. A Streamlit GUI embeds questions with **Sentence Transformers**,
retrieves passages from a 5-page real-estate PDF stored in **ChromaDB**, and generates grounded answers with
page citations from **Qwen2.5-1.5B-Instruct** served through **MLflow Model Serving**. Questions the PDF does not
cover are refused. Everything is containerized, built and deployed by a **Jenkins** declarative pipeline to
**Minikube**, and monitored with **Prometheus + Grafana**.

```
                    ┌──────────── MLOps lifecycle ────────────┐
                    │ Training dataset (data/qa_pairs.jsonl)  │
                    │   → LoRA fine-tuning (finetune_lora.py) │      Monitoring
                    │   → MLflow Tracking (experiments)       │   Prometheus ← blackbox probes,
                    │   → MLflow Model Registry (qwen-1.5b-rag)│        app/serving/MLflow metrics
                    └──────────────────┬──────────────────────┘   Grafana dashboards
                                       ▼
Streamlit GUI ── query ──────▶ MLflow Model Serving ─▶ Qwen 1.5B ─▶ Answer + PDF citations / Refusal
   │                                    ▲
   ▼                                    │ prompt = question + retrieved context
Sentence Transformer (all-MiniLM-L6-v2) │
   ▼                                    │
ChromaDB (vector DB) ── top-k chunks ───┘
```

## Repository layout

| Path | Contents |
|---|---|
| `app/` | Streamlit GUI (`app.py`), RAG core (`rag.py`), Prometheus metrics, unit tests |
| `mlflow/` | pyfunc wrapper for Qwen (`qwen_model.py`), tracking + registry (`register_model.py`), LoRA fine-tuning (`finetune_lora.py`), serving entrypoint (`serve.sh`) |
| `docker/` | `streamlit.Dockerfile`, `mlflow.Dockerfile` |
| `docker-compose.yml` | Whole stack: Streamlit, MLflow, model serving, ChromaDB, Prometheus, Grafana, blackbox exporter |
| `jenkins/` | Declarative `Jenkinsfile`, Jenkins image (Docker CLI + kubectl), Configuration-as-Code, local registry |
| `k8s/` | Namespace, ConfigMaps, Secrets, Deployments/Services for ChromaDB, MLflow, serving, Streamlit, monitoring, registration Job |
| `monitoring/` | Prometheus scrape config, blackbox probes, Grafana datasource + dashboard |
| `data/` | `real_estate.pdf` (sample, fictional), `qa_pairs.jsonl` (LoRA training data) |
| `scripts/` | `generate_pdf.py`, `deploy-k8s.sh` |

## Prerequisites

Docker Desktop (≥ 10 GB memory for Docker), Minikube, kubectl, Git. No GPU is needed; everything runs on CPU.

## 1. Run locally with Docker Compose

```bash
docker compose up -d --build
docker compose logs -f mlflow-register      # first run downloads Qwen (~3 GB) and registers it
```

| Service | URL |
|---|---|
| Streamlit GUI | http://localhost:8501 |
| MLflow UI (experiments + registry) | http://localhost:5000 |
| Model serving (`/invocations`, `/ping`) | http://localhost:5001 |
| Prometheus | http://localhost:9090 |
| Grafana (admin / admin) | http://localhost:3000 → *LLM Deployment - Qwen RAG* |

Optional LoRA fine-tuning run (logged to the `qwen-lora-finetuning` experiment):

```bash
docker compose --profile training run --rm lora-finetune
```

Query the served model directly:

```bash
curl -s localhost:5001/invocations -H 'Content-Type: application/json' -d '{
  "dataframe_records": [{"system": "Answer briefly.", "prompt": "What is a mortgage?"}],
  "params": {"max_new_tokens": 64}}'
```

## 2. MLflow

* **Tracking**: `register_model.py` logs params, an evaluation (latency, tokens/s, grounded accuracy) and the
  dataset to the `qwen-rag-llm` experiment. `finetune_lora.py` logs LoRA hyper-parameters, train/val loss
  curves and the adapter to `qwen-lora-finetuning`.
* **Registry**: the model is logged as a pyfunc (weights included as artifacts) and registered as
  `qwen-1.5b-rag`, with the alias `production` pointing to the served version.
* **Serving**: `mlflow models serve -m models:/qwen-1.5b-rag@production` (see `mlflow/serve.sh`). The wrapper
  also exports Prometheus metrics on port 8002.

## 3. Deploy to Minikube

```bash
# Fresh profile so the flags apply (flags are ignored for an existing cluster)
minikube start --driver=docker --container-runtime=docker --cpus=4 --memory=9500mb \
  --insecure-registry=host.minikube.internal:5005
GIT_REPO_URL=x docker compose -f jenkins/docker-compose.yml up -d registry   # local registry on localhost:5005
docker compose build
docker push localhost:5005/llm-streamlit:latest && docker push localhost:5005/llm-mlflow:latest
# Optional: reuse already-downloaded weights instead of downloading them again inside the cluster
bash scripts/download_model.sh
docker exec minikube mkdir -p /data/models
tar -C models -cf - Qwen2.5-1.5B-Instruct | docker exec -i minikube tar -C /data/models -xf -
bash scripts/deploy-k8s.sh
minikube service streamlit -n llm-deployment                          # opens the GUI in the browser
```

NodePorts: Streamlit `30851`, MLflow `30500`, Prometheus `30900`, Grafana `30300`. With the Docker driver on
Windows/macOS, use `minikube service <name> -n llm-deployment --url` to get a reachable URL.

## 4. Jenkins CI/CD

```bash
bash jenkins/make-kubeconfig.sh            # kubeconfig reachable from the Jenkins container (git-ignored)
GIT_REPO_URL=https://github.com/<user>/LLM-Deployment.git \
JENKINS_ADMIN_PASSWORD=<choose one> docker compose -f jenkins/docker-compose.yml up -d --build
```

Jenkins (http://localhost:18080) comes pre-configured via JCasC with the `LLM-Deployment` pipeline job, which
polls GitHub every 5 minutes. Stages in `jenkins/Jenkinsfile`:

1. **Checkout**: code from GitHub
2. **Build Docker Images**: Streamlit and MLflow images in parallel, tagged with the build number
3. **Run Tests**: pytest unit tests, MLflow image smoke test, `kubectl --dry-run` and compose validation
4. **Push Images**: to the local registry `localhost:5005` (or Docker Hub via the `PUSH_REGISTRY` parameter)
5. **Deploy to Kubernetes**: `scripts/deploy-k8s.sh` applies manifests and rolls out the new tag

## 5. Monitoring

Prometheus scrapes:
* `streamlit:8001`: queries by outcome (answered / refused / error), end-to-end, retrieval and LLM latency
* `mlflow-serving:8002`: inference requests, latency histogram, tokens/s, generated tokens, model loaded, RSS
* `mlflow:5000/metrics`: tracking server HTTP metrics
* blackbox-exporter HTTP probes for the health endpoints of every service

The Grafana dashboard `LLM Deployment - Qwen RAG` is provisioned automatically (source:
`monitoring/grafana/build_dashboard.py`).

## Tests

```bash
docker compose run --rm --no-deps streamlit python -m pytest -v tests/
```

## Notes

* `data/real_estate.pdf` is generated sample data (`python scripts/generate_pdf.py`); all places and figures are
  fictional. Replace it with your own PDF and click **Re-index PDF** in the sidebar, or wipe the ChromaDB volume.
* Generation runs on CPU. Qwen is loaded with per-channel dynamic int8 quantization (`MODEL_PRECISION=int8`,
  `down_proj` kept in fp32), which on a 4-core laptop CPU is 2–3x faster than bf16 with the same answers;
  expect ~20–30 s per RAG answer. Set `MODEL_PRECISION=bf16` to trade speed for lower peak memory.
* LoRA fine-tuning trains adapters on the last 4 decoder layers only and caches the frozen prefix, so a step
  takes ~3 s on CPU (80 steps: val loss 1.68 → 1.48 on the sample QA set).
* The Grafana/Jenkins `admin` passwords are local-development defaults; change them for anything shared.
