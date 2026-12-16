"""Track an experiment run for Qwen 1.5B and register it in the MLflow Model Registry.

Steps:
  1. download Qwen/Qwen2.5-1.5B-Instruct from Hugging Face
  2. evaluate it on a few RAG prompts (latency, tokens/s, grounded-answer rate) -> MLflow Tracking
  3. log it as a pyfunc model and register it as MODEL_NAME, then point alias `production` at it

Idempotent: skips if the alias already exists (set FORCE_REGISTER=1 to register a new version).
"""
import json
import os
import sys
import time
from pathlib import Path

import mlflow
import pandas as pd
from huggingface_hub import snapshot_download
from mlflow import MlflowClient
from mlflow.models import infer_signature

sys.path.insert(0, str(Path(__file__).parent))
from qwen_model import QwenChatModel  # noqa: E402

HF_MODEL_ID = os.getenv("HF_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
MODEL_NAME = os.getenv("MODEL_NAME", "qwen-1.5b-rag")
ALIAS = os.getenv("MODEL_ALIAS", "production")
EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "qwen-rag-llm")
QA_PATH = Path(os.getenv("QA_PATH", "/opt/mlops/data/qa_pairs.jsonl"))

SYSTEM = ("You are a helpful real-estate assistant. Answer using ONLY the context. Cite pages as [Page N]. "
          "If the context does not contain the answer, reply exactly: "
          "\"I'm sorry, I can't find that in the provided document.\"")

EVAL_CASES = [
    ("[Page 5] The county property tax rate is 1.25% of assessed value per year.",
     "What is the property tax rate?", "1.25%"),
    ("[Page 1] The median home sale price reached $412,000, up 5.8% year over year.",
     "What was the median sale price?", "412,000"),
    ("[Page 4] A standard home inspection costs between $400 and $600.",
     "What does a home inspection cost?", "400"),
    ("[Page 3] Oak Hill has a school rating of 9 / 10.",
     "What is the price of Bitcoin?", "can't find"),
]


def wait_for_server(uri: str, timeout: int = 300):
    import requests

    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if requests.get(f"{uri}/health", timeout=5).ok:
                return
        except requests.RequestException:
            pass
        print("waiting for MLflow tracking server...", flush=True)
        time.sleep(5)
    raise RuntimeError(f"MLflow server {uri} not reachable")


def main():
    uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    wait_for_server(uri)
    client = MlflowClient()

    if os.getenv("FORCE_REGISTER") != "1":
        try:
            mv = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
            print(f"{MODEL_NAME}@{ALIAS} already registered (version {mv.version}); skipping.")
            return
        except mlflow.exceptions.MlflowException:
            pass

    local_dir = os.getenv("HF_MODEL_DIR", "")
    if local_dir and (Path(local_dir) / "model.safetensors").exists():
        print(f"Using pre-downloaded model at {local_dir}", flush=True)
    else:
        print(f"Downloading {HF_MODEL_ID} ...", flush=True)
        local_dir = snapshot_download(HF_MODEL_ID, allow_patterns=["*.json", "*.safetensors", "*.txt"])

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="qwen2.5-1.5b-instruct-rag") as run:
        mlflow.set_tags({"stage": "registration", "task": "rag-qa", "domain": "real-estate"})
        mlflow.log_params({"hf_model_id": HF_MODEL_ID, "precision": os.getenv("MODEL_PRECISION", "int8"),
                           "quantization": "dynamic int8, per-channel weights, down_proj kept fp32", "device": "cpu",
                           "max_new_tokens": 128, "temperature": 0.0})

        # ---- quick evaluation of the model as it will be served
        class Ctx:
            artifacts = {"model_dir": local_dir}

        model = QwenChatModel()
        t0 = time.perf_counter()
        model.load_context(Ctx())
        mlflow.log_metric("model_load_seconds", time.perf_counter() - t0)

        results, latencies, tps, correct = [], [], [], 0
        for i, (ctx, q, expected) in enumerate(EVAL_CASES):
            df = pd.DataFrame([{"system": SYSTEM, "prompt": f"Context:\n{ctx}\n\nQuestion: {q}\nAnswer:"}])
            out = model.predict(None, df, {"max_new_tokens": 128}).iloc[0]
            ans = out["answer"].lower()
            if expected == "can't find":  # any refusal phrasing counts as a correct refusal
                ok = any(m in ans for m in ("can't find", "cannot find", "does not contain", "doesn't contain",
                                            "no information", "not mentioned", "not provided"))
            else:
                ok = expected.lower() in ans
            correct += ok
            latencies.append(out["latency_seconds"])
            tps.append(out["generated_tokens"] / max(out["latency_seconds"], 1e-6))
            results.append({"question": q, "expected": expected, "answer": out["answer"], "correct": bool(ok)})
            mlflow.log_metric("eval_latency_seconds", out["latency_seconds"], step=i)
            print(f"[eval] {q} -> {out['answer']!r} ({'OK' if ok else 'MISS'})", flush=True)
        mlflow.log_metrics({"eval_accuracy": correct / len(EVAL_CASES),
                            "eval_avg_latency_seconds": sum(latencies) / len(latencies),
                            "eval_avg_tokens_per_second": sum(tps) / len(tps)})
        mlflow.log_text(json.dumps(results, indent=2), "eval/results.json")
        if QA_PATH.exists():
            mlflow.log_artifact(str(QA_PATH), "dataset")

        example = pd.DataFrame([{"system": SYSTEM, "prompt": "Context: ...\n\nQuestion: ...\nAnswer:"}])
        signature = infer_signature(
            example, pd.DataFrame([{"answer": "text", "generated_tokens": 1, "latency_seconds": 0.1}]),
            params={"max_new_tokens": 256, "temperature": 0.0},
        )
        del model  # free RAM before copying weights
        import gc
        gc.collect()

        print("Logging model artifacts to MLflow (this copies ~3 GB)...", flush=True)
        info = mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=QwenChatModel(),
            artifacts={"model_dir": local_dir},
            code_paths=[str(Path(__file__).parent / "qwen_model.py")],
            signature=signature,  # no input_example: it would trigger a slow validation generation on CPU
            pip_requirements=["mlflow==2.22.0", "torch==2.6.0", "transformers==4.51.3", "accelerate==1.6.0",
                              "pandas", "prometheus-client==0.21.1"],
            registered_model_name=MODEL_NAME,
        )
        version = client.search_model_versions(f"name='{MODEL_NAME}' and run_id='{run.info.run_id}'")[0].version
        client.set_registered_model_alias(MODEL_NAME, ALIAS, version)
        client.update_registered_model(MODEL_NAME, description=f"{HF_MODEL_ID} wrapped as an MLflow pyfunc "
                                                                "for real-estate RAG question answering.")
        client.update_model_version(MODEL_NAME, version, description="Base Qwen2.5-1.5B-Instruct, int8 dynamic quantization at load time (CPU).")
        print(f"Registered {MODEL_NAME} version {version} -> alias '{ALIAS}' ({info.model_uri})")


if __name__ == "__main__":
    main()
