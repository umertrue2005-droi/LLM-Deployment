"""MLflow pyfunc wrapper around Qwen2.5-1.5B-Instruct (Hugging Face).

Input  (DataFrame): columns `system`, `prompt`
Params           : max_new_tokens, temperature
Output (DataFrame): columns `answer`, `generated_tokens`, `latency_seconds`

When loaded by `mlflow models serve`, it also exposes Prometheus metrics on SERVING_METRICS_PORT (8002).
"""
from __future__ import annotations

import os
import time

import mlflow.pyfunc
import pandas as pd


class QwenChatModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(int(os.getenv("TORCH_THREADS", os.cpu_count() or 4)))
        model_dir = context.artifacts["model_dir"]
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
        self.model.eval()
        load_s = time.perf_counter() - t0
        self._init_metrics(load_s)

    # ------------------------------------------------------------------ metrics
    def _init_metrics(self, load_seconds: float):
        self.metrics = None
        port = os.getenv("SERVING_METRICS_PORT")
        if not port:
            return
        from prometheus_client import Counter, Gauge, Histogram, start_http_server

        try:
            start_http_server(int(port))
        except OSError:  # already started in this process
            return
        self.metrics = {
            "requests": Counter("llm_inference_requests_total", "Inference requests", ["status"]),
            "latency": Histogram("llm_inference_latency_seconds", "Generation latency per prompt",
                                 buckets=(0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300)),
            "tokens": Counter("llm_generated_tokens_total", "Generated tokens"),
            "prompt_tokens": Counter("llm_prompt_tokens_total", "Prompt tokens"),
            "tps": Gauge("llm_tokens_per_second", "Tokens/second of the last generation"),
            "loaded": Gauge("llm_model_loaded", "1 when the model is loaded"),
            "load_time": Gauge("llm_model_load_seconds", "Model load time"),
        }
        self.metrics["loaded"].set(1)
        self.metrics["load_time"].set(load_seconds)

    # ------------------------------------------------------------------ inference
    def _generate(self, system: str, prompt: str, max_new_tokens: int, temperature: float):
        import torch

        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt")
        gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.eos_token_id)
        if temperature and temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
        else:
            gen_kwargs.update(do_sample=False)
        with torch.inference_mode():
            out = self.model.generate(**inputs, **gen_kwargs)
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return answer, int(new_tokens.shape[0]), int(inputs["input_ids"].shape[1])

    def predict(self, context, model_input: pd.DataFrame, params: dict | None = None):
        params = params or {}
        max_new_tokens = int(params.get("max_new_tokens", 256))
        temperature = float(params.get("temperature", 0.0))
        rows = []
        for rec in model_input.to_dict(orient="records"):
            t0 = time.perf_counter()
            try:
                answer, n_new, n_prompt = self._generate(rec.get("system") or "", rec["prompt"],
                                                         max_new_tokens, temperature)
            except Exception:
                if self.metrics:
                    self.metrics["requests"].labels(status="error").inc()
                raise
            dt = time.perf_counter() - t0
            if self.metrics:
                self.metrics["requests"].labels(status="success").inc()
                self.metrics["latency"].observe(dt)
                self.metrics["tokens"].inc(n_new)
                self.metrics["prompt_tokens"].inc(n_prompt)
                self.metrics["tps"].set(n_new / dt if dt else 0)
            rows.append({"answer": answer, "generated_tokens": n_new, "latency_seconds": round(dt, 3)})
        return pd.DataFrame(rows)
