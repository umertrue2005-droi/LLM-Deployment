"""LoRA fine-tuning of Qwen2.5-1.5B-Instruct on the real-estate QA dataset, tracked in MLflow.

CPU-friendly defaults (a short demonstration run). Logs hyper-parameters, per-step loss, before/after
eval loss and the LoRA adapter to the MLflow experiment `qwen-lora-finetuning`.

Usage (inside the mlflow image):  python finetune_lora.py --steps 30
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import mlflow
import torch
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = ("You are a helpful real-estate assistant. Answer concisely, cite pages as [Page N], and refuse "
          "questions the document does not cover.")


def build_examples(tokenizer, qa_path: Path, max_len: int):
    examples = []
    for line in qa_path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        prompt_msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": rec["question"]}]
        prompt = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        full = prompt + rec["answer"] + tokenizer.eos_token
        p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        ids = tokenizer(full, add_special_tokens=False)["input_ids"][:max_len]
        labels = [-100] * min(len(p_ids), len(ids)) + ids[len(p_ids):]  # train on the answer only
        examples.append((torch.tensor([ids]), torch.tensor([labels[:len(ids)]])))
    return examples


@torch.no_grad()
def eval_loss(model, examples):
    model.eval()
    losses = [model(input_ids=x, labels=y).loss.item() for x, y in examples]
    model.train()
    return sum(losses) / len(losses)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default=os.getenv("HF_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct"))
    ap.add_argument("--data", default=os.getenv("QA_PATH", "/opt/mlops/data/qa_pairs.jsonl"))
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--output", default="/tmp/lora-adapter")
    args = ap.parse_args()

    torch.manual_seed(42)
    random.seed(42)
    local_dir = os.getenv("HF_MODEL_DIR", "")
    if not (local_dir and (Path(local_dir) / "model.safetensors").exists()):
        local_dir = snapshot_download(args.model_id, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    tokenizer = AutoTokenizer.from_pretrained(local_dir)
    model = AutoModelForCausalLM.from_pretrained(local_dir, torch_dtype=torch.bfloat16)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lora_cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    examples = build_examples(tokenizer, Path(args.data), args.max_len)
    random.shuffle(examples)
    split = max(2, len(examples) // 6)
    val, train = examples[:split], examples[split:]

    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    mlflow.set_experiment(os.getenv("MLFLOW_LORA_EXPERIMENT", "qwen-lora-finetuning"))
    with mlflow.start_run(run_name=f"lora-r{args.rank}-steps{args.steps}"):
        mlflow.set_tags({"stage": "fine-tuning", "method": "LoRA", "device": "cpu"})
        mlflow.log_params({**vars(args), "trainable_params": trainable, "total_params": total,
                           "train_examples": len(train), "val_examples": len(val),
                           "target_modules": ",".join(lora_cfg.target_modules)})
        mlflow.log_artifact(args.data, "dataset")

        base_val = eval_loss(model, val)
        mlflow.log_metric("val_loss", base_val, step=0)
        print(f"baseline val_loss={base_val:.4f}  trainable={trainable:,}/{total:,}", flush=True)

        model.train()
        t0 = time.perf_counter()
        for step in range(1, args.steps + 1):
            step_loss = 0.0
            for _ in range(args.grad_accum):
                x, y = random.choice(train)
                loss = model(input_ids=x, labels=y).loss / args.grad_accum
                loss.backward()
                step_loss += loss.item()
            optim.step()
            optim.zero_grad()
            mlflow.log_metric("train_loss", step_loss, step=step)
            print(f"step {step}/{args.steps} loss={step_loss:.4f}", flush=True)
            if step % 10 == 0 or step == args.steps:
                mlflow.log_metric("val_loss", eval_loss(model, val), step=step)

        final_val = eval_loss(model, val)
        mlflow.log_metrics({"final_val_loss": final_val, "val_loss_improvement": base_val - final_val,
                            "train_seconds": time.perf_counter() - t0})
        model.save_pretrained(args.output)
        tokenizer.save_pretrained(args.output)
        mlflow.log_artifacts(args.output, "lora_adapter")
        print(f"done: val_loss {base_val:.4f} -> {final_val:.4f}; adapter logged to MLflow", flush=True)


if __name__ == "__main__":
    main()
