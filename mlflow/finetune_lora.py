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


class _StopForward(Exception):
    pass


class TailTrainer:
    """Wraps a PEFT Qwen2 model so training runs only decoder layers [start:] + norm + lm_head in fp32."""

    def __init__(self, peft_model, start: int):
        self.peft = peft_model
        core = peft_model.base_model.model  # Qwen2ForCausalLM
        self.backbone, self.start = core.model, start
        self.tail = core.model.layers[start:]
        for layer in self.tail:
            layer.float()
        core.model.norm.float()
        w = core.lm_head.weight.detach().float()  # untie from the bf16 embeddings
        self.head = torch.nn.Linear(w.shape[1], w.shape[0], bias=False)
        self.head.weight = torch.nn.Parameter(w, requires_grad=False)

    @torch.no_grad()
    def _prefix(self, input_ids):
        captured = {}

        def hook(module, args, kwargs):
            captured["h"] = (args[0] if args else kwargs["hidden_states"]).float()
            pe = kwargs.get("position_embeddings")
            captured["pe"] = tuple(t.float() for t in pe) if pe is not None else None
            captured["pos"] = kwargs.get("position_ids")
            raise _StopForward  # skip the rest of the forward pass

        handle = self.backbone.layers[self.start].register_forward_pre_hook(hook, with_kwargs=True)
        try:
            self.backbone(input_ids=input_ids, use_cache=False)
        except _StopForward:
            pass
        finally:
            handle.remove()
        return captured

    def prepare(self, examples):
        cached = []
        for i, (x, y) in enumerate(examples):
            cached.append((self._prefix(x), y))
            print(f"cached prefix {i + 1}/{len(examples)}", flush=True)
        cached.append(self)
        return cached

    # behaves like the model in train/eval code: model(input_ids=cache, labels=y).loss
    def __call__(self, input_ids, labels):
        h = input_ids["h"]
        for layer in self.tail:
            out = layer(h, attention_mask=None, position_ids=input_ids["pos"],
                        position_embeddings=input_ids["pe"], use_cache=False)
            h = out[0] if isinstance(out, tuple) else out
        logits = self.head(self.backbone.norm(h))
        loss = torch.nn.functional.cross_entropy(logits[0, :-1], labels[0, 1:], ignore_index=-100)
        return type("Out", (), {"loss": loss})()

    def parameters(self):
        return self.peft.parameters()

    def train(self):
        self.peft.train()

    def eval(self):
        self.peft.eval()

    def save_pretrained(self, path):
        self.peft.save_pretrained(path)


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
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--layers", type=int, default=4,
                    help="apply LoRA to the last N decoder layers only (0 = all); keeps CPU backward cheap")
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--output", default="/tmp/lora-adapter")
    args = ap.parse_args()

    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    random.seed(42)
    local_dir = os.getenv("HF_MODEL_DIR", "")
    if not (local_dir and (Path(local_dir) / "model.safetensors").exists()):
        local_dir = snapshot_download(args.model_id, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    tokenizer = AutoTokenizer.from_pretrained(local_dir)
    model = AutoModelForCausalLM.from_pretrained(local_dir, torch_dtype=torch.bfloat16)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    n_layers = model.config.num_hidden_layers
    layers = list(range(n_layers - args.layers, n_layers)) if args.layers else None
    lora_cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], layers_to_transform=layers)
    model = get_peft_model(model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    examples = build_examples(tokenizer, Path(args.data), args.max_len)
    if args.layers:
        # CPU speed-up: the frozen prefix never changes, so run it once per example (bf16, no grad), cache the
        # hidden states entering the first LoRA layer, and train only the fp32 tail (LoRA layers + norm + head).
        examples = TailTrainer(model, n_layers - args.layers).prepare(examples)
        model = examples.pop()  # TailTrainer replaces the model with a callable tail
    random.shuffle(examples)
    split = max(2, len(examples) // 6)
    val, train = examples[:split], examples[split:]

    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    mlflow.set_experiment(os.getenv("MLFLOW_LORA_EXPERIMENT", "qwen-lora-finetuning"))
    with mlflow.start_run(run_name=f"lora-r{args.rank}-steps{args.steps}"):
        mlflow.set_tags({"stage": "fine-tuning", "method": "LoRA", "device": "cpu"})
        mlflow.log_params({**vars(args), "trainable_params": trainable, "total_params": total,
                           "train_examples": len(train), "val_examples": len(val),
                           "target_modules": ",".join(sorted(lora_cfg.target_modules)),
                           "lora_layers": f"last {args.layers}" if args.layers else "all"})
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
