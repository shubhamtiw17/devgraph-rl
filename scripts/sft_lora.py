from __future__ import annotations

import argparse
import json
import os


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("--out", default="/kaggle/working/graft-sft-lora")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--max-len", type=int, default=3072, help="prompt + answer tokens; longer are dropped")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tok = AutoTokenizer.from_pretrained(a.model)
    rows = [json.loads(l) for l in open(a.pack) if l.strip()]

    def n_tokens(r: dict) -> int:
        text = tok.apply_chat_template(r["prompt"] + r["completion"], tokenize=False)
        return len(tok(text, add_special_tokens=False)["input_ids"])

    kept = [r for r in rows if n_tokens(r) <= a.max_len]
    print(f"{len(rows)} examples, {len(rows) - len(kept)} dropped as longer than {a.max_len} tokens")
    cols = lambda split: Dataset.from_list([{"prompt": r["prompt"], "completion": r["completion"]}
                                            for r in kept if r["split"] == split])
    train, val = cols("train"), cols("val")
    print(f"train {len(train)}, val {len(val)}")

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16,
                                                 device_map={"": 0}, attn_implementation="sdpa")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                                             target_modules="all-linear", task_type="CAUSAL_LM"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    import inspect
    import math
    total_steps = math.ceil(len(train) / a.accum) * math.ceil(a.epochs)
    want = dict(output_dir=a.out + "-ckpt", num_train_epochs=a.epochs, learning_rate=a.lr,
                lr_scheduler_type="cosine", warmup_steps=max(1, round(0.05 * total_steps)),
                weight_decay=0.0, per_device_train_batch_size=1, per_device_eval_batch_size=1,
                gradient_accumulation_steps=a.accum, max_length=a.max_len,
                completion_only_loss=True, fp16=True, bf16=False,
                gradient_checkpointing=False,     # already enabled on the model above
                logging_steps=2, eval_strategy="epoch", save_strategy="no",
                report_to="none", seed=a.seed)
    known = set(inspect.signature(SFTConfig.__init__).parameters)
    dropped = sorted(set(want) - known)
    if dropped:
        print(f"note: this TRL/transformers version has no {dropped}; ignored")
    cfg = SFTConfig(**{k: v for k, v in want.items() if k in known})
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=train, eval_dataset=val,
                         processing_class=tok)
    before = trainer.evaluate()["eval_loss"] if len(val) else None
    print(f"val loss before: {before}")
    trainer.train()
    after = trainer.evaluate()["eval_loss"] if len(val) else None
    print(f"val loss after : {after}")

    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump({"base": a.model, "train": len(train), "val": len(val), "epochs": a.epochs,
                   "lr": a.lr, "rank": a.rank, "val_loss_before": before, "val_loss_after": after}, f, indent=1)
    print(f"adapter -> {a.out}")


if __name__ == "__main__":
    main()
