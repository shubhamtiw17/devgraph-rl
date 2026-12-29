from __future__ import annotations

import argparse
import json
import math
import os
import random

SYSTEM = "You are an expert Java developer. Follow the requested output format exactly."


def token_advantages(offsets: list[tuple[int, int]], adv: float,
                     spans: list | None, block_adv: list | None) -> list[float]:
    """Per-token advantage: answer-level `adv`, plus block_adv[i] for tokens that start inside
    block i (character spans). Pure function, so it is unit-tested without a GPU."""
    out = []
    for a, _ in offsets:
        extra = 0.0
        for (s, e), b in zip(spans or [], block_adv or []):
            if s <= a < e:
                extra = b
                break
        out.append(adv + extra)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rewards", help="rewards_subgoal.jsonl from src.rl.score (has prompt, completion, advantage)")
    ap.add_argument("--adapter", required=True, help="current LoRA adapter (the one that generated the samples)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--beta", type=float, default=0.02, help="KL weight to the base model")
    ap.add_argument("--accum", type=int, default=16, help="samples per optimizer step")
    ap.add_argument("--max-len", type=int, default=3072, help="prompt + answer tokens; longer are skipped")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    rows = [json.loads(l) for l in open(a.rewards) if l.strip()]
    def has_signal(r: dict) -> bool:
        return abs(r.get("advantage", 0.0)) > 1e-8 or any(abs(v) > 1e-8 for v in r.get("block_adv") or [])
    gcca_mode = any("block_adv" in r for r in rows)
    rows = [r for r in rows if has_signal(r)]
    print("mode:", "GCCA (block-level credit)" if gcca_mode else "GRPO (answer-level advantage)")
    tok = AutoTokenizer.from_pretrained(a.model)

    def encode(r: dict):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["prompt"]}]
        # transformers 5 returns a BatchEncoding for tokenize=True: render text, then tokenize
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        p = tok(text, add_special_tokens=False)["input_ids"]
        enc = tok(r["completion"] + tok.eos_token, add_special_tokens=False, return_offsets_mapping=True)
        c = enc["input_ids"]
        advs = token_advantages([tuple(o) for o in enc["offset_mapping"]], float(r.get("advantage", 0.0)),
                                r.get("block_spans"), r.get("block_adv"))
        return p, c, advs

    data = []
    for r in rows:
        p, c, advs = encode(r)
        if len(p) + len(c) <= a.max_len:
            data.append((p, c, advs))
    print(f"{len(rows)} samples with a learning signal, {len(data)} within {a.max_len} tokens")
    if not data:
        raise SystemExit("nothing to learn from: no group has reward spread")
    random.shuffle(data)

    base = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16, device_map={"": 0},
                                                attn_implementation="sdpa")
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    model = PeftModel.from_pretrained(base, a.adapter, is_trainable=True)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")

    def token_logps(p_ids, c_ids):
        ids = torch.tensor([p_ids + c_ids], device="cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=ids).logits[0, len(p_ids) - 1:-1].float()
        return torch.log_softmax(logits, -1).gather(1, ids[0, len(p_ids):, None]).squeeze(1)

    model.eval()
    old, ref = [], []
    with torch.no_grad():
        for p_ids, c_ids, _ in data:
            old.append(token_logps(p_ids, c_ids).cpu())
            with model.disable_adapter():
                ref.append(token_logps(p_ids, c_ids).cpu())
    print("reference log-probs done")

    model.train()
    stats = {"loss": 0.0, "kl": 0.0, "clipped": 0, "tokens": 0, "steps": 0}
    n_tok_step = sum(len(c) for _, c, _ in data[:a.accum])
    opt.zero_grad(set_to_none=True)
    for k, ((p_ids, c_ids, adv), lo, lr_) in enumerate(zip(data, old, ref)):
        logp = token_logps(p_ids, c_ids)
        lo, lr_ = lo.cuda(), lr_.cuda()
        adv = torch.tensor(adv, device="cuda", dtype=logp.dtype)
        ratio = torch.exp(logp - lo)
        surr = torch.minimum(ratio * adv, torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * adv)
        kl = torch.exp(lr_ - logp) - (lr_ - logp) - 1   # k3 estimator, >= 0
        loss = (-(surr) + a.beta * kl).sum() / n_tok_step
        scaler.scale(loss).backward()
        stats["loss"] += loss.item()
        stats["kl"] += kl.sum().item()
        stats["clipped"] += int(((ratio < 1 - a.clip) | (ratio > 1 + a.clip)).sum().item())
        stats["tokens"] += len(c_ids)
        if (k + 1) % a.accum == 0 or k + 1 == len(data):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            stats["steps"] += 1
            n_tok_step = sum(len(c) for _, c, _ in data[k + 1:k + 1 + a.accum]) or 1
            print(f"step {stats['steps']}: loss {stats['loss'] / stats['steps']:.4f} "
                  f"kl/token {stats['kl'] / stats['tokens']:.4f}", flush=True)

    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    summary = {"from_adapter": a.adapter, "samples": len(data), "steps": stats["steps"],
               "mean_loss": stats["loss"] / max(1, stats["steps"]),
               "kl_per_token": stats["kl"] / max(1, stats["tokens"]),
               "clip_fraction": stats["clipped"] / max(1, stats["tokens"]),
               "lr": a.lr, "beta": a.beta, "clip": a.clip,
               "mode": "gcca" if gcca_mode else "grpo"}
    json.dump(summary, open(os.path.join(a.out, "step_stats.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print(f"adapter -> {a.out}")


if __name__ == "__main__":
    main()
