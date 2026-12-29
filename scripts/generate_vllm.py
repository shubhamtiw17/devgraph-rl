from __future__ import annotations

import argparse
import json

DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
SYSTEM = "You are an expert Java developer. Follow the requested output format exactly."


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch", nargs="?")
    ap.add_argument("answers", nargs="?")
    ap.add_argument("--many", nargs="+", help="several batch files; one model load for all")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tp", type=int, default=1, help="tensor parallel size (2 on Kaggle T4 x2)")
    ap.add_argument("--max-len", type=int, default=16384, help="prompt + answer tokens")
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=1, help="samples per prompt (GRPO group size G)")
    ap.add_argument("--lora", default=None, help="LoRA adapter folder (from sft_lora.py) on top of --model")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams

    import os
    jobs = []
    if a.many:
        for path in a.many:
            jobs.append((path, os.path.join(a.outdir, os.path.basename(path).replace("batch_", "answers_", 1))))
    else:
        jobs.append((a.batch, a.answers))
    extra = {"enable_lora": True, "max_lora_rank": 64} if a.lora else {}
    llm = LLM(model=a.model, dtype="float16", tensor_parallel_size=a.tp,
              max_model_len=a.max_len, gpu_memory_utilization=0.90, seed=a.seed, **extra)
    lora = None
    if a.lora:
        from vllm.lora.request import LoRARequest
        lora = LoRARequest("graft", 1, a.lora)
    params = SamplingParams(n=a.n, temperature=a.temperature, top_p=0.95, max_tokens=a.max_new, seed=a.seed)
    for src, dst in jobs:
        rows = [json.loads(l) for l in open(src) if l.strip()]
        convs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["prompt"]}] for r in rows]
        outs = llm.chat(convs, params, lora_request=lora)
        with open(dst, "w") as f:
            for r, o in zip(rows, outs):
                for k, c in enumerate(o.outputs):
                    f.write(json.dumps({"id": r["id"], "sample": k, "answer": c.text,
                                        "finish": c.finish_reason, "model": a.model,
                                        "lora": a.lora}) + "\n")
        cut = sum(c.finish_reason == "length" for o in outs for c in o.outputs)
        print(f"{sum(len(o.outputs) for o in outs)} answers for {len(rows)} prompts written to {dst} "
              f"({cut} hit the length limit)")


if __name__ == "__main__":
    main()
