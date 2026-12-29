from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

from src.agents.batch import _Worktree, pick_tasks
from src.agents.prompts import build_context, single_prompt
from src.data.swe_refactor import load
from src.kg.check_kg import kg_for
from src.kg.impact import predict_impact

RL = Path("data/rl")
CROSS_CLASS = {"Move Method", "Move And Rename Method", "Inline Method", "Move And Inline Method",
               "Extract And Move Method"}
EVAL_N = 50


def task_pool() -> tuple[list, set[str]]:
    eval_ids = {i.uniqueId for i in pick_tasks(EVAL_N)}
    pool = [i for i in load() if i.split == "train" and i.uniqueId not in eval_ids]
    return pool, eval_ids


MAX_PER_PROJECT = 0.25


def _capped(items: list, n: int) -> list:
    cap = max(1, int(MAX_PER_PROJECT * n))
    per_p: dict[str, int] = {}
    by_type: dict[str, list] = {}
    for i in items:
        by_type.setdefault(i.type, []).append(i)
    queues, out = list(by_type.values()), []
    while len(out) < n and any(queues):
        for q in queues:
            while q:
                i = q.pop(0)
                if per_p.get(i.projectName, 0) < cap:
                    per_p[i.projectName] = per_p.get(i.projectName, 0) + 1
                    out.append(i)
                    break
            if len(out) >= n:
                break
    return out


def choose(pool: list, n: int, seed: int) -> list:
    rng = random.Random(seed)
    cross = [i for i in pool if i.type in CROSS_CLASS]
    within = [i for i in pool if i.type not in CROSS_CLASS]
    rng.shuffle(cross)
    rng.shuffle(within)
    n_cross = round(n * 0.75)
    picked = _capped(cross, n_cross)
    return picked + _capped(within, n - len(picked))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--tasks", type=int, default=64)
    ap.add_argument("--samples", type=int, default=8, help="G: samples per task (drawn on the GPU)")
    a = ap.parse_args()
    out = RL / f"round_{a.round:03d}"
    out.mkdir(parents=True, exist_ok=True)
    pool, eval_ids = task_pool()
    tasks = choose(pool, a.tasks, seed=1000 + a.round)
    rows, kept = [], []
    for inst in tasks:
        try:
            kg = kg_for(inst, "before")
            with _Worktree(inst) as wt:
                ctx = build_context(kg, predict_impact(kg, inst), wt, inst.type, inst.description,
                                    anchor=inst.filePathBefore)
        except Exception as e:
            print(f"ERR  {inst.projectName:18s} {inst.type:24s} {repr(e)[:120]}", flush=True)
            continue
        rows.append({"id": inst.uniqueId, "prompt": single_prompt(ctx), "ctx": asdict(ctx)})
        kept.append(inst)
        print(f"ok   {inst.projectName:18s} {inst.type}", flush=True)
    with (out / "prompts.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "prompt": r["prompt"]}) + "\n")
    (out / "contexts.jsonl").write_text("".join(json.dumps({"id": r["id"], "ctx": r["ctx"]}) + "\n" for r in rows))
    meta = {"round": a.round, "samples": a.samples, "eval_tasks_excluded": len(eval_ids),
            "tasks": [{"id": i.uniqueId, "project": i.projectName, "type": i.type,
                       "cross_class": i.type in CROSS_CLASS} for i in kept]}
    (out / "tasks.json").write_text(json.dumps(meta, indent=1))
    n_cross = sum(t["cross_class"] for t in meta["tasks"])
    print(f"\n{len(kept)} tasks ({n_cross} cross-class, {len(kept) - n_cross} Extract Method) "
          f"-> {out / 'prompts.jsonl'}; G = {a.samples} -> {len(kept) * a.samples} rollouts on the GPU")


if __name__ == "__main__":
    main()
