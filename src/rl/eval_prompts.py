from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from src.agents.batch import _Worktree
from src.agents.prompts import build_context, single_prompt
from src.kg.check_kg import kg_for
from src.kg.impact import predict_impact
from src.rl.rollouts import EVAL_N, RL, CROSS_CLASS, pick_tasks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=900)
    a = ap.parse_args()
    out = RL / f"round_{a.round:03d}"
    out.mkdir(parents=True, exist_ok=True)
    rows, kept = [], []
    for inst in pick_tasks(EVAL_N):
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
    (out / "prompts.jsonl").write_text("".join(json.dumps({"id": r["id"], "prompt": r["prompt"]}) + "\n" for r in rows))
    (out / "contexts.jsonl").write_text("".join(json.dumps({"id": r["id"], "ctx": r["ctx"]}) + "\n" for r in rows))
    (out / "tasks.json").write_text(json.dumps({"round": a.round, "eval": True, "tasks": [
        {"id": i.uniqueId, "project": i.projectName, "type": i.type,
         "cross_class": i.type in CROSS_CLASS} for i in kept]}, indent=1))
    print(f"\n{len(kept)} eval tasks -> {out / 'prompts.jsonl'}")


if __name__ == "__main__":
    main()
