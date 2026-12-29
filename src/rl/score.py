from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from src.agents.batch import _Worktree
from src.agents.prompts import Context, Snippet, apply_edits, context_files, parse_edits
from src.data.swe_refactor import load
from src.kg.check_kg import kg_for
from src.verify.patch import Patch
from src.rl import gcca
from src.verify.stack import verify

RL = Path("data/rl")
STAGES = ["blocks", "apply", "parse", "ast", "kg", "deps", "imports", "pass"]
EPS = 1e-6


def _ctx(d: dict) -> Context:
    d = dict(d)
    d["source"] = [Snippet(**s) for s in d["source"]]
    d["callers"] = [Snippet(**s) for s in d["callers"]]
    if d.get("target_tail"):
        d["target_tail"] = Snippet(**d["target_tail"])
    return Context(**d)


PARTIAL = 0.2

def reward_of(kind: str, passed: bool, goals: list) -> float:
    if passed:
        return 1.0
    if kind == "binary" or not goals:
        return 0.0
    return PARTIAL * sum(ok for _, ok in goals) / len(goals)


def score_one(inst, kg, root: Path, ctx: Context, answer: str, kind: str = "binary"):
    edits = parse_edits(answer)
    if not edits:
        return 0.0, "blocks", ["no edit blocks"], []
    files, problems = apply_edits(root, edits, None, context_files(ctx))
    if problems:
        return 0.0, "apply", problems[:2], []
    saved = {p: ((root / p).read_text(errors="replace") if (root / p).exists() else None) for p in files}
    try:
        rep = verify(inst, kg, root, Patch(dict(files)), run_tests=False)
    finally:
        for p, old in saved.items():
            if old is None:
                (root / p).unlink(missing_ok=True)
            else:
                (root / p).write_text(old)
    goals = [[g, bool(ok)] for g, ok in rep.subgoals]
    if rep.passed:
        return 1.0, "pass", [], goals
    first = rep.first_failure or "?"
    return (reward_of(kind, False, goals), first,
            [r for c in rep.checks.values() if not c.ok for r in c.reasons][:2], goals)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--reward", choices=["binary", "subgoal"], default="binary")
    ap.add_argument("--gcca", action="store_true",
                    help="also compute per-block counterfactual credit (src/rl/gcca.py) -> rewards_gcca.jsonl")
    a = ap.parse_args()
    if a.gcca and a.reward != "subgoal":
        raise SystemExit("--gcca needs --reward subgoal (block credit is measured in sub-goal reward)")
    d = RL / f"round_{a.round:03d}"
    prompts = {r["id"]: r["prompt"] for r in map(json.loads, (d / "prompts.jsonl").read_text().splitlines())}
    ctxs = {r["id"]: _ctx(r["ctx"]) for r in map(json.loads, (d / "contexts.jsonl").read_text().splitlines())}
    groups = defaultdict(list)
    for line in Path(a.rollouts).expanduser().read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            groups[r["id"]].append(r)
    by_id = {i.uniqueId: i for i in load()}
    out = d / ("rewards_gcca.jsonl" if a.gcca else
               "rewards.jsonl" if a.reward == "binary" else f"rewards_{a.reward}.jsonl")
    done = set()
    if out.exists():
        done = {r["id"] for r in map(json.loads, out.read_text().splitlines()) if r}
    for uid, samples in groups.items():
        if uid in done or uid not in ctxs:
            continue
        inst = by_id[uid]
        kg = kg_for(inst, "before")
        scored = []
        gc = {}
        with _Worktree(inst) as wt:
            for s in sorted(samples, key=lambda x: x["sample"]):
                rew, stage, why, goals = score_one(inst, kg, wt, ctxs[uid], s["answer"], a.reward)
                scored.append((s, rew, stage, why, goals))
                if a.gcca:
                    fn = lambda txt: score_one(inst, kg, wt, ctxs[uid], txt, a.reward)[0]
                    gc[s["sample"]] = gcca.credits(s["answer"], rew, fn)
        rs = [x[1] for x in scored]
        mu, sd = statistics.fmean(rs), statistics.pstdev(rs)
        with out.open("a") as f:
            for s, rew, stage, why, goals in scored:
                row = {"id": uid, "sample": s["sample"], "type": inst.type,
                       "project": inst.projectName, "prompt": prompts[uid],
                       "completion": s["answer"], "reward": rew, "stage": stage,
                       "advantage": (rew - mu) / (sd + EPS) if sd > 0 else 0.0,
                       "why": why, "subgoals": goals}
                if a.gcca:
                    spans, cs = gc[s["sample"]]
                    row.update({"block_spans": spans, "block_credit": cs,
                                "block_adv": gcca.block_advantages(cs, sd)})
                f.write(json.dumps(row) + "\n")
        stages = ",".join(x[2] for x in scored)
        full = sum(r == 1.0 for r in rs)
        print(f"{full}/{len(rs)} pass  {inst.projectName:15s} {inst.type:24s} "
              f"rewards {','.join(f'{r:.2f}' for r in rs)}", flush=True)

    rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
    per_task = defaultdict(list)
    for r in rows:
        per_task[(r["type"], r["id"])].append(r["reward"])
    by_type = defaultdict(lambda: {"tasks": 0, "samples": 0, "pass": 0, "any": 0, "spread": 0})
    for (t, _), rs in per_task.items():
        b = by_type[t]
        b["tasks"] += 1
        b["samples"] += len(rs)
        b["pass"] += sum(r == 1.0 for r in rs)
        b["any"] += any(r == 1.0 for r in rs)
        b["spread"] += len(set(rs)) > 1
    print(f"\n{'type':24s} {'tasks':>5s} {'pass@1':>7s} {'pass@G':>7s} {'spread':>7s}")
    tot = {"tasks": 0, "samples": 0, "pass": 0, "any": 0, "spread": 0}
    for t, b in sorted(by_type.items()):
        print(f"{t:24s} {b['tasks']:5d} {b['pass'] / b['samples']:7.1%} {b['any']:4d}/{b['tasks']:<2d} "
              f"{b['spread']:4d}/{b['tasks']}")
        for k in tot:
            tot[k] += b[k]
    print(f"{'all':24s} {tot['tasks']:5d} {tot['pass'] / max(tot['samples'], 1):7.1%} "
          f"{tot['any']:4d}/{tot['tasks']:<2d} {tot['spread']:4d}/{tot['tasks']}")
    stage_counts = defaultdict(int)
    for r in rows:
        stage_counts[r["stage"]] += 1
    print("where samples stopped: " + "  ".join(f"{s}: {stage_counts[s]}" for s in STAGES if stage_counts[s]))
    print(f"\ngroups with reward spread (GRPO learns only from these): {tot['spread']}/{tot['tasks']}")
    if any("block_adv" in r for r in rows):
        by_g = defaultdict(list)
        for r in rows:
            by_g[r["id"]].append(r)
        gcca_only = sum(1 for g in by_g.values()
                        if len({x["reward"] for x in g}) == 1
                        and any(abs(v) > 1e-8 for x in g for v in x.get("block_adv", [])))
        with_credit = sum(any(abs(v) > 1e-8 for v in r.get("block_adv", [])) for r in rows)
        print(f"GCCA: {with_credit}/{len(rows)} samples with block credit; "
              f"{gcca_only} groups without spread that GCCA can still learn from")
    goal_stats = defaultdict(lambda: [0, 0])
    for r in rows:
        for g, ok in r.get("subgoals") or []:
            goal_stats[(r["type"], g)][0] += ok
            goal_stats[(r["type"], g)][1] += 1
    if goal_stats:
        print("\nsub-goals met (share of samples):")
        for (t, g), (k, n) in sorted(goal_stats.items()):
            print(f"  {t:24s} {g:24s} {k / n:6.1%}")


if __name__ == "__main__":
    main()
