from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from src.data.swe_refactor import load
from src.harness.build import RESULTS, WORK, commit_for, ensure_repo, make_worktree, remove_worktree
from src.harness.mutate import mutate_method
from src.harness.targeted import command_for, run_targeted
from src.kg.check_kg import is_covered, kg_for
from src.kg.test_select import select_tests

OUT = Path("data/targeted_check.jsonl")
TARGET_KILL, TARGET_SPEEDUP = 0.80, 3.0


def full_build_seconds() -> dict[str, float]:
    out: dict[str, float] = {}
    if RESULTS.exists():
        for line in RESULTS.open():
            r = json.loads(line)
            if r.get("ok"):
                out[r["project"]] = r["seconds"]
    return out


def evaluate(inst, k: int) -> dict:
    kg = kg_for(inst, "before")
    nodes = [n for n in kg.find_methods(inst.methodNameBefore) if not kg.g.nodes[n]["is_constructor"]]
    row = {"project": inst.projectName, "uniqueId": inst.uniqueId, "type": inst.type,
           "covered": is_covered(inst)}
    if not nodes:
        return {**row, "status": "no-method"}
    sel = select_tests(kg, nodes, k=k)
    row.update({"selected": len(sel.tests), "via": sel.via,
                "nearest": min((t.distance for t in sel.tests), default=None)})
    repo = ensure_repo(inst)
    commit = commit_for(inst, "before", repo)
    wt = make_worktree(repo, commit, WORK / f"tgt-{inst.uniqueId[:40]}")
    try:
        jdk = inst.compileJDK or 17

        def compile_only(reason: str) -> dict:
            files = [kg.g.nodes[n]["file"] for n in nodes]
            row["command"], row["modules"] = command_for(wt, sel, inst.projectName, True, files)
            b = run_targeted(wt, sel, inst.projectName, jdk, True, files)
            row.update({"base_ok": b.ok, "base_seconds": b.seconds, "fallback_reason": reason,
                        "status": "compile-only" if b.ok else "compile-only-failed"})
            if not b.ok:
                row["log_tail"] = b.log_tail[-800:]
            return row

        if not sel.tests:
            files = [kg.g.nodes[n]["file"] for n in nodes]
            row["command"], row["modules"] = command_for(wt, sel, inst.projectName, True, files)
            base = run_targeted(wt, sel, inst.projectName, jdk, True, files)
            row.update({"base_ok": base.ok, "base_seconds": base.seconds,
                        "status": "compile-only" if base.ok else "compile-only-failed"})
            if not base.ok:
                row["log_tail"] = base.log_tail[-800:]
            return row
        row["command"], row["modules"] = command_for(wt, sel, inst.projectName)
        base = run_targeted(wt, sel, inst.projectName, jdk)
        row.update({"base_ok": base.ok, "base_total": base.total, "base_passed": len(base.passed_ids),
                    "base_seconds": base.seconds})
        if base.ok and not base.passed_ids:
            return compile_only("selected tests did not run")
        if not base.ok:
            row["status"] = "baseline-failed"
            row["log_tail"] = base.log_tail[-800:]
            return row
        mutated = 0
        for n in sorted(nodes, key=lambda x: (kg.g.nodes[x]["file"], -kg.g.nodes[x]["start"])):
            node = kg.g.nodes[n]
            mutated += mutate_method(wt / node["file"], node["name"], node["start"])
        row["mutated_overloads"] = mutated
        if not mutated:
            return {**row, "status": "not-mutable"}
        mut = run_targeted(wt, sel, inst.projectName, jdk)
        if not mut.ok:
            return {**row, "status": "mutant-build-failed", "mut_log_tail": mut.log_tail[-800:]}
        killers = sorted(base.passed_ids & mut.failed)
        row.update({"mut_seconds": mut.seconds, "killed": bool(killers), "killers": killers[:3],
                    "status": "done"})
        return row
    finally:
        remove_worktree(repo, wt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-project", type=int, default=2)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--project")
    ap.add_argument("--split", choices=["train", "all"], default="train")
    a = ap.parse_args()

    by_proj = defaultdict(list)
    for i in sorted(load(), key=lambda x: x.uniqueId):
        if a.split == "train" and i.split != "train":
            continue
        by_proj[i.projectName].append(i)
    rows = []
    for proj in sorted(by_proj):
        if a.project and proj != a.project:
            continue
        pool = sorted(by_proj[proj], key=lambda i: (is_covered(i) is not True, i.uniqueId))
        for inst in pool[: a.per_project]:
            try:
                r = evaluate(inst, a.k)
            except Exception as e:
                r = {"project": proj, "uniqueId": inst.uniqueId, "status": "error", "error": repr(e)[:300]}
            rows.append(r)
            with OUT.open("a") as f:
                f.write(json.dumps(r) + "\n")
            st = r["status"]
            extra = (f"killed={r['killed']} base={r['base_seconds']}s mut={r['mut_seconds']}s "
                     f"passed={r['base_passed']} via={r['via']} d={r['nearest']}" if st == "done"
                     else f"base={r['base_seconds']}s" if st == "compile-only"
                     else r.get("error", ""))
            print(f"{st:22s} {proj:18s} {r.get('type', ''):24s} sel={r.get('selected', 0):2d} {extra}", flush=True)
            if st in ("baseline-failed", "compile-only-failed"):
                print("     " + r.get("log_tail", "")[-300:].replace("\n", "\n     "))

    done = [r for r in rows if r["status"] == "done"]
    print(f"\ninstances: {len(rows)}  done: {len(done)}  "
          + "  ".join(f"{s}: {sum(r['status'] == s for r in rows)}"
                      for s in sorted({r['status'] for r in rows}) if s != "done"))
    if not done:
        return
    kill = sum(r["killed"] for r in done) / len(done)
    cov = [r for r in done if r["covered"] is True]
    print(f"kill rate: {kill:.1%} (n={len(done)})")
    if cov:
        kc = sum(r["killed"] for r in cov) / len(cov)
        print(f"kill rate on JaCoCo-covered methods: {kc:.1%} (n={len(cov)}, target {TARGET_KILL:.0%})")
    fb = full_build_seconds()
    speed = [fb[r["project"]] / r["base_seconds"] for r in done if r["project"] in fb and r["base_seconds"] > 0]
    times = [r["base_seconds"] for r in done]
    print(f"targeted run time: median {statistics.median(times):.0f}s, max {max(times):.0f}s")
    if speed:
        print(f"speed-up vs full build: median {statistics.median(speed):.1f}x (target {TARGET_SPEEDUP:.0f}x)")
    co = [r for r in rows if r["status"] == "compile-only"]
    usable = len(done) + len(co)
    print(f"reward available: {usable}/{len(rows)} ({usable / len(rows):.0%}): tests {len(done)}, "
          f"compile-only {len(co)}")
    ok_kill = (kc if cov else kill) >= TARGET_KILL
    ok_speed = not speed or statistics.median(speed) >= TARGET_SPEEDUP
    print("PASS" if ok_kill and ok_speed else "BELOW TARGET")


if __name__ == "__main__":
    main()