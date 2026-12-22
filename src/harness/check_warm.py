from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from src.data.swe_refactor import load
from src.harness.build import WORK, commit_for, ensure_repo, host_path, make_worktree, remove_worktree
from src.harness.targeted import clear_reports, run_targeted
from src.harness.warm import COLD_ONLY, WarmPool
from src.kg.check_kg import kg_for
from src.kg.impact import predict_impact
from src.kg.test_select import select_tests
from src.verify.patch import developer_patch

OUT = Path("data/warm_check.jsonl")
TARGET_SLOW, TARGET_MEDIAN = 60.0, 15.0


def _same(a, b) -> bool:
    return a.ok == b.ok and a.total == b.total and a.failed == b.failed

DIAG = False

def diagnose(box, sel, compile_only, files) -> dict:
    import time
    from src.harness.targeted import command_for
    out = {}
    cc, _ = command_for(box.root, sel, box.project, True, files)
    tc, _ = command_for(box.root, sel, box.project, compile_only, files)
    plain = " --console=plain" if box.tool == "gradle" else ""
    rerun = " --rerun" if box.tool == "gradle" else ""        # Gradle 7.6+: rerun only the named task
    steps = (("noop", cc, None), ("compile", cc, f"echo '// graft-diag' >> {files[0]}"),
             ("tests", tc.replace(" test ", f" test{rerun} "), None))
    for label, cmd, prep in steps:
        if prep:
            box.exec(prep)
        clear_reports(box.root)
        t0 = time.time()
        _, log = box.exec(box._warm_command(cmd) + plain)
        out[f"{label}_s"] = round(time.time() - t0, 1)
        ran = [l.split()[2] for l in log.splitlines()
               if l.startswith("> Task ") and not l.rstrip().endswith(("UP-TO-DATE", "NO-SOURCE", "SKIPPED", "FROM-CACHE"))]
        out[f"{label}_tasks"] = ran[-8:]
        out[f"{label}_summary"] = [l for l in log.splitlines() if "actionable task" in l or l.startswith("BUILD ")][-2:]
    box.reset()
    _, mem = box.exec("free -m | sed -n 2p; nproc", timeout=30)
    out["vm"] = " ".join(mem.split())
    return out


def evaluate(inst, pool: WarmPool) -> dict:
    kg = kg_for(inst, "before")
    imp = predict_impact(kg, inst)
    sel = select_tests(kg, list(imp.source_nodes))
    compile_only = not sel.tests
    files = [inst.filePathBefore]
    repo = ensure_repo(inst)
    a, b = commit_for(inst, "before", repo), commit_for(inst, "after", repo)

    wt = make_worktree(repo, a, WORK / f"cold-{inst.uniqueId[:36]}")
    try:
        cold = run_targeted(wt, sel, inst.projectName, inst.compileJDK or 17, compile_only, files)
    finally:
        remove_worktree(repo, wt)

    box = pool.get(inst)
    warm1 = box.run(sel, compile_only, files)
    patch = developer_patch(Path(host_path(repo)), a, b)
    box.apply(patch)
    patched = box.run(sel, compile_only, files)
    clean = box.reset()
    warm2 = box.run(sel, compile_only, files)
    diag = diagnose(box, sel, compile_only, files) if DIAG else {}
    return {**diag, "project": inst.projectName, "uniqueId": inst.uniqueId, "compile_only": compile_only,
            "tests": cold.total, "cold_s": cold.seconds, "warm1_s": warm1.seconds,
            "patched_s": patched.seconds, "warm_s": warm2.seconds, "same": _same(cold, warm2),
            "clean_after_reset": clean, "cold_failed": sorted(cold.failed)[:5],
            "warm_failed": sorted(warm2.failed)[:5]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project")
    ap.add_argument("--diagnose", action="store_true", help="break warm time into config / compile / tests")
    args = ap.parse_args()
    global DIAG
    DIAG = args.diagnose
    seen, picked = set(), []
    for i in sorted(load(), key=lambda x: x.uniqueId):
        if args.project:
            if i.projectName != args.project:
                continue
        elif i.projectName in COLD_ONLY:
            continue
        if i.split == "train" and i.projectName not in seen:
            seen.add(i.projectName)
            picked.append(i)
    rows = []
    with WarmPool() as pool:
        for inst in picked:
            try:
                r = evaluate(inst, pool)
            except Exception as e:
                r = {"project": inst.projectName, "uniqueId": inst.uniqueId, "error": repr(e)[:300]}
            rows.append(r)
            with OUT.open("a") as f:
                f.write(json.dumps(r) + "\n")
            if "error" in r:
                print(f"ERR  {r['project']:18s} {r['error']}", flush=True)
                continue
            print(f"{'SAME' if r['same'] else 'DIFF'} {'clean' if r['clean_after_reset'] else 'DIRTY'} "
                  f"{r['project']:18s} cold {r['cold_s']:6.1f}s  warm-up {r['warm1_s']:6.1f}s  "
                  f"warm {r['warm_s']:6.1f}s  ({r['cold_s'] / max(r['warm_s'], 0.1):4.1f}x)"
                  f"{'  compile-only' if r['compile_only'] else ''}", flush=True)
            if DIAG:
                for k in ("noop", "compile", "tests"):
                    print(f"     {k:8s} {r[k + '_s']:6.1f}s  {r[k + '_summary']}")
                    print(f"              executed: {r[k + '_tasks']}")
            if DIAG:
                print(f"     VM (Mem: total used free ... / CPUs): {r['vm']}")
            if not r["same"]:
                print(f"     cold failed {r['cold_failed']}  warm failed {r['warm_failed']}")
    ok = [r for r in rows if "error" not in r]
    if not ok:
        return
    slow = [r["warm_s"] for r in ok if r["project"] == "hibernate-orm"]
    rest = [r["warm_s"] for r in ok if r["project"] != "hibernate-orm"]
    same = sum(r["same"] for r in ok)
    clean = sum(r["clean_after_reset"] for r in ok)
    med = statistics.median(rest) if rest else 0.0
    print(f"\ntasks: {len(ok)}  errors: {len(rows) - len(ok)}")
    print(f"results identical to cold: {same}/{len(ok)}")
    print(f"clean after reset:         {clean}/{len(ok)}")
    if slow:
        print(f"hibernate-orm warm reward: {slow[0]:.1f}s (target < {TARGET_SLOW:.0f}s)")
    if rest:
        print(f"other projects, median:    {med:.1f}s (target < {TARGET_MEDIAN:.0f}s)")
    passed = (same == len(ok) and clean == len(ok) and all(s < TARGET_SLOW for s in slow)
              and (not rest or med < TARGET_MEDIAN))
    print("PASS" if passed else "NOT YET")


if __name__ == "__main__":
    main()