from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.agents.batch import _Worktree, load_states
from src.data.swe_refactor import load
from src.kg.check_kg import kg_for
from src.harness.build import commit_for, ensure_repo, host_path
from src.verify.patch import Patch, developer_patch
from src.verify.stack import verify

RUNS = Path("data/agents")


def run_one(inst, files: dict[str, str | None]) -> dict:
    kg = kg_for(inst, "before")
    with _Worktree(inst) as wt:
        rep = verify(inst, kg, wt, Patch(dict(files)), run_tests=True)
    t = rep.checks.get("tests")
    return {"uid": inst.uniqueId, "project": inst.projectName, "type": inst.type,
            "passed": rep.passed, "first_failure": rep.first_failure,
            "tier": (t.detail.get("tier") if t else None),
            "seconds": (t.detail.get("seconds") if t else None),
            "reasons": [r for c in rep.checks.values() if not c.ok for r in c.reasons][:3],
            "log_tail": (t.detail.get("log_tail", "") if t else "")[-1500:]}


def tests_only(inst, files: dict) -> dict:
    from src.kg.test_select import select_tests
    from src.verify.patch import apply_patch
    from src.verify.stack import _baseline, check_tests
    kg = kg_for(inst, "before")
    nodes = [n for n in kg.find_methods(inst.methodNameBefore) if not kg.g.nodes[n]["is_constructor"]]
    with _Worktree(inst) as wt:
        sel = select_tests(kg, nodes)
        if sel.tests:
            _baseline(inst, wt, sel, inst.compileJDK or 17)
        problems = apply_patch(wt, Patch(dict(files)))
        if problems:
            return {"passed": False, "reasons": problems, "log_tail": ""}
        c = check_tests(inst, kg, wt, nodes, [p for p, v in files.items() if v is not None])
    return {"passed": c.ok, "reasons": c.reasons, "tier": c.detail.get("tier"),
            "log_tail": c.detail.get("log_tail", "")}


def control(run: str, by_id: dict) -> None:
    src = RUNS / run / "tests.jsonl"
    failed = [r for r in map(json.loads, src.read_text().splitlines()) if r and not r["passed"]]
    print(f"control for {len(failed)} failed agent patches in '{run}'")
    for r in failed:
        inst = by_id[r["uid"]]
        repo = ensure_repo(inst)
        a, b = commit_for(inst, "before", repo), commit_for(inst, "after", repo)
        dev = developer_patch(Path(host_path(repo)), a, b, java_only=False)   # + poms, grammars
        try:
            empty = tests_only(inst, {})
            d = tests_only(inst, dict(dev.files))
        except Exception as e:
            empty = d = {"passed": False, "reasons": [repr(e)[:150]], "tier": None}
        if not empty["passed"]:
            verdict = "HARNESS (before fails)"
        else:
            verdict = "agent's fault" if d["passed"] else "dev patch fails"
        bad = empty if not empty["passed"] else (d if not d["passed"] else None)
        if bad and bad.get("log_tail"):
            errs = [l for l in bad["log_tail"].splitlines() if "[ERROR]" in l and "Help" not in l][:4]
            print("     " + "\n     ".join(errs))
        print(f"  developer {'PASS' if d['passed'] else 'FAIL'}  {verdict:22s} {inst.projectName:15s} "
              f"{inst.type:24s} {(d['reasons'] or [''])[0][:60]}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--control", action="store_true", help="run developer patches for failed tasks")
    ap.add_argument("--log", metavar="UID_PREFIX", help="print the build log tail of one failed patch")
    a = ap.parse_args()
    if a.control or a.log:
        by_id = {i.uniqueId: i for i in load()}
        for run in a.runs:
            if a.control:
                control(run, by_id)
            if a.log:
                st = load_states(run)
                uid = next(u for u in st if u.startswith(a.log))
                kg = kg_for(by_id[uid], "before")
                with _Worktree(by_id[uid]) as wt:
                    rep = verify(by_id[uid], kg, wt, Patch(dict(st[uid].files)), run_tests=True)
                t = rep.checks.get("tests")
                print((t.detail.get("log_tail") if t else None) or rep.to_dict())
        return
    by_id = {i.uniqueId: i for i in load()}
    summary = {}
    for run in a.runs:
        out = RUNS / run / "tests.jsonl"
        done = {}
        if out.exists():
            done = {r["uid"]: r for r in map(json.loads, out.read_text().splitlines()) if r}
        states = load_states(run)
        static_ok = [s for s in states.values() if s.done and s.outcome == "static: pass"]
        for s in static_ok:
            if s.uid in done:
                continue
            inst = by_id[s.uid]
            try:
                r = run_one(inst, s.files)
            except Exception as e:
                r = {"uid": s.uid, "project": inst.projectName, "type": inst.type, "passed": False,
                     "first_failure": "error", "tier": None, "seconds": None, "reasons": [repr(e)[:200]]}
            done[s.uid] = r
            with out.open("a") as f:
                f.write(json.dumps(r) + "\n")
            print(f"{run:9s} {'PASS' if r['passed'] else 'FAIL'} {r['project']:15s} {r['type']:24s} "
                  f"{r['tier'] or '-':12s} {(r['reasons'] or [''])[0][:70]}", flush=True)
        per_type = defaultdict(lambda: [0, 0])
        for r in done.values():
            per_type[r["type"]][0] += r["passed"]
            per_type[r["type"]][1] += 1
        summary[run] = (len(states), len(static_ok), sum(r["passed"] for r in done.values()), per_type)

    print(f"\n{'run':10s} {'tasks':>5s} {'static':>7s} {'tests':>6s}  test pass rate (of all tasks)")
    for run, (n, st, ok, per_type) in summary.items():
        print(f"{run:10s} {n:5d} {st:7d} {ok:6d}  {ok / max(n, 1):.0%}")
        for t, (p, m) in sorted(per_type.items()):
            print(f"    {t:24s} {p}/{m} static-pass patches also pass tests")


if __name__ == "__main__":
    main()