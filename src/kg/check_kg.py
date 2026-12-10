from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.data.swe_refactor import load
from src.harness.build import WORK, commit_for, ensure_repo, make_worktree, remove_worktree
from src.kg.graph import CodeKG, build_kg

KG_DIR = Path("data/kg")
OUT = Path("data/kg_check.jsonl")
TARGET_FOUND = 0.98
TARGET_RECALL = 0.80


def is_covered(inst) -> bool | None:
    cov = getattr(inst, "coverageInfo", None)
    if not isinstance(cov, dict) or "LINE" not in cov:
        return None
    return cov["LINE"].get("covered", 0) > 0


def kg_for(inst, state: str = "before") -> CodeKG:
    repo = ensure_repo(inst)
    commit = commit_for(inst, state, repo)
    cache = KG_DIR / inst.projectName / f"{commit}.pkl.gz"
    if cache.exists():
        return CodeKG.load(cache)
    wt = make_worktree(repo, commit, WORK / f"kg-{inst.projectName}-{commit[:12]}")
    try:
        kg = build_kg(wt)
    finally:
        remove_worktree(repo, wt)
    kg.save(cache)
    return kg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-project", type=int, default=2)
    ap.add_argument("--project")
    a = ap.parse_args()

    by_proj = defaultdict(list)
    for i in sorted(load(), key=lambda x: x.uniqueId):
        by_proj[i.projectName].append(i)
    rows = []
    for proj in sorted(by_proj):
        if a.project and proj != a.project:
            continue
        for inst in by_proj[proj][: a.per_project]:
            kg = kg_for(inst)
            s = kg.stats
            nodes = kg.find_methods(inst.methodNameBefore)
            callers = sum(len(kg.callers(n)) for n in nodes)
            found_tests, how = set(), "none"
            for n in nodes:
                ts, h = kg.relevant_tests(n)
                found_tests.update(ts)
                if h == "graph" or (h == "convention" and how == "none"):
                    how = h
            tests = len(found_tests)
            row = {"project": proj, "uniqueId": inst.uniqueId, "type": inst.type,
                   "covered": is_covered(inst),
                   "found": bool(nodes), "callers": callers, "tests": tests, "tests_via": how,
                   "files": s.files, "types": s.types, "methods": s.methods, "test_methods": s.tests,
                   "parse_errors": s.parse_errors, "resolution": round(s.repo_resolution, 3),
                   "name_only_share": round(s.calls_name / max(1, s.calls_exact + s.calls_name), 3),
                   "seconds": s.seconds}
            rows.append(row)
            print(f"{'OK  ' if row['found'] else 'MISS'} {proj:18s} {inst.type:24s} files={s.files:5d} "
                  f"methods={s.methods:6d} resolved={row['resolution']:.0%} callers={callers:3d} "
                  f"tests={tests:3d} ({how}) {s.seconds:6.1f}s", flush=True)
            if not nodes:
                print(f"     want {inst.methodNameBefore}")
    with OUT.open("a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    if rows:
        found = sum(r["found"] for r in rows) / len(rows)
        res = sum(r["resolution"] for r in rows) / len(rows)
        via_graph = sum(r["tests_via"] == "graph" for r in rows) / len(rows)
        via_any = sum(r["tests"] > 0 for r in rows) / len(rows)
        print(f"\nfound: {found:.1%} (target {TARGET_FOUND:.0%})   mean call resolution: {res:.1%}")
        print(f"refactored methods with tests: {via_any:.1%} (graph {via_graph:.1%}, "
              f"+convention {via_any - via_graph:.1%})")
        cov = [r for r in rows if r["covered"] is True]
        unc = [r for r in rows if r["covered"] is False]
        if cov:
            rec = sum(r["tests"] > 0 for r in cov) / len(cov)
            print(f"test recall on methods covered by tests (JaCoCo): {rec:.1%}  (n={len(cov)})   "
                  f"target {TARGET_RECALL:.0%}")
        if unc:
            fp = sum(r["tests"] > 0 for r in unc) / len(unc)
            print(f"uncovered methods (no test executes them): n={len(unc)}, we still linked tests for {fp:.1%}")
        recall_ok = not cov or sum(r["tests"] > 0 for r in cov) / len(cov) >= TARGET_RECALL
        print("PASS" if found >= TARGET_FOUND and recall_ok else "BELOW TARGET")


if __name__ == "__main__":
    main()