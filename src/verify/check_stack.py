from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.data.swe_refactor import load
from src.harness.build import WORK, commit_for, ensure_repo, host_path, make_worktree, remove_worktree
from src.kg.check_kg import kg_for
from src.kg.impact import NEEDS_CALLERS, predict_impact
from src.verify.patch import developer_patch
from src.verify.stack import verify

OUT = Path("data/stack_check.jsonl")
TARGET_POS, TARGET_NEG = 0.90, 0.90


def _run(inst, kg, repo, commit, patch, tests: bool, tag: str):
    wt = make_worktree(repo, commit, WORK / f"vs-{tag}-{inst.uniqueId[:36]}")
    try:
        return verify(inst, kg, wt, patch, run_tests=tests)
    finally:
        remove_worktree(repo, wt)


def evaluate(inst, tests: bool) -> dict:
    kg = kg_for(inst, "before")
    repo = ensure_repo(inst)
    a, b = commit_for(inst, "before", repo), commit_for(inst, "after", repo)
    patch = developer_patch(Path(host_path(repo)), a, b)
    row = {"project": inst.projectName, "uniqueId": inst.uniqueId, "type": inst.type,
           "patch_files": len(patch.files)}
    pos = _run(inst, kg, repo, a, patch, tests, "pos")
    row.update({"pos_passed": pos.passed, "pos_fail": pos.first_failure, "pos": pos.to_dict()})
    imp = predict_impact(kg, inst)
    row["tangled_files"] = sum(p not in imp.files for p in patch.files)
    # negative: leave out a file the refactoring needs
    src_file = inst.filePathBefore
    caller_files = sorted({kg.g.nodes[n]["file"] for n, r in imp.methods.items()
                           if r in ("caller", "target-caller")} & set(patch.files) - {src_file})
    if inst.type in NEEDS_CALLERS and caller_files:
        drop, why = caller_files[0], "caller"
    elif src_file in patch.files:
        drop, why = src_file, "source"
    else:
        row.update({"neg_skipped": True, "neg_caught": None})
        return row
    row.update({"neg_dropped": drop, "neg_kind": why})
    neg = _run(inst, kg, repo, a, patch.without(drop), False, "neg")
    row.update({"neg_dropped": drop, "neg_caught": not neg.passed, "neg_fail": neg.first_failure,
                "neg": neg.to_dict()})
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-project", type=int, default=3)
    ap.add_argument("--tests", action="store_true")
    ap.add_argument("--project")
    ap.add_argument("--split", choices=["train", "test"], default="train",
                    help="test = held-out check of the verifier on unseen developer patches (step 4.0); "
                         "run it once and do not tune rules on what it shows")
    a = ap.parse_args()
    global OUT
    if a.split == "test":
        OUT = Path("data/stack_check_test.jsonl")
    by_proj = defaultdict(list)
    for i in sorted(load(), key=lambda x: x.uniqueId):
        if i.split == a.split:
            by_proj[i.projectName].append(i)
    rows = []
    for proj in sorted(by_proj):
        if a.project and proj != a.project:
            continue
        seen, picked = set(), []
        for i in by_proj[proj]:
            if i.type not in seen:
                picked.append(i)
                seen.add(i.type)
        picked += [i for i in by_proj[proj] if i not in picked]
        for inst in picked[: a.per_project]:
            try:
                r = evaluate(inst, a.tests)
            except Exception as e:
                r = {"project": proj, "uniqueId": inst.uniqueId, "type": inst.type, "error": repr(e)[:300]}
            rows.append(r)
            with OUT.open("a") as f:
                f.write(json.dumps(r) + "\n")
            if "error" in r:
                print(f"ERR  {proj:18s} {inst.type:24s} {r['error']}", flush=True)
                continue
            neg_s = "skipped" if r["neg_caught"] is None else ("caught" if r["neg_caught"] else "MISSED")
            print(f"{'PASS' if r['pos_passed'] else 'FAIL'}/{neg_s} {proj:18s} {inst.type:24s} "
                  f"files={r['patch_files']} tangled={r['tangled_files']}", flush=True)
            if not r["pos_passed"]:
                print(f"     developer patch failed {r['pos_fail']}: {r['pos'][r['pos_fail']]['reasons'][:2]}")
            if r["neg_caught"] is False:
                print(f"     incomplete patch (dropped {r['neg_kind']} file {r['neg_dropped']}) passed")
    ok = [r for r in rows if "error" not in r]
    if not ok:
        return
    pos = sum(r["pos_passed"] for r in ok) / len(ok)
    negs = [r for r in ok if r["neg_caught"] is not None]
    neg = sum(r["neg_caught"] for r in negs) / len(negs) if negs else 1.0
    tang = [r for r in ok if r["tangled_files"]]
    print(f"\ninstances: {len(ok)}  errors: {len(rows) - len(ok)}")
    print(f"developer patches passing: {pos:.1%} (target {TARGET_POS:.0%})")
    print(f"incomplete patches caught: {neg:.1%} (n={len(negs)}, target {TARGET_NEG:.0%})")
    print(f"tangled commits (files outside the impact set): {len(tang)}/{len(ok)}, "
          f"median extra files {sorted(r['tangled_files'] for r in tang)[len(tang) // 2] if tang else 0}")
    by_type = defaultdict(list)
    for r in ok:
        by_type[r["type"]].append(r)
    for t, rs in sorted(by_type.items()):
        ns = [r for r in rs if r["neg_caught"] is not None]
        print(f"  {t:26s} pass {sum(r['pos_passed'] for r in rs)}/{len(rs)}   "
              f"caught {sum(r['neg_caught'] for r in ns)}/{len(ns)}")
    print("PASS" if pos >= TARGET_POS and neg >= TARGET_NEG else "BELOW TARGET")


if __name__ == "__main__":
    main()
