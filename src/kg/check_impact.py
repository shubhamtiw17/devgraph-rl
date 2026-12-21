from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from src.data.swe_refactor import load
from src.harness.build import commit_for, ensure_repo, host_path
from src.kg.check_kg import kg_for
from src.kg.git_diff import diff_commits
from src.kg.graph import CodeKG
from src.kg.impact import NEEDS_CALLERS, predict_impact

OUT = Path("data/impact_check.jsonl")
TARGET_CORE, TARGET_CALLSITE = 0.95, 0.90


def methods_at(kg: CodeKG, path: str, line: int) -> list[str]:
    """Innermost method nodes in `path` whose span contains `line`."""
    hits = [n for n in kg.methods if kg.file_of[n] == path
            and kg.g.nodes[n]["start"] <= line <= kg.g.nodes[n]["end"]]
    return sorted(hits, key=lambda n: kg.g.nodes[n]["end"] - kg.g.nodes[n]["start"])[:1]


_COMMENT = re.compile(r"^\s*(//|/\*|\*)")


def is_callsite_line(kg: CodeKG, path: str, line: int, text: str, name: str, pat) -> bool:
    """True if a removed line mentions a call to `name`, excluding comments and the
    declaration of any method called `name` (its signature lines, located with parser
    spans, so the check stays independent of call resolution)."""
    if not pat.search(text) or _COMMENT.match(text):
        return False
    for n in methods_at(kg, path, line):
        node = kg.g.nodes[n]
        if node["name"] == name and line <= node["start"] + 3:
            return False                                  # `... name(` on its own signature
    return True


def is_unambiguous(kg: CodeKG, text: str, name: str, source_id: str) -> bool:
    """A call-site line is unambiguous if `name` belongs to a single method (its overloads
    included) in the repo, and it is not called on a class outside the repo
    (e.g. `Character.isWhitespace(` when the repo also has an `isWhitespace`)."""
    ids = {mid for mid in kg.by_method_id if mid.rsplit("#", 1)[-1] == name}
    if ids - {source_id}:
        return False
    for recv in re.findall(rf"\b([A-Z][\w$]*)\s*\.\s*{re.escape(name)}\s*\(", text):
        if recv not in kg.by_simple:                       # an outside (e.g. JDK) class
            return False
    return True


def evaluate(inst) -> dict:
    kg = kg_for(inst, "before")
    imp = predict_impact(kg, inst)
    repo = ensure_repo(inst)
    a, b = commit_for(inst, "before", repo), commit_for(inst, "after", repo)
    diffs = diff_commits(Path(host_path(repo)), a, b)

    core_files = {d["filePath"] for d in inst.diffLocations}
    existing = {kg.g.nodes[n]["file"] for n in kg.g.nodes if kg.g.nodes[n].get("file")}
    core_ok = all(f in imp.files or f not in existing for f in core_files)

    row = {"project": inst.projectName, "uniqueId": inst.uniqueId, "type": inst.type,
           "sources": len(imp.source_nodes), "pred_methods": len(imp.methods),
           "pred_files": len(imp.files), "target_exists": imp.target_exists,
           "core_ok": core_ok, "core_missing": sorted(f for f in core_files
                                                       if f not in imp.files and f in existing)}
    if inst.type in NEEDS_CALLERS and imp.source_nodes:
        name = inst.methodNameBefore.split("#")[-1]
        pat = re.compile(rf"(\b{re.escape(name)}\s*\(|::\s*{re.escape(name)}\b)")
        changed_any, callsite, evidence, unamb = set(), set(), {}, set()
        for d in diffs:
            if not d.old_path:
                continue
            for lo, hi in d.old_ranges:
                for ln in range(lo, hi + 1):
                    changed_any.update(methods_at(kg, d.old_path, ln))
            for ln, text in d.removed.items():
                if is_callsite_line(kg, d.old_path, ln, text, name, pat):
                    clear = is_unambiguous(kg, text, name, inst.methodNameBefore)
                    for n in methods_at(kg, d.old_path, ln):
                        callsite.add(n)
                        evidence.setdefault(n, text.strip()[:120])
                        if clear:
                            unamb.add(n)
        callsite -= set(imp.source_nodes)
        unamb -= set(imp.source_nodes)
        predicted_callers = {n for n, r in imp.methods.items() if r in ("caller", "target-caller")}
        row.update({
            "true_callsites": len(callsite),
            "callsite_hits": len(callsite & set(imp.methods)),
            "unamb_callsites": len(unamb),
            "unamb_hits": len(unamb & set(imp.methods)),
            "callsite_missed": sorted(f'{"[clear] " if n in unamb else "[ambig] "}{kg.g.nodes[n]["id"]}  <- {evidence[n]}'
                                      for n in callsite - set(imp.methods))[:5],
            "pred_callers": len(predicted_callers),
            "pred_callers_changed": len(predicted_callers & changed_any),
        })
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-project", type=int, default=5)
    ap.add_argument("--split", choices=["train", "all"], default="train",
                    help="tune on train only; run 'all' once for the paper")
    ap.add_argument("--project")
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
        # spread the sample across refactoring types
        seen_types, picked = set(), []
        for i in by_proj[proj]:
            if i.type not in seen_types:
                picked.append(i)
                seen_types.add(i.type)
        picked += [i for i in by_proj[proj] if i not in picked]
        for inst in picked[: a.per_project]:
            try:
                r = evaluate(inst)
            except Exception as e:                       # keep going; report the failure
                r = {"project": proj, "uniqueId": inst.uniqueId, "type": inst.type, "error": repr(e)[:200]}
            rows.append(r)
            if "error" in r:
                print(f"ERR  {proj:18s} {inst.type:24s} {r['error']}", flush=True)
                continue
            cs = (f"callsites {r['callsite_hits']}/{r['true_callsites']} "
                  f"pred-callers changed {r['pred_callers_changed']}/{r['pred_callers']}"
                  if "true_callsites" in r else "")
            print(f"{'OK  ' if r['core_ok'] else 'MISS'} {proj:18s} {inst.type:24s} "
                  f"methods={r['pred_methods']:3d} files={r['pred_files']:2d} {cs}", flush=True)
            if not r["core_ok"]:
                print(f"     core files missing: {r['core_missing']}")
            for m in r.get("callsite_missed", []):
                print(f"     missed: {m}")
    with OUT.open("a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    ok = [r for r in rows if "error" not in r]
    if not ok:
        return
    core = sum(r["core_ok"] for r in ok) / len(ok)
    cs_rows = [r for r in ok if r.get("true_callsites")]
    cs_true = sum(r["true_callsites"] for r in cs_rows)
    cs_hit = sum(r["callsite_hits"] for r in cs_rows)
    u_true = sum(r.get("unamb_callsites", 0) for r in ok)
    u_hit = sum(r.get("unamb_hits", 0) for r in ok)
    pc = sum(r.get("pred_callers", 0) for r in ok)
    pcc = sum(r.get("pred_callers_changed", 0) for r in ok)
    print(f"\ninstances: {len(ok)}  errors: {len(rows) - len(ok)}")
    print(f"core recall: {core:.1%} (target {TARGET_CORE:.0%})")
    if u_true:
        print(f"call-site recall, unambiguous names: {u_hit / u_true:.1%} ({u_hit}/{u_true}, "
              f"target {TARGET_CALLSITE:.0%})")
    if cs_true:
        print(f"call-site recall, all text matches (lower bound): {cs_hit / cs_true:.1%} "
              f"({cs_hit}/{cs_true} over {len(cs_rows)} instances)")
    if pc:
        print(f"caller precision (predicted callers the developer modified): {pcc / pc:.1%} ({pcc}/{pc})")
    by_type = defaultdict(list)
    for r in ok:
        by_type[r["type"]].append(r)
    print("\nby type:  core ok / n")
    for t, rs in sorted(by_type.items()):
        print(f"  {t:26s} {sum(r['core_ok'] for r in rs):3d} / {len(rs)}")
    passed = core >= TARGET_CORE and (not u_true or u_hit / u_true >= TARGET_CALLSITE)
    print("PASS" if passed else "BELOW TARGET")


if __name__ == "__main__":
    main()