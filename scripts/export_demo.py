from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path

from src.data.swe_refactor import load
from src.harness.build import commit_for, ensure_repo, host_path
from src.kg.check_kg import kg_for
from src.kg.impact import predict_impact
from src.kg.test_select import select_tests
from src.verify.check_stack import evaluate

OUT = Path("data/demo")
MAX_NODES = 40          # graph excerpt cap, keeps each file small
MAX_DIFF_LINES = 200
MAX_BYTES = 200_000     # target size per task file


def graph_excerpt(kg, imp) -> dict:
    order = list(imp.source_nodes) + [n for n in imp.methods if n not in imp.source_nodes]
    keep = [n for n in order if n in kg.g][:MAX_NODES]
    ks = set(keep)
    nodes = []
    for n in keep:
        d = kg.g.nodes[n]
        nodes.append({"id": n, "name": d.get("name"), "class": d.get("class_fqn"),
                      "file": d.get("file"),
                      "role": "source" if n in imp.source_nodes else imp.methods.get(n)})
    edges = [{"from": u, "to": v, "rel": d.get("rel"), "conf": d.get("conf")}
             for u, v, d in kg.g.edges(keep, data=True) if v in ks]
    return {"nodes": nodes, "edges": edges, "truncated": len(order) > len(keep)}


def source_diff(inst) -> str:
    repo = ensure_repo(inst)
    a, b = commit_for(inst, "before", repo), commit_for(inst, "after", repo)
    out = subprocess.run(["git", "-C", host_path(repo), "diff", a, b, "--", inst.filePathBefore],
                         capture_output=True, text=True).stdout.splitlines()
    return "\n".join(out[:MAX_DIFF_LINES]) + ("\n... (trimmed)" if len(out) > MAX_DIFF_LINES else "")


def export_one(inst) -> dict:
    row = evaluate(inst, tests=False)
    kg = kg_for(inst, "before")
    imp = predict_impact(kg, inst)
    sel = select_tests(kg, list(imp.source_nodes))
    return {
        "id": inst.uniqueId,
        "task": {"project": inst.projectName, "type": inst.type,
                 "description": inst.description, "source_file": inst.filePathBefore},
        "graph": graph_excerpt(kg, imp),
        "impact": {"methods": imp.methods, "files": sorted(imp.files)},
        "tests": [{"class": t.class_fqn, "method": t.method, "via": t.via, "distance": t.distance}
                  for t in sel.tests],
        "developer": {"passed": row["pos_passed"], "checks": row["pos"]},
        "incomplete": None if row.get("neg_caught") is None else
                      {"dropped": row["neg_dropped"], "kind": row["neg_kind"],
                       "caught": row["neg_caught"], "checks": row["neg"]},
        "patch_files": row["patch_files"], "tangled_files": row["tangled_files"],
        "diff": source_diff(inst),
    }


def pick(per_type: int) -> list:
    by_type = defaultdict(lambda: defaultdict(list))
    for i in sorted(load(), key=lambda x: x.uniqueId):
        if i.split == "train":
            by_type[i.type][i.projectName].append(i)
    chosen = []
    for t, projs in sorted(by_type.items()):
        queues = [list(v) for _, v in sorted(projs.items(), key=lambda kv: (len(kv[1]), kv[0]))]
        got = []
        while len(got) < per_type and any(queues):
            for q in queues:
                if q and len(got) < per_type:
                    got.append(q.pop(0))
        chosen += got
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-type", type=int, default=5)    # 6 types x 5 = 30
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    for inst in pick(a.per_type):
        try:
            d = export_one(inst)
        except Exception as e:
            print(f"ERR  {inst.projectName:18s} {inst.type:24s} {repr(e)[:150]}", flush=True)
            continue
        path = OUT / f"{inst.uniqueId[:36]}.json"
        text = json.dumps(d, separators=(",", ":"), default=str)
        path.write_text(text)
        size = len(text.encode())
        flag = "  <-- over 200 KB" if size > MAX_BYTES else ""
        print(f"OK   {inst.projectName:18s} {inst.type:24s} {size/1024:6.1f} KB{flag}", flush=True)
        index.append({"id": d["id"], "file": path.name, **d["task"],
                      "developer_passed": d["developer"]["passed"],
                      "incomplete_caught": None if d["incomplete"] is None else d["incomplete"]["caught"]})
    (OUT / "index.json").write_text(json.dumps(index, indent=1))
    total = sum(p.stat().st_size for p in OUT.glob("*.json"))
    print(f"\ntasks: {len(index)}  types: {len({x['type'] for x in index})}  "
          f"projects: {len({x['project'] for x in index})}  total: {total/1024:.0f} KB")

if __name__ == "__main__":
    main()
