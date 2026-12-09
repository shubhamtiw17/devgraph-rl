import json
from collections import Counter
from pathlib import Path

ROOT = Path("data/swe_refactor/extracted/SWE-Refactor")
data = json.loads((ROOT / "pure_refactoring_data.json").read_text())

print("top-level type:", type(data).__name__, "| size:", len(data))
items = data if isinstance(data, list) else list(data.values())
first = items[0]

print("\n== fields of one instance ==")
for k, v in first.items():
    preview = json.dumps(v)[:120] if not isinstance(v, str) else v[:120].replace("\n", "\\n")
    print(f"{k:35s} {type(v).__name__:6s} {preview}")

def guess(keys):
    return next((k for k in first if any(s in k.lower() for s in keys)), None)

for label, keys in [("project", ["project", "repo"]), ("type", ["type", "refactoring"])]:
    k = guess(keys)
    if k and isinstance(first[k], str):
        print(f"\n== counts by '{k}' ==")
        for name, n in Counter(i[k] for i in items).most_common():
            print(f"{n:5d}  {name}")

print("\n== repos.txt ==")
print((ROOT / "code/repos.txt").read_text()[:1500])
print("== clone.sh (first 30 lines) ==")
print("\n".join((ROOT / "code/clone.sh").read_text().splitlines()[:30]))