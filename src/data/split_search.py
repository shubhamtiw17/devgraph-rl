"""Search all project-disjoint splits for the one whose test set best matches
the overall refactoring-type distribution.

    python -m src.data.split_search            # prints top candidates

Rules (fixed before looking at any model result):
  * exactly K test projects; 'guava' (27% of all data) always in train
  * test share of instances within [MIN_SHARE, MAX_SHARE]
  * every refactoring type appears at least MIN_PER_TYPE times in test
  * objective: Jensen-Shannon divergence between train and test type mix (lower = better);
    ties broken by closeness of the test share to TARGET_SHARE, then alphabetically
"""
from __future__ import annotations

import math
from collections import Counter
from itertools import combinations

from src.data.swe_refactor import REFACTORING_TYPES, Instance, load

K = 6
MIN_SHARE, MAX_SHARE, TARGET_SHARE = 0.28, 0.40, 0.33
MIN_PER_TYPE = 3
ALWAYS_TRAIN = {"guava"}


def _dist(c: Counter) -> list[float]:
    n = sum(c.values()) or 1
    return [c[t] / n for t in REFACTORING_TYPES]


def js_divergence(p: list[float], q: list[float]) -> float:
    m = [(a + b) / 2 for a, b in zip(p, q)]
    kl = lambda x, y: sum(a * math.log2(a / b) for a, b in zip(x, y) if a > 0)  # noqa: E731
    return (kl(p, m) + kl(q, m)) / 2


def search(items: list[Instance], top: int = 5) -> list[dict]:
    by_proj: dict[str, Counter] = {}
    for i in items:
        by_proj.setdefault(i.projectName, Counter())[i.type] += 1
    total = len(items)
    all_types = Counter(i.type for i in items)
    candidates = sorted(set(by_proj) - ALWAYS_TRAIN)
    results = []
    for test in combinations(candidates, K):
        tc = sum((by_proj[p] for p in test), Counter())
        n = sum(tc.values())
        share = n / total
        if not MIN_SHARE <= share <= MAX_SHARE:
            continue
        if any(tc[t] < MIN_PER_TYPE for t in REFACTORING_TYPES):
            continue
        trc = all_types - tc
        results.append({
            "test_projects": sorted(test),
            "test_instances": n,
            "test_share": round(share, 3),
            "js": round(js_divergence(_dist(trc), _dist(tc)), 4),
            "test_types": dict(tc.most_common()),
        })
    results.sort(key=lambda r: (r["js"], abs(r["test_share"] - TARGET_SHARE), r["test_projects"]))
    return results[:top]


if __name__ == "__main__":
    data = load()
    from src.data.swe_refactor import TEST_PROJECTS
    current = [i for i in data if i.projectName in TEST_PROJECTS]
    cur_js = js_divergence(_dist(Counter(i.type for i in data if i.projectName not in TEST_PROJECTS)),
                           _dist(Counter(i.type for i in current)))
    print(f"current split: JS = {cur_js:.4f}, test = {len(current)} instances\n")
    for rank, r in enumerate(search(data), 1):
        print(f"#{rank}  JS={r['js']}  test={r['test_instances']} ({r['test_share']:.0%})  {r['test_projects']}")
        print(f"     types: {r['test_types']}")
