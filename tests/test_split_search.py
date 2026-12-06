from collections import Counter

from src.data import split_search as ss
from src.data.swe_refactor import REFACTORING_TYPES, Instance


def _inst(i, proj, typ):
    return Instance.model_validate(dict(
        uniqueId=f"x{i}", projectName=proj, type=typ, description="", commitId="c",
        filePathBefore="A", filePathAfter="A", methodNameBefore="m", classNameBefore="c",
        sourceCodeBeforeRefactoring="", sourceCodeAfterRefactoring="",
        sourceCodeBeforeForWhole="", sourceCodeAfterForWhole="", compileCommand="mvn"))


def test_js_bounds():
    assert ss.js_divergence([1, 0], [1, 0]) == 0
    assert abs(ss.js_divergence([1, 0], [0, 1]) - 1) < 1e-9


def test_search_respects_rules(monkeypatch):
    monkeypatch.setattr(ss, "K", 2)
    monkeypatch.setattr(ss, "MIN_SHARE", 0.2)
    monkeypatch.setattr(ss, "MAX_SHARE", 0.6)
    monkeypatch.setattr(ss, "MIN_PER_TYPE", 1)
    projs = ["guava", "a", "b", "c", "d"]
    items, n = [], 0
    for p in projs:
        for t in REFACTORING_TYPES:
            items.append(_inst(n, p, t)); n += 1
    res = ss.search(items)
    assert res and all("guava" not in r["test_projects"] for r in res)
    assert res[0]["js"] == 0  # identical mixes are perfectly balanced
