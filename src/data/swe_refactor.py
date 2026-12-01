"""SWE-Refactor loader, repository map and project-disjoint train/test split.

    python -m src.data.swe_refactor            # print stats, write split file
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict

DEFAULT_PATH = Path("data/swe_refactor/extracted/SWE-Refactor/pure_refactoring_data.json")
SPLIT_PATH = Path("data/splits/swe_refactor_split.json")

# All 18 projects (the release's repos.txt lists only 10).
REPO_URLS: dict[str, str] = {
    "checkstyle": "https://github.com/checkstyle/checkstyle.git",
    "commons-io": "https://github.com/apache/commons-io.git",
    "commons-lang": "https://github.com/apache/commons-lang.git",
    "guava": "https://github.com/google/guava.git",
    "gson": "https://github.com/google/gson.git",
    "hertzbeat": "https://github.com/apache/hertzbeat.git",
    "hibernate-orm": "https://github.com/hibernate/hibernate-orm.git",
    "hibernate-search": "https://github.com/hibernate/hibernate-search.git",
    "jadx": "https://github.com/skylot/jadx.git",
    "javaparser": "https://github.com/javaparser/javaparser.git",
    "junit4": "https://github.com/junit-team/junit4.git",
    "junit5": "https://github.com/junit-team/junit5.git",
    "mockito": "https://github.com/mockito/mockito.git",
    "pmd": "https://github.com/pmd/pmd.git",
    "shardingsphere-elasticjob": "https://github.com/apache/shardingsphere-elasticjob.git",
    "shenyu": "https://github.com/apache/shenyu.git",
    "shiro": "https://github.com/apache/shiro.git",
    "zxing": "https://github.com/zxing/zxing.git",
}

# Fixed project-disjoint split (6 test projects, ~1/3 of instances, mixed domains:
# static analysis, IO utils, ORM, parser, JSON, decompiler). Never changed after release.
TEST_PROJECTS: frozenset[str] = frozenset(
    {"pmd", "commons-io", "hibernate-orm", "javaparser", "gson", "jadx"}
)

REFACTORING_TYPES = (
    "Extract Method", "Move Method", "Extract And Move Method",
    "Inline Method", "Move And Rename Method", "Move And Inline Method",
)


class Instance(BaseModel):
    """One refactoring task. Only the fields we use are typed; the rest are kept."""
    model_config = ConfigDict(extra="allow")

    uniqueId: str
    projectName: str
    type: str
    description: str
    commitId: str
    filePathBefore: str
    filePathAfter: str
    methodNameBefore: str
    classNameBefore: str
    sourceCodeBeforeRefactoring: str
    sourceCodeAfterRefactoring: str
    sourceCodeBeforeForWhole: str
    sourceCodeAfterForWhole: str
    compileCommand: str
    # Present in most but not all instances in the release.
    diffLocations: list[dict] = []
    compileJDK: int | None = None
    isPureRefactoring: bool | None = None
    compileResultBefore: bool | None = None
    compileResultCurrent: bool | None = None
    hasTestC: bool | None = None

    @property
    def split(self) -> str:
        return "test" if self.projectName in TEST_PROJECTS else "train"

    @property
    def repo_url(self) -> str:
        return REPO_URLS[self.projectName]


def load(path: Path | str = DEFAULT_PATH) -> list[Instance]:
    raw = json.loads(Path(path).read_text())
    items = [Instance.model_validate(r) for r in raw]
    ids = [i.uniqueId for i in items]
    if len(ids) != len(set(ids)):
        dup = [k for k, n in Counter(ids).items() if n > 1][:5]
        raise ValueError(f"duplicate uniqueId values, e.g. {dup}")
    unknown = {i.projectName for i in items} - REPO_URLS.keys()
    if unknown:
        raise ValueError(f"projects without a repo URL: {sorted(unknown)}")
    return items


def field_coverage(path: Path | str = DEFAULT_PATH) -> dict[str, int]:
    """How many instances lack each field (only fields missing somewhere are listed)."""
    raw = json.loads(Path(path).read_text())
    keys = set().union(*(r.keys() for r in raw))
    missing = {k: sum(k not in r for r in raw) for k in keys}
    return {k: n for k, n in sorted(missing.items(), key=lambda x: -x[1]) if n}


def split(items: list[Instance]) -> dict[str, list[Instance]]:
    out: dict[str, list[Instance]] = {"train": [], "test": []}
    for i in items:
        out[i.split].append(i)
    return out


def stats(items: list[Instance]) -> dict:
    parts = split(items)
    return {
        name: {
            "instances": len(xs),
            "projects": dict(Counter(x.projectName for x in xs).most_common()),
            "types": dict(Counter(x.type for x in xs).most_common()),
            "jdks": dict(Counter(str(x.compileJDK) for x in xs).most_common()),
            "without_tests": sum(x.hasTestC is False for x in xs),
            "has_test_unknown": sum(x.hasTestC is None for x in xs),
        }
        for name, xs in parts.items()
    }


def write_split(items: list[Instance], path: Path = SPLIT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = split(items)
    path.write_text(json.dumps({
        "test_projects": sorted(TEST_PROJECTS),
        "train": sorted(i.uniqueId for i in parts["train"]),
        "test": sorted(i.uniqueId for i in parts["test"]),
    }, indent=1))


if __name__ == "__main__":
    print("fields missing in some instances:", field_coverage() or "none")
    data = load()
    s = stats(data)
    for name in ("train", "test"):
        p = s[name]
        print(f"\n== {name}: {p['instances']} instances, {len(p['projects'])} projects ==")
        print("  types:", p["types"])
        print("  JDKs: ", p["jdks"])
        print(f"  hasTestC false: {p['without_tests']}, unknown: {p['has_test_unknown']}")
        print("  projects:", p["projects"])
    write_split(data)
    print(f"\nSplit written to {SPLIT_PATH}")
