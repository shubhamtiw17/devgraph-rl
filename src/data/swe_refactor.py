"""SWE-Refactor loader, repository map and project-disjoint train/test split.

    python -m src.data.swe_refactor            # print stats, write split file
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict, field_validator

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

# Frozen project-disjoint split (2026-12-06). Chosen by src/data/split_search.py:
# rank 1 of all 6-project test sets, JS divergence of type mix 0.0082 (hand-picked
# split was 0.1315); 348 test instances (32%). Never changed after this commit.
TEST_PROJECTS: frozenset[str] = frozenset(
    {"commons-io", "gson", "hibernate-search", "junit4", "junit5", "shenyu"}
)

# Projects removed from all experiments, with the reason (reported in the paper).
EXCLUDED_PROJECTS: dict[str, str] = {
    "shardingsphere-elasticjob": "build needs sibling SNAPSHOT modules that are neither in the "
                                 "reactor nor published; 3 train instances, 0 test",
}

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
    testResult: object | None = None

    @field_validator("compileJDK", mode="before")
    @classmethod
    def _jdk(cls, v):
        """Normalise '1.8' / 1.8 -> 8, '11' -> 11."""
        if v is None or v == "":
            return None
        s = str(v).strip()
        if s.startswith("1."):
            s = s[2:]
        return int(float(s))

    @property
    def split(self) -> str:
        return "test" if self.projectName in TEST_PROJECTS else "train"

    @property
    def repo_url(self) -> str:
        return REPO_URLS[self.projectName]


def load(path: Path | str = DEFAULT_PATH, include_excluded: bool = False) -> list[Instance]:
    raw = json.loads(Path(path).read_text())
    if not include_excluded:
        raw = [r for r in raw if r.get("projectName") not in EXCLUDED_PROJECTS]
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
            "no_test_result": sum(x.testResult in (None, "", [], {}) for x in xs),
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
    tr = [i.testResult for i in data if i.testResult is not None]
    print("testResult type:", type(tr[0]).__name__, "| example:", str(tr[0])[:300])
    s = stats(data)
    for name in ("train", "test"):
        p = s[name]
        print(f"\n== {name}: {p['instances']} instances, {len(p['projects'])} projects ==")
        print("  types:", p["types"])
        print("  JDKs: ", p["jdks"])
        print(f"  without testResult: {p['no_test_result']}")
        print("  projects:", p["projects"])
    write_split(data)
    print(f"\nSplit written to {SPLIT_PATH}")
