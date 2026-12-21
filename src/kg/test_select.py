from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from src.kg.graph import CodeKG


@dataclass(frozen=True)
class SelectedTest:
    class_fqn: str  
    method: str
    file: str
    distance: int 
    via: str


@dataclass
class Selection:
    tests: list[SelectedTest] = field(default_factory=list)

    @property
    def via(self) -> str:
        kinds = {t.via for t in self.tests}
        for k in ("graph", "convention", "graph-name"):
            if k in kinds:
                return k
        return "none"

    @property
    def by_file(self) -> dict[str, list[SelectedTest]]:
        out: dict[str, list[SelectedTest]] = defaultdict(list)
        for t in self.tests:
            out[t.file].append(t)
        return dict(out)


def _top_class(kg: CodeKG, fqn: str) -> str:
    while fqn.rsplit(".", 1)[0] in kg.types:
        fqn = fqn.rsplit(".", 1)[0]
    return fqn


def select_tests(kg: CodeKG, nodes: list[str], k: int = 20) -> Selection:
    ranked: dict[str, tuple[int, str]] = {}
    for n in nodes:
        for t, d in kg.tests_with_distance(n):
            if t not in ranked or d < ranked[t][0]:
                ranked[t] = (d, "graph")
    if not ranked:
        for n in nodes:
            for t in kg.tests_by_convention(n):
                ranked.setdefault(t, (99, "convention"))
    if not ranked:
        for n in nodes:
            for t, d in kg.tests_with_distance(n, allow_name=True):
                if t not in ranked or d < ranked[t][0]:
                    ranked[t] = (d, "graph-name")
    order = sorted(ranked.items(), key=lambda x: (x[1][0], x[0]))[:k]
    sel = Selection()
    for t, (d, via) in order:
        node = kg.g.nodes[t]
        sel.tests.append(SelectedTest(_top_class(kg, node["class_fqn"]), node["name"], node["file"], d, via))
    return sel