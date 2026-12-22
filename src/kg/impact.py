from __future__ import annotations
import re
from dataclasses import dataclass, field

from src.kg.graph import CodeKG

_FQN = r"([\w$.]+)"

NEEDS_CALLERS = {"Move Method", "Move And Rename Method", "Inline Method", "Move And Inline Method"}
NEEDS_TARGET = {"Move Method", "Move And Rename Method", "Extract And Move Method", "Move And Inline Method"}
NEEDS_OVERRIDES = {"Move Method", "Move And Rename Method", "Inline Method", "Move And Inline Method"}


@dataclass
class Target:
    source_class: str | None
    target_class: str | None
    target_method: str | None
    new_name: str | None


def parse_description(type_: str, description: str) -> Target:
    d = " ".join(description.split())
    src = tgt = tmeth = new = None
    if type_ == "Extract And Move Method":
        m = re.search(rf"in class {_FQN} & moved to class {_FQN}", d)
        if m:
            src, tgt = m.group(1), m.group(2)
    elif type_ == "Move And Inline Method":
        m = re.search(rf"moved from class {_FQN} to class {_FQN} & inlined to (?:\w+ )*(\w+)\(", d)
        if m:
            src, tgt, tmeth = m.group(1), m.group(2), m.group(3)
    elif type_ in ("Move Method", "Move And Rename Method"):
        m = re.search(rf"from class {_FQN} to (?:\w+ )*(\w+)\(.*? from class {_FQN}\s*$", d)
        if m:
            src, new, tgt = m.group(1), m.group(2), m.group(3)
    elif type_ == "Inline Method":
        m = re.search(rf"inlined to (?:\w+ )*(\w+)\(.*? in class {_FQN}\s*$", d)
        if m:
            tmeth, src = m.group(1), m.group(2)
            tgt = src
    elif type_ == "Extract Method":
        m = re.search(rf"in class {_FQN}\s*$", d)
        if m:
            src = tgt = m.group(1)
    return Target(src, tgt, tmeth, new)


@dataclass
class ImpactSet:
    type: str
    source_nodes: list[str]
    target: Target
    target_exists: bool
    methods: dict[str, str] = field(default_factory=dict)
    files: set[str] = field(default_factory=set)

    def add(self, kg: CodeKG, node: str, role: str) -> None:
        self.methods.setdefault(node, role)
        self.files.add(kg.g.nodes[node]["file"])


def _type_file(kg: CodeKG, fqn: str | None) -> str | None:
    if not fqn:
        return None
    node = f"type:{fqn}"
    return kg.g.nodes[node]["file"] if node in kg.g else None


def _simple_type(t: str) -> str:
    t = re.sub(r"<.*>", "", t).replace("...", "[]").strip()
    return t.rsplit(".", 1)[-1]


def _narrow_overloads(kg: CodeKG, nodes: list[str], description: str) -> list[str]:
    if len(nodes) < 2:
        return nodes
    m = re.search(r"\w+\(([^)]*)\)", " ".join(description.split()))
    if not m:
        return nodes
    want = [_simple_type(p.split()[-1]) for p in m.group(1).split(",") if p.strip()]
    hit = [n for n in nodes if [_simple_type(x) for x in kg.methods[n].params] == want]
    return hit or nodes


def _can_call(kg: CodeKG, caller: str, callee: str) -> bool:
    mods = set(kg.methods[callee].modifiers)
    fc, fs = kg.g.nodes[caller].get("file", ""), kg.g.nodes[callee].get("file", "")
    if "private" in mods:
        return fc == fs
    if not mods & {"public", "protected"}:
        return fc.rsplit("/", 1)[0] == fs.rsplit("/", 1)[0]
    return True


def predict_impact(kg: CodeKG, inst) -> ImpactSet:
    tgt = parse_description(inst.type, inst.description)
    sources = _narrow_overloads(kg, kg.find_methods(inst.methodNameBefore), inst.description)
    imp = ImpactSet(inst.type, sources, tgt, target_exists=_type_file(kg, tgt.target_class) is not None)
    for s in sources:
        imp.add(kg, s, "source")
        if inst.type in NEEDS_CALLERS:
            for c in kg.callers(s):
                if _can_call(kg, c, s):
                    imp.add(kg, c, "caller")
            for o in kg.overridden(s):                   
                for c in kg.callers(o):
                    imp.add(kg, c, "caller")
        if inst.type in NEEDS_OVERRIDES:
            for u, _, d in kg.g.in_edges(s, data=True):
                if d["rel"] == "overrides":
                    imp.add(kg, u, "override")
    if inst.type in NEEDS_TARGET:
        f = _type_file(kg, tgt.target_class)
        if f:
            imp.files.add(f)
    if inst.type in ("Inline Method", "Move And Inline Method") and tgt.target_method:
        cls = tgt.target_class
        for nid in kg.methods_in.get(cls or "", []):
            if kg.methods[nid].name == tgt.target_method:
                imp.add(kg, nid, "target-caller")
    return imp