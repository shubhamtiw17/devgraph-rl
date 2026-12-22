from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from src.kg.graph import CodeKG
from src.kg.impact import ImpactSet, predict_impact
from src.kg.java_parser import JavaFile, Method, parse_java
from src.kg.test_select import select_tests
from src.verify.patch import Patch, apply_patch

BASELINES = Path("data/baselines")
REMOVES_FROM_SOURCE = {"Move Method", "Move And Rename Method", "Inline Method", "Move And Inline Method"}

@dataclass
class Check:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    detail: dict = field(default_factory=dict)


@dataclass
class Report:
    checks: dict[str, Check] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(c.ok for c in self.checks.values())

    @property
    def first_failure(self) -> str | None:
        return next((k for k, c in self.checks.items() if not c.ok), None)

    def to_dict(self) -> dict:
        return {k: {"ok": c.ok, "reasons": c.reasons, **c.detail} for k, c in self.checks.items()}


def _read(root: Path, rel: str) -> str | None:
    p = root / rel
    return p.read_text(encoding="utf-8", errors="replace") if p.exists() else None


def _methods(files: dict[str, JavaFile], cls: str | None, name: str | None = None) -> list[Method]:
    return [m for jf in files.values() for m in jf.methods
            if (cls is None or m.class_fqn == cls) and (name is None or m.name == name)]


def _parse_all(texts: dict[str, str | None]) -> dict[str, JavaFile]:
    return {p: parse_java(t, p) for p, t in texts.items() if t is not None}


def _shared_prefix(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a.split("/"), b.split("/")):
        if x != y:
            break
        n += 1
    return n


def _top_level(jf: JavaFile) -> set[str]:
    pkg = f"{jf.package}." if jf.package else ""
    return {t.fqn for t in jf.types if t.fqn == f"{pkg}{t.name}"}


def _nearest_copies(files: dict[str, JavaFile], anchor: str) -> dict[str, JavaFile]:
    owner: dict[str, str] = {}
    for path, jf in files.items():
        for fqn in _top_level(jf):
            cur = owner.get(fqn)
            if cur is None or _shared_prefix(path, anchor) > _shared_prefix(cur, anchor):
                owner[fqn] = path
    drop = {path for path, jf in files.items()
            if _top_level(jf) and all(owner[f] != path for f in _top_level(jf))}
    return {p: jf for p, jf in files.items() if p not in drop}


def check_parse(after: dict[str, JavaFile], patch: Patch) -> Check:
    bad = sorted(p for p, jf in after.items() if p in patch.files and jf.has_errors)
    return Check(not bad, [f"syntax errors in {p}" for p in bad])


def check_ast(inst, imp: ImpactSet, before: dict[str, JavaFile], after: dict[str, JavaFile]) -> Check:
    t, tgt = inst.type, imp.target
    name = inst.methodNameBefore.rsplit("#", 1)[-1]
    src_cls = inst.methodNameBefore.rsplit("#", 1)[0]
    reasons: list[str] = []
    n_before = len(_methods(before, src_cls, name))
    n_after = len(_methods(after, src_cls, name))

    if t in ("Extract Method", "Extract And Move Method"):
        home = src_cls if t == "Extract Method" else (tgt.target_class or src_cls)
        sig_before = {m.signature for m in _methods(before, home)}
        new = [m for m in _methods(after, home) if m.signature not in sig_before]
        new_names = {m.name for m in new}
        sources_after = _methods(after, src_cls, name)
        if not new:
            reasons.append(f"no new method in {home}")
        elif not sources_after:
            reasons.append(f"source method {name} no longer exists")
        elif not any(c.name in new_names for m in sources_after for c in m.calls):
            reasons.append(f"{name} does not call the extracted method ({sorted(new_names)})")
    elif t in ("Move Method", "Move And Rename Method"):
        new_name = tgt.new_name or name
        if n_after >= n_before:
            reasons.append(f"{name} still in {src_cls}")
        if not _methods(after, tgt.target_class, new_name):
            reasons.append(f"{new_name} not found in {tgt.target_class}")
    elif t in ("Inline Method", "Move And Inline Method"):
        if n_after >= n_before:
            reasons.append(f"{name} still in {src_cls}")
        targets = _methods(after, tgt.target_class, tgt.target_method) if tgt.target_method else []
        if tgt.target_method and not targets:
            reasons.append(f"inline target {tgt.target_method} not found in {tgt.target_class}")
        else:
            sig_after = {m.signature for m in _methods(after, src_cls, name)}
            removed = [m for m in _methods(before, src_cls, name) if m.signature not in sig_after]
            arities = {len(m.params) for m in removed}
            kept = {len(m.params) for m in _methods(after, src_cls, name)}
            def leftover(c) -> bool:
                if c.name != name:
                    return False
                if not arities or c.n_args < 0:
                    return True
                return c.n_args in arities and c.n_args not in kept
            if any(leftover(c) for m in targets for c in m.calls):
                reasons.append(f"{tgt.target_method} still calls {name}")
    else:
        reasons.append(f"unknown refactoring type {t}")
    return Check(not reasons, reasons, {"source_before": n_before, "source_after": n_after})


def _simple(type_text: str | None) -> str:
    if not type_text:
        return ""
    base = type_text.split("<", 1)[0].replace("[]", "").replace("...", "").strip()
    return base.rsplit(".", 1)[-1]


def _receiver_type(m: Method, receiver: str | None) -> str | None:
    if receiver is None:
        return None
    var = receiver.removeprefix("this.")
    if var in m.param_names:
        return m.params[m.param_names.index(var)]
    return m.locals.get(var)


def check_kg(inst, kg: CodeKG, imp: ImpactSet, before: dict[str, JavaFile], after: dict[str, JavaFile]) -> Check:
    if inst.type not in REMOVES_FROM_SOURCE:
        return Check(True, detail={"callers_checked": 0})
    name = inst.methodNameBefore.rsplit("#", 1)[-1]
    src_cls = inst.methodNameBefore.rsplit("#", 1)[0]
    if _methods(after, src_cls, name):          
        return Check(True, detail={"callers_checked": 0})
    target = imp.target.target_class or ""
    target_simple = target.rsplit(".", 1)[-1]
    sources = set(imp.source_nodes)
    moved = inst.type in ("Move Method", "Move And Rename Method")
    reasons, checked = [], 0
    for node, role in imp.methods.items():
        if role not in ("caller", "target-caller"):
            continue
        exact = any(d["rel"] == "calls" and d.get("conf") == "exact" and v in sources
                    for _, v, d in kg.g.out_edges(node, data=True))
        if not exact:
            continue
        meta = kg.g.nodes[node]
        cls, mname = meta["class_fqn"], meta["name"]
        b = _methods(before, cls, mname)
        a = _methods(after, cls, mname)
        if not a:                           
            continue
        checked += 1
        if moved and target and (cls == target or cls.startswith(target + ".") or target.startswith(cls + ".")):
            continue                                         # caller lives in/around the target class
        calls_b = Counter((c.receiver, c.n_args) for m in b for c in m.calls if c.name == name)
        stale = 0
        for m in a:
            for c in m.calls:
                if c.name != name or calls_b[(c.receiver, c.n_args)] == 0:
                    continue
                if moved and _simple(_receiver_type(m, c.receiver)) == target_simple:
                    continue                       
                stale += 1
        if stale and (not moved or role == "caller"):
            reasons.append(f"{meta['id']} still calls {name} as before ({stale}x)")
    return Check(not reasons, reasons, {"callers_checked": checked})


def _baseline(inst, wt: Path, sel, jdk: int) -> dict:
    from src.harness.targeted import run_targeted
    BASELINES.mkdir(parents=True, exist_ok=True)
    f = BASELINES / f"{inst.uniqueId}.json"
    if f.exists():
        return json.loads(f.read_text())
    r = run_targeted(wt, sel, inst.projectName, jdk)
    data = {"ok": r.ok, "passed": sorted(r.passed_ids), "failed": sorted(r.failed), "seconds": r.seconds}
    f.write_text(json.dumps(data))
    return data


def check_tests(inst, kg: CodeKG, wt: Path, nodes: list[str]) -> Check:
    """New failures among the selected tests vs. the unpatched baseline. The baseline is
    recorded by verify() before the patch is applied, and cached per task."""
    from src.harness.targeted import run_targeted
    sel = select_tests(kg, nodes)
    if not sel.tests:
        return Check(True, ["no tests reach the method: compile-only tier"], {"tier": "compile-only"})
    base_file = BASELINES / f"{inst.uniqueId}.json"
    if not base_file.exists():
        return Check(False, ["baseline missing"])
    base = json.loads(base_file.read_text())
    run = run_targeted(wt, sel, inst.projectName, inst.compileJDK or 17)
    if not run.ok:
        return Check(False, ["build or test run failed (compile error?)"],
                     {"tier": "tests", "seconds": run.seconds, "log_tail": run.log_tail[-600:]})
    new_fail = sorted(set(base["passed"]) & run.failed)
    return Check(not new_fail, [f"new failing test {t}" for t in new_fail[:5]],
                 {"tier": "tests", "selected": len(sel.tests), "seconds": run.seconds,
                  "baseline_passed": len(base["passed"])})


def verify(inst, kg: CodeKG, wt: Path, patch: Patch, run_tests: bool = True) -> Report:
    rep = Report()
    imp = predict_impact(kg, inst)
    nodes = [n for n in kg.find_methods(inst.methodNameBefore) if not kg.g.nodes[n]["is_constructor"]]
    rel = set(patch.files) | imp.files
    tc = imp.target.target_class or ""
    while tc:
        node = f"type:{tc}"
        if node in kg.g:
            rel.add(kg.g.nodes[node]["file"])
        tc = tc.rsplit(".", 1)[0] if "." in tc else ""
    before_texts = {p: _read(wt, p) for p in rel}
    if run_tests and nodes:                                 
        sel = select_tests(kg, nodes)
        if sel.tests:
            _baseline(inst, wt, sel, inst.compileJDK or 17)

    problems = apply_patch(wt, patch)
    if problems:
        rep.checks["apply"] = Check(False, problems)
        return rep
    rep.checks["apply"] = Check(True)
    after_texts = {p: _read(wt, p) for p in rel}
    before = _nearest_copies(_parse_all(before_texts), inst.filePathBefore)
    after = _nearest_copies(_parse_all(after_texts), inst.filePathBefore)
    rep.checks["parse"] = check_parse(after, patch)
    if not rep.checks["parse"].ok:
        return rep
    rep.checks["ast"] = check_ast(inst, imp, before, after)
    rep.checks["kg"] = check_kg(inst, kg, imp, before, after)
    if run_tests and rep.checks["ast"].ok and rep.checks["kg"].ok:
        rep.checks["tests"] = check_tests(inst, kg, wt, nodes)
    return rep
