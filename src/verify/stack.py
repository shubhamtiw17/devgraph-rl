from __future__ import annotations

import json
import re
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
    subgoals: list[tuple[str, bool]] = field(default_factory=list)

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


_OBJECT_METHODS = {"equals", "hashCode", "toString", "getClass", "clone", "finalize",
                   "notify", "notifyAll", "wait"}
_STRIP = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*.*?\*/', re.S)


def _type_decl(files: dict[str, JavaFile], fqn: str | None):
    for jf in files.values():
        for td in jf.types:
            if td.fqn == fqn:
                return td
    return None


def check_deps(inst, kg: CodeKG, imp: ImpactSet, before: dict[str, JavaFile],
               after: dict[str, JavaFile], after_texts: dict[str, str | None]) -> Check:
    if inst.type not in ("Move Method", "Move And Rename Method", "Extract And Move Method"):
        return Check(True)
    tgt = imp.target
    src_cls = inst.methodNameBefore.rsplit("#", 1)[0]
    T = tgt.target_class
    if not T or T == src_cls:
        return Check(True)
    td_after = _type_decl(after, T)
    if td_after is None:
        return Check(True)
    supers = kg.supertypes(T) if f"type:{T}" in kg.g else []
    chain, cur = [td_after], T
    while "." in cur:
        cur = cur.rsplit(".", 1)[0]
        enc = _type_decl(after, cur)
        if enc is not None:
            chain.append(enc)
    for td in chain:
        if td.superclass and not (kg.supertypes(td.fqn) if f"type:{td.fqn}" in kg.g else []):
            return Check(True, [], {"skipped": f"{td.name} extends a class outside the repository"})
    before_sigs = {m.signature for m in _methods(before, T)}
    if inst.type == "Extract And Move Method":
        moved = [m for m in _methods(after, T) if m.signature not in before_sigs]
    else:
        new_name = tgt.new_name or inst.methodNameBefore.rsplit("#", 1)[-1]
        moved = [m for m in _methods(after, T, new_name) if m.signature not in before_sigs]
    if not moved:
        return Check(True)

    reachable = {m.name for m in _methods(after, T)} | _OBJECT_METHODS
    if td_after.kind == "enum":                 # implicit members of every enum
        reachable |= {"name", "ordinal", "values", "valueOf", "compareTo", "getDeclaringClass"}
    tfile = next((jf for jf in after.values() if any(td.fqn == T for td in jf.types)), None)
    for imp_line in (tfile.imports if tfile else []):
        if imp_line.startswith("static "):
            last = imp_line.rsplit(".", 1)[-1]
            if last == "*":                     # static wildcard: any name may be imported
                return Check(True, [], {"skipped": "static wildcard import in target file"})
            reachable.add(last)
    outer = T
    while "." in outer:                         # enclosing classes (inner-class access)
        outer = outer.rsplit(".", 1)[0]
        reachable |= {m.name for m in _methods(after, outer)} | \
                     {kg.methods[n].name for n in kg.methods_in.get(outer, [])}
    for s in supers:
        reachable |= {kg.methods[n].name for n in kg.methods_in.get(s, [])}

    td_src = _type_decl(before, src_cls)
    src_fields = {n for _, n in (td_src.fields if td_src else [])}
    tgt_fields = {n for _, n in td_after.fields}
    reasons = []
    for m in moved:
        for c in m.calls:
            if c.n_args < 0 or c.name == "<init>":
                continue
            if c.receiver in (None, "", "this") and c.name not in reachable:
                reasons.append(f"moved {m.name} calls {c.name}(), which {T} cannot reach")
        if td_after.superclass:                 # inherited fields unknown: skip field check
            continue
        text = after_texts.get(next((p for p, jf in after.items() if m in jf.methods), ""), None) or ""
        body = "\n".join(text.splitlines()[m.start_line - 1:m.end_line])
        body = _STRIP.sub(" ", body)
        known = set(m.param_names) | set(m.locals) | tgt_fields
        for f in sorted(src_fields - known):
            if re.search(rf"(?<![\w.]){re.escape(f)}(?![\w(])", body):
                reasons.append(f"moved {m.name} uses field {f} of {src_cls.rsplit('.', 1)[-1]}, "
                               f"not available in {T.rsplit('.', 1)[-1]}")
    reasons = list(dict.fromkeys(reasons))
    return Check(not reasons, reasons[:5], {"moved": len(moved)})


_TYPE_NAME = re.compile(r"(?<![\w.])([A-Z][A-Za-z0-9_]*)\b")
_HEADER = re.compile(r"^\s*(?:package|import)\b[^\n]*$", re.M)
_JAVA_LANG = {"System", "String", "Object", "Integer", "Long", "Short", "Byte", "Double", "Float",
              "Boolean", "Character", "Number", "Math", "StrictMath", "Thread", "Runnable",
              "Exception", "RuntimeException", "Error", "Throwable", "Class", "ClassLoader",
              "Iterable", "Comparable", "CharSequence", "StringBuilder", "StringBuffer", "Enum",
              "Record", "Void", "Override", "Deprecated", "SuppressWarnings", "FunctionalInterface",
              "SafeVarargs", "AutoCloseable", "Cloneable", "Process", "Runtime", "Package", "Module"}


def _names(text: str) -> set[str]:
    body = _HEADER.sub(" ", _STRIP.sub(" ", text or ""))
    return set(_TYPE_NAME.findall(body))


def _top_level_index(kg: CodeKG) -> dict[str, set[str]]:
    idx: dict[str, set[str]] = {}
    nested: set[str] = set()
    for n, d in kg.g.nodes(data=True):
        if d.get("kind") != "type":
            continue
        if any(e.get("rel") == "nests" for _, _, e in kg.g.in_edges(n, data=True)):
            nested.add(n.rsplit(".", 1)[-1])
            continue
        fqn = n.removeprefix("type:")
        idx.setdefault(fqn.rsplit(".", 1)[-1], set()).add(fqn)
    for name in nested:
        idx.pop(name, None)
    return idx


def check_imports(kg: CodeKG, before_texts: dict[str, str | None], after: dict[str, JavaFile],
                  after_texts: dict[str, str | None]) -> Check:
    idx = _top_level_index(kg)
    reasons = []
    for path, jf in after.items():
        new_text = after_texts.get(path)
        if new_text is None:
            continue
        new = _names(new_text) - _names(before_texts.get(path) or "")
        declared = {td.name for td in jf.types}
        exact = {i for i in jf.imports if not i.startswith("static ")}
        wild = {i[:-2] for i in exact if i.endswith(".*")}
        for name in sorted(new - declared - _JAVA_LANG):
            cands = idx.get(name)
            if not cands or name.isupper():     # PK, T, ID: type parameters or constants
                continue
            if any(i.rsplit(".", 1)[-1] == name for i in exact):
                continue                        # imported by name (maybe a JDK/library class: Field)
            if any(w for w in wild if not any(c.startswith(w + ".") for c in cands)):
                continue                        # a non-repository wildcard import may supply it
            ok = any(c.rsplit(".", 1)[0] == jf.package or c in exact or c.rsplit(".", 1)[0] in wild
                     for c in cands)
            if not ok:
                reasons.append(f"{path.rsplit('/', 1)[-1]} uses {name} without importing it")
    return Check(not reasons, reasons[:5])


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


def check_tests(inst, kg: CodeKG, wt: Path, nodes: list[str], files: list[str] | None = None) -> Check:
    from src.harness.targeted import run_targeted
    sel = select_tests(kg, nodes)
    if not sel.tests:
        java = [f for f in (files or []) if f.endswith(".java")] or [inst.filePathBefore]
        run = run_targeted(wt, sel, inst.projectName, inst.compileJDK or 17, compile_only=True, files=java)
        return Check(run.ok, [] if run.ok else ["compile failed (compile-only tier)"],
                     {"tier": "compile-only", "seconds": run.seconds,
                      **({} if run.ok else {"log_tail": run.log_tail[-2000:]})})
    base_file = BASELINES / f"{inst.uniqueId}.json"
    if not base_file.exists():
        return Check(False, ["baseline missing"])
    base = json.loads(base_file.read_text())
    run = run_targeted(wt, sel, inst.projectName, inst.compileJDK or 17)
    if not run.ok:
        return Check(False, ["build or test run failed (compile error?)"],
                     {"tier": "tests", "seconds": run.seconds, "log_tail": run.log_tail[-2000:]})
    new_fail = sorted(set(base["passed"]) & run.failed)
    return Check(not new_fail, [f"new failing test {t}" for t in new_fail[:5]],
                 {"tier": "tests", "selected": len(sel.tests), "seconds": run.seconds,
                  "baseline_passed": len(base["passed"])})


def subgoals(inst, imp: ImpactSet, before: dict[str, JavaFile], after: dict[str, JavaFile],
             rep: "Report") -> list[tuple[str, bool]]:
    t, tgt = inst.type, imp.target
    name = inst.methodNameBefore.rsplit("#", 1)[-1]
    src_cls = inst.methodNameBefore.rsplit("#", 1)[0]
    removed = len(_methods(after, src_cls, name)) < len(_methods(before, src_cls, name))
    ok = lambda k: rep.checks[k].ok if k in rep.checks else False
    if t in ("Move Method", "Move And Rename Method"):
        present = bool(_methods(after, tgt.target_class, tgt.new_name or name))
        return [("removed from source", removed), ("present in target", present),
                ("callers updated", ok("kg")), ("dependencies reachable", ok("deps")),
                ("imports", ok("imports"))]
    if t in ("Extract Method", "Extract And Move Method"):
        home = src_cls if t == "Extract Method" else (tgt.target_class or src_cls)
        sig_before = {(m.name, tuple(m.params)) for m in _methods(before, home)}
        new = {m.name for m in _methods(after, home) if (m.name, tuple(m.params)) not in sig_before}
        called = bool(new) and any(c.name in new for m in _methods(after, src_cls, name) for c in m.calls)
        return [("new method exists", bool(new)), ("source calls it", called),
                ("callers updated", ok("kg")), ("imports", ok("imports"))]
    if t in ("Inline Method", "Move And Inline Method"):
        targets = _methods(after, tgt.target_class, tgt.target_method) if tgt.target_method else []
        no_left = bool(targets) and not any(c.name == name for m in targets for c in m.calls)
        return [("removed from source", removed), ("no call left in target", no_left),
                ("callers updated", ok("kg")), ("imports", ok("imports"))]
    return []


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
    rep.checks["deps"] = check_deps(inst, kg, imp, before, after, after_texts)
    rep.checks["imports"] = check_imports(kg, before_texts, after, after_texts)
    rep.subgoals = subgoals(inst, imp, before, after, rep)
    if run_tests and all(rep.checks[k].ok for k in ("ast", "kg", "deps", "imports")):
        rep.checks["tests"] = check_tests(inst, kg, wt, nodes, [p for p, c in patch.files.items() if c is not None])
    return rep
