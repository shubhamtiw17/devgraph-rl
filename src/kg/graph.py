from __future__ import annotations

import gzip
import pickle
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx

from src.kg.java_parser import JavaFile, Method, TypeDecl, parse_java

SKIP_DIR_PARTS = {".git", "target", "build", "out", "node_modules", ".gradle", ".idea"}
SKIP_PATH_MARKERS = ("src/test/resources", "src/it/resources", "/resources/")

_GENERIC = re.compile(r"<.*>")


def _bare_type(t: str) -> str:
    t = _GENERIC.sub("", t).replace("...", "").replace("[]", "").strip()
    t = t.removeprefix("final ").strip()
    return t.split()[-1] if t else t


def java_files(root: Path) -> list[Path]:
    out = []
    for p in root.rglob("*.java"):
        parts = p.relative_to(root).parts[:-1]
        rel = p.relative_to(root).as_posix()
        outside_src = parts[: parts.index("src")] if "src" in parts else parts
        if SKIP_DIR_PARTS & set(outside_src) or ".git" in parts:
            continue
        if any(m in f"/{rel}" for m in SKIP_PATH_MARKERS):
            continue
        out.append(p)
    return sorted(out)


@dataclass
class _Ctx:
    td: TypeDecl
    file: JavaFile
    outer: list[str] = field(default_factory=list)   # enclosing type fqns, innermost first


@dataclass
class KGStats:
    files: int = 0
    parse_errors: int = 0
    types: int = 0
    methods: int = 0
    tests: int = 0
    calls_total: int = 0
    calls_exact: int = 0
    calls_name: int = 0
    calls_repo_named: int = 0     # calls whose name exists among repo methods
    calls_external: int = 0       # receiver typed outside the repo (JDK, libraries)
    seconds: float = 0.0

    @property
    def repo_resolution(self) -> float:
        denom = self.calls_repo_named - self.calls_external
        return (self.calls_exact + self.calls_name) / denom if denom > 0 else 1.0


class CodeKG:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.g = nx.MultiDiGraph()
        self.stats = KGStats()
        self.types: dict[str, _Ctx] = {}                       # fqn -> ctx
        self.by_simple: dict[str, list[str]] = defaultdict(list)
        self.methods: dict[str, Method] = {}                   # node id -> Method
        self.methods_in: dict[str, list[str]] = defaultdict(list)   # type fqn -> method node ids
        self.by_method_id: dict[str, list[str]] = defaultdict(list) # pkg.C#m -> node ids
        self.names: set[str] = set()
        self.file_of: dict[str, str] = {}                      # node id -> relative path

    def find_methods(self, method_id: str) -> list[str]:
        return list(self.by_method_id.get(method_id, []))

    def _rel(self, n: str, rel: str, out: bool) -> list[str]:
        edges = self.g.out_edges(n, data=True) if out else self.g.in_edges(n, data=True)
        return sorted({(v if out else u) for u, v, d in edges if d["rel"] == rel})

    def callers(self, n: str) -> list[str]:
        return self._rel(n, "calls", out=False)

    def callees(self, n: str) -> list[str]:
        return self._rel(n, "calls", out=True)

    def overridden(self, n: str) -> list[str]:
        out, stack = [], [n]
        while stack:
            cur = stack.pop()
            for _, v, d in self.g.out_edges(cur, data=True):
                if d["rel"] == "overrides" and v not in out:
                    out.append(v)
                    stack.append(v)
        return out

    def tests_with_distance(self, n: str, depth: int = 6, allow_name: bool = False) -> list[tuple[str, int]]:
        found: dict[str, int] = {}
        start = {n, *self.overridden(n)}
        frontier, seen = set(start), set(start)
        for hop in range(1, depth + 1):
            nxt = set()
            for mnode in frontier:
                for u, _, d in self.g.in_edges(mnode, data=True):
                    if d["rel"] not in ("calls", "tests") or u in seen:
                        continue
                    if d.get("conf") == "name" and not allow_name:
                        continue
                    seen.add(u)
                    if self.g.nodes[u].get("is_test"):
                        found.setdefault(u, hop)
                    else:
                        nxt.add(u)
                        nxt.update(o for o in self.overridden(u) if o not in seen)
            seen |= nxt
            frontier = nxt
            if not frontier:
                break
        return sorted(found.items(), key=lambda x: (x[1], x[0]))

    def tests_for(self, n: str, depth: int = 6, allow_name: bool = False) -> list[str]:
        return [t for t, _ in self.tests_with_distance(n, depth, allow_name)]

    TEST_SUFFIXES = ("TestCase", "Tests", "Test", "IT")

    def tests_by_convention(self, n: str) -> list[str]:
        fqn = self.g.nodes[n]["class_fqn"]
        top = fqn
        while top.rsplit(".", 1)[0] in self.types:             # strip nested classes
            top = top.rsplit(".", 1)[0]
        pkg, simple = (top.rsplit(".", 1) if "." in top else ("", top))
        exact = {f"{simple}Test", f"{simple}Tests", f"Test{simple}", f"{simple}IT", f"{simple}TestCase"}
        classes = {tf for name in exact for tf in self.by_simple.get(name, [])}
        if not classes:
            for tf, ctx in self.types.items():
                if ctx.file.package != pkg or tf == top:
                    continue
                stem = ctx.td.name
                for suf in self.TEST_SUFFIXES:
                    if stem.endswith(suf) and len(stem) > len(suf):
                        stem = stem[: -len(suf)]
                        break
                else:
                    continue
                if len(stem) >= 5 and (simple.startswith(stem) or stem.startswith(simple)):
                    classes.add(tf)
        out = [mid for tf in classes for mid in self.methods_in.get(tf, []) if self.methods[mid].is_test]
        return sorted(set(out))

    def relevant_tests(self, n: str) -> tuple[list[str], str]:
        t = self.tests_for(n)
        if t:
            return t, "graph"
        t = self.tests_by_convention(n)
        if t:
            return t, "convention"
        t = self.tests_for(n, allow_name=True)
        return (t, "graph-name") if t else ([], "none")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path: Path) -> "CodeKG":
        with gzip.open(path, "rb") as f:
            return pickle.load(f)

    def resolve_type(self, name: str, ctx: _Ctx) -> str | None:
        t = _bare_type(name)
        if not t:
            return None
        if t in self.types:      
            return t
        head, _, rest = t.partition(".")    
        for scope in [ctx.td.fqn, *ctx.outer]: 
            cand = f"{scope}.{t}"
            if cand in self.types:
                return cand
        pkg, imports = ctx.file.package, ctx.file.imports
        for imp in imports:                                   
            if imp.startswith("static "):
                continue
            if imp.endswith(f".{head}") and not imp.endswith(".*"):
                cand = imp if not rest else f"{imp}.{rest}"
                if cand in self.types:
                    return cand
        cand = f"{pkg}.{t}" if pkg else t                     
        if cand in self.types:
            return cand
        for imp in imports:                                
            if imp.endswith(".*") and not imp.startswith("static "):
                cand = f"{imp[:-2]}.{t}"
                if cand in self.types:
                    return cand
        hits = self.by_simple.get(t.split(".")[-1], [])  
        return hits[0] if len(hits) == 1 else None

    def supertypes(self, fqn: str) -> list[str]:
        out, queue, seen = [], [fqn], {fqn}
        while queue:
            cur = queue.pop(0)
            for _, v, d in self.g.out_edges(f"type:{cur}", data=True):
                if d["rel"] in ("extends", "implements"):
                    s = v.removeprefix("type:")
                    if s not in seen:
                        seen.add(s)
                        out.append(s)
                        queue.append(s)
        return out

    @staticmethod
    def _arity_ok(m: Method, n_args: int) -> bool:
        if n_args < 0:                              
            return True
        if m.params and m.params[-1].endswith("..."):
            return n_args >= len(m.params) - 1
        return n_args == len(m.params)

    def _lookup(self, type_fqns: list[str], name: str, n_args: int, ctor: bool = False) -> list[str]:
        for t in type_fqns:                                    # nearest type with a match wins
            hits = [mid for mid in self.methods_in.get(t, [])
                    if self.methods[mid].name == name and self.methods[mid].is_constructor == ctor
                    and self._arity_ok(self.methods[mid], n_args)]
            if hits:
                return hits
        return []

    def _var_type(self, var: str, m: Method, ctx: _Ctx, depth: int) -> tuple[str | None, _Ctx]:
        if var in m.param_names:
            return m.params[m.param_names.index(var)], ctx
        if var in m.locals:
            if m.locals[var] == "var" and var in m.local_inits:
                return self._return_type(m, m.local_inits[var], ctx, depth)
            return m.locals[var], ctx
        for t in [ctx.td.fqn, *self.supertypes(ctx.td.fqn), *ctx.outer]:
            c = self.types.get(t)
            if c:
                for ftype, fname in c.td.fields:
                    if fname == var:
                        return ftype, c
        return None, ctx

    def _return_type(self, m: Method, call, ctx: _Ctx, depth: int) -> tuple[str | None, _Ctx]:
        if depth > 3:
            return None, ctx
        if call.name == "<init>" and call.receiver not in (None, "this", "super"):
            t = self.resolve_type(call.receiver, ctx)
            return (t, self.types[t]) if t else (None, ctx)
        targets, _ = self._resolve_call(m, call, ctx, depth + 1)
        if not targets:
            return None, ctx
        tm = self.methods[targets[0]]
        tctx = self.types[tm.class_fqn]
        if tm.is_constructor:
            return tm.class_fqn, tctx
        rt = tm.return_type
        return (rt, tctx) if rt and rt != "void" else (None, ctx)

    def _static_import_targets(self, call, ctx: _Ctx) -> list[str]:
        for imp in ctx.file.imports:
            if not imp.startswith("static "):
                continue
            body = imp.removeprefix("static ").strip()
            if body.endswith(f".{call.name}"):
                owner = body.rsplit(".", 1)[0]
            elif body.endswith(".*"):
                owner = body[:-2]
            else:
                continue
            if owner in self.types:
                hits = self._lookup([owner, *self.supertypes(owner)], call.name, call.n_args)
                if hits:
                    return hits
        return []

    def _resolve_call(self, m: Method, call, ctx: _Ctx, depth: int = 0) -> tuple[list[str], str | None]:
        fqn = ctx.td.fqn
        if call.name == "<init>":
            recv = call.receiver or ""
            if recv == "this":
                targets = [fqn]
            elif recv == "super":
                targets = self.supertypes(fqn)[:1]
            else:
                t = self.resolve_type(recv, ctx)
                targets = [t] if t else []
            if not targets:
                return [], None
            return self._lookup(targets, self.types[targets[0]].td.name, call.n_args, ctor=True), "exact"
        recv = call.receiver
        if recv is None or recv == "this":
            scopes = [fqn, *self.supertypes(fqn)]
            for o in ctx.outer:
                scopes += [o, *self.supertypes(o)]
            hits = self._lookup(scopes, call.name, call.n_args)
            if not hits and recv is None:
                hits = self._static_import_targets(call, ctx)
            return hits, "exact"
        if recv == "super":
            return self._lookup(self.supertypes(fqn), call.name, call.n_args), "exact"
        if call.inner is not None:                     
            rt, rctx = self._return_type(m, call.inner, ctx, depth)
            t = self.resolve_type(rt, rctx) if rt else None
            if t:
                return self._lookup([t, *self.supertypes(t)], call.name, call.n_args), "exact"
            return [], None
        var = recv.removeprefix("this.")
        if re.fullmatch(r"[A-Za-z_$][\w$]*", var):
            vt, vctx = self._var_type(var, m, ctx, depth)
            t = self.resolve_type(vt, vctx) if vt else self.resolve_type(var, ctx)
            if t:
                return self._lookup([t, *self.supertypes(t)], call.name, call.n_args), "exact"
            if (vt and vt != "var") or var[:1].isupper():
                return [], "external"  
        elif re.fullmatch(r"[\w$.]+", recv):                  
            t = self.resolve_type(recv, ctx)
            if t:
                return self._lookup([t, *self.supertypes(t)], call.name, call.n_args), "exact"
            if recv.split(".")[-1][:1].isupper():
                return [], "external"
        return [], None

    def build(self) -> "CodeKG":
        t0 = time.time()
        files: list[tuple[str, JavaFile]] = []
        for p in java_files(self.root):
            rel = p.relative_to(self.root).as_posix()
            try:
                jf = parse_java(p.read_text(encoding="utf-8", errors="replace"), rel)
            except Exception:
                self.stats.parse_errors += 1
                continue
            self.stats.parse_errors += jf.has_errors
            files.append((rel, jf))
        self.stats.files = len(files)

        for rel, jf in files:
            fqns = {t.fqn for t in jf.types}
            for td in jf.types:
                outer, cur = [], td.fqn
                while "." in cur:
                    cur = cur.rsplit(".", 1)[0]
                    if cur in fqns:
                        outer.append(cur)
                if td.fqn in self.types:
                    continue
                self.types[td.fqn] = _Ctx(td, jf, outer)
                self.by_simple[td.name].append(td.fqn)
                self.g.add_node(f"type:{td.fqn}", kind="type", type_kind=td.kind, file=rel,
                                start=td.start_line, end=td.end_line)
                if outer:
                    self.g.add_edge(f"type:{outer[0]}", f"type:{td.fqn}", rel="nests")
            for m in jf.methods:
                if self.types.get(m.class_fqn) is None or self.types[m.class_fqn].file is not jf:
                    continue
                nid = f"method:{m.signature}"
                if nid in self.methods:
                    continue
                self.methods[nid] = m
                self.methods_in[m.class_fqn].append(nid)
                self.by_method_id[m.id].append(nid)
                self.names.add(m.name)
                self.file_of[nid] = rel
                self.g.add_node(nid, kind="method", id=m.id, name=m.name, class_fqn=m.class_fqn,
                                file=rel, start=m.start_line, end=m.end_line, is_test=m.is_test,
                                is_constructor=m.is_constructor, n_params=len(m.params),
                                varargs=bool(m.params and m.params[-1].endswith("...")))
                self.g.add_edge(f"type:{m.class_fqn}", nid, rel="contains")
        self.stats.types = len(self.types)
        self.stats.methods = len(self.methods)
        self.stats.tests = sum(m.is_test for m in self.methods.values())

        for fqn, ctx in self.types.items():
            for rel, names in (("extends", [ctx.td.superclass] if ctx.td.superclass else []),
                               ("implements", ctx.td.interfaces)):
                for n in names:
                    s = self.resolve_type(n, ctx)
                    if s and s != fqn:
                        self.g.add_edge(f"type:{fqn}", f"type:{s}", rel=rel)

        for fqn in self.types:
            sups = self.supertypes(fqn)
            if not sups:
                continue
            for mid in self.methods_in.get(fqn, []):
                m = self.methods[mid]
                if m.is_constructor or "static" in m.modifiers:
                    continue
                for s in sups:
                    hit = [o for o in self.methods_in.get(s, [])
                           if self.methods[o].name == m.name and len(self.methods[o].params) == len(m.params)]
                    if hit:
                        self.g.add_edge(mid, hit[0], rel="overrides")
                        break

        unique_by_name: dict[str, list[str]] = defaultdict(list)
        for mid, m in self.methods.items():
            if not m.is_constructor:
                unique_by_name[m.name].append(mid)
        for mid, m in self.methods.items():
            ctx = self.types[m.class_fqn]
            for call in m.calls:
                self.stats.calls_total += 1
                in_repo_name = call.name in self.names or call.name == "<init>"
                if in_repo_name:
                    self.stats.calls_repo_named += 1
                targets, conf = self._resolve_call(m, call, ctx)
                if conf == "external":
                    if in_repo_name:
                        self.stats.calls_external += 1
                    continue
                if not targets and call.name != "<init>" and call.name in unique_by_name:
                    cands = [c for c in unique_by_name[call.name] if self._arity_ok(self.methods[c], call.n_args)]
                    if len(cands) == 1:
                        targets, conf = cands, "name"
                if not targets:
                    continue
                if conf == "exact":
                    self.stats.calls_exact += 1
                else:
                    self.stats.calls_name += 1
                for t in targets:
                    self.g.add_edge(mid, t, rel="calls", conf=conf, line=call.line)
                    if m.is_test and not self.methods[t].is_test:
                        self.g.add_edge(mid, t, rel="tests", conf=conf)
        self.stats.seconds = round(time.time() - t0, 2)
        return self


def build_kg(root: str | Path) -> CodeKG:
    return CodeKG(Path(root)).build()