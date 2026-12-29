from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from src.kg.graph import CodeKG
from src.kg.impact import ImpactSet

MAX_CALLERS = 8            # caller snippets shown to the agents
WINDOW = 4                 # lines of context around each caller's call site
MAX_SOURCE_LINES = 120     # longer source methods are cut (rare)
TAIL_LINES = 12            # end of the target class, shown verbatim so new methods can be inserted


@dataclass
class Snippet:
    file: str
    start: int
    text: str
    label: str = ""


@dataclass
class Context:
    task_type: str
    description: str
    source: list[Snippet] = field(default_factory=list)
    callers: list[Snippet] = field(default_factory=list)
    target_outline: str = ""
    target_file: str | None = None
    target_tail: Snippet | None = None


def _lines(root: Path, rel: str) -> list[str]:
    try:
        return (root / rel).read_text(errors="replace").splitlines()
    except OSError:
        return []


def _outline(kg: CodeKG, cls: str | None) -> str:
    if not cls:
        return ""
    rows = []
    for nid in kg.methods_in.get(cls, []):
        m = kg.methods[nid]
        mods = " ".join(x for x in m.modifiers if x in ("public", "protected", "private", "static"))
        ret = f"{m.return_type} " if m.return_type else ""
        args = ", ".join(f"{t} {n}" for t, n in zip(m.params, m.param_names))
        rows.append(f"  {mods} {ret}{m.name}({args})  // lines {m.start_line}-{m.end_line}".replace("  ", " ", 1))
    return "\n".join(rows)


def _remap_to_tree(root: Path, rel: str, anchor: str | None, cache: dict) -> str:
    if not anchor or not rel:
        return rel
    key = Path(rel).name
    if key not in cache:
        cache[key] = [str(q.relative_to(root)) for q in root.rglob(key)
                      if "/build/" not in str(q) and "/target/" not in str(q)]
    same = [c for c in cache[key] if _suffix_eq(c, rel)]
    if len(same) <= 1:
        return rel
    def shared(a: str, b: str) -> int:
        n = 0
        for x, y in zip(a.split("/"), b.split("/")):
            if x != y:
                break
            n += 1
        return n
    return max(same, key=lambda c: (shared(c, anchor), c == rel))


def _suffix_eq(a: str, b: str) -> bool:
    """Same file in another tree: the last path parts agree from the source root on
    (`.../java/com/x/A.java` or `.../test/com/x/A.java`)."""
    pa, pb = a.split("/"), b.split("/")
    for k in range(min(len(pa), len(pb)), 2, -1):
        if pa[-k:] == pb[-k:]:
            return k >= 4
    return False


def _locate(root: Path, rel: str, cls: str | None, name: str | None, params: list | None = None):
    from src.kg.java_parser import parse_java
    try:
        jf = parse_java((root / rel).read_text(errors="replace"), rel)
    except OSError:
        return None
    if name is None:
        td = next((x for x in jf.types if x.fqn == cls), None)
        return (td.start_line, td.end_line) if td else None
    ms = [m for m in jf.methods if m.class_fqn == cls and m.name == name]
    if params is not None:
        ms = [m for m in ms if m.params == params] or ms
    return (ms[0].start_line, ms[0].end_line) if ms else None


def build_context(kg: CodeKG, imp: ImpactSet, root: Path, task_type: str, description: str,
                  anchor: str | None = None) -> Context:
    """`anchor` = the task's own file (filePathBefore). In repositories with duplicate source
    trees every shown file is mapped to the copy nearest it, and line ranges are re-located
    in that copy (the two copies are not identical line for line)."""
    ctx = Context(task_type, " ".join(description.split()))
    cache: dict = {}
    remap = lambda f: _remap_to_tree(root, f, anchor, cache)
    src_names = set()
    for n in imp.source_nodes:
        d = kg.g.nodes[n]
        m = kg.methods.get(n)
        f = remap(d["file"])
        start, end = d["start"], d["end"]
        if f != d["file"] and m is not None:
            loc = _locate(root, f, m.class_fqn, m.name, m.params)
            if loc:
                start, end = loc
        if m is not None:
            src_names.add(m.name)
        lines = _lines(root, f)[start - 1:end]
        cut = len(lines) > MAX_SOURCE_LINES
        ctx.source.append(Snippet(f, start, "\n".join(lines[:MAX_SOURCE_LINES]) +
                                  ("\n    // ... (cut)" if cut else ""), d.get("id", n)))
    sources = set(imp.source_nodes)
    shown = 0
    for n, role in sorted(imp.methods.items()):
        if role not in ("caller", "target-caller") or n in sources or shown >= MAX_CALLERS:
            continue
        d = kg.g.nodes[n]
        call_lines = sorted({e.get("line") for _, t, e in kg.g.out_edges(n, data=True)
                             if t in sources and e.get("rel") == "calls" and e.get("line")})
        if not call_lines:
            continue
        f = remap(d["file"])
        lines = _lines(root, f)
        if f != d["file"]:
            m = kg.methods.get(n)
            loc = _locate(root, f, m.class_fqn, m.name, m.params) if m else None
            if not loc:
                continue
            hits = [i + 1 for i in range(loc[0] - 1, min(loc[1], len(lines)))
                    if any(re.search(rf"\b{re.escape(s)}\s*\(", lines[i]) for s in src_names)]
            if not hits:
                continue
            call_lines = hits
        lo = max(1, call_lines[0] - WINDOW)
        hi = min(len(lines), call_lines[-1] + WINDOW)
        ctx.callers.append(Snippet(f, lo, "\n".join(lines[lo - 1:hi]), f"{d.get('id', n)} ({role})"))
        shown += 1
    tnode = f"type:{imp.target.target_class}"
    ctx.target_file = remap(kg.g.nodes[tnode]["file"]) if tnode in kg.g else None
    if ctx.target_file and imp.target.target_class != imp.target.source_class:
        end = kg.g.nodes[tnode]["end"]
        if ctx.target_file != kg.g.nodes[tnode]["file"]:
            loc = _locate(root, ctx.target_file, imp.target.target_class, None)
            end = loc[1] if loc else end
        lines = _lines(root, ctx.target_file)
        lo = max(1, end - TAIL_LINES + 1)
        ctx.target_tail = Snippet(ctx.target_file, lo, "\n".join(lines[lo - 1:end]),
                                  f"end of {imp.target.target_class}")
    if imp.target.target_class and imp.target.target_class not in (imp.target.source_class,):
        ctx.target_outline = _outline(kg, imp.target.target_class)
    return ctx


def _tail(ctx: Context) -> str:
    if not ctx.target_tail:
        return ""
    return "\n\nEnd of the target class (copy SEARCH lines from here to insert a method):\n" + \
        _render_snippets([ctx.target_tail])


def _render_snippets(snips: list[Snippet]) -> str:
    out = []
    for s in snips:
        out.append(f"### {s.file} (from line {s.start}) — {s.label}\n```java\n{s.text}\n```")
    return "\n\n".join(out) or "(none)"



EDIT_FORMAT = """Write every change as one or more edit blocks, exactly in this format:

<<<<<<< SEARCH path/to/File.java
(exact lines copied from the code shown above, including indentation)
=======
(the lines that replace them)
>>>>>>> REPLACE

Rules: copy SEARCH lines ONLY from the code shown above (never from memory); the SEARCH
text must match the file exactly and be unique in it; keep blocks small;
to add a method to a class, SEARCH for a nearby line (such as the class's last closing
brace together with the line before it) and REPLACE it with that line plus the new method.
Output only edit blocks, no explanations."""

TYPE_HINTS = {
    "Extract Method": "Move part of the source method's body into a new method in the same class, and call it from the source method.",
    "Extract And Move Method": "Move part of the source method's body into a new method in the target class, and call it from the source method.",
    "Move Method": "Remove the method from the source class, add it to the target class, and update every caller.",
    "Move And Rename Method": "Like Move Method, but the method gets the new name given in the description; update every caller.",
    "Inline Method": "Replace every call to the method with its body (adapted to the call site), then delete the method.",
    "Move And Inline Method": "Inline the method's body into the target method in the target class, then delete the method.",
}


def planner_prompt(ctx: Context) -> str:
    return f"""You are the Planner in a team that performs a Java refactoring.

Task: {ctx.task_type}
Description: {ctx.description}
What this means: {TYPE_HINTS.get(ctx.task_type, "")}

Source method(s):
{_render_snippets(ctx.source)}

Callers found in the code graph (these may need updating):
{_render_snippets(ctx.callers)}

Target class{f' ({ctx.target_file})' if ctx.target_file else ''} members:
{ctx.target_outline or '(same class as the source, or not yet existing)'}

Return a JSON object only, no prose:
{{"steps": [{{"file": "<path>", "method": "<method to change or create>", "action": "<one sentence>"}}]}}
List every file that must change, the source file first."""


def editor_prompt(ctx: Context, plan: dict) -> str:
    return f"""You are the Editor in a team that performs a Java refactoring. Follow the plan exactly.

Task: {ctx.task_type}
Description: {ctx.description}

Plan:
{json.dumps(plan, indent=1)}

Source method(s):
{_render_snippets(ctx.source)}

Callers:
{_render_snippets(ctx.callers)}

Target class{f' ({ctx.target_file})' if ctx.target_file else ''} members:
{ctx.target_outline or '(same class as the source)'}{_tail(ctx)}

{EDIT_FORMAT}"""


def verifier_prompt(ctx: Context, edits_text: str, failures: list[str]) -> str:
    problems = "\n".join(f"- {r}" for r in failures) or "- none reported by the static checks"
    return f"""You are the Verifier in a team that performs a Java refactoring.

Task: {ctx.task_type}
Description: {ctx.description}

Proposed edits:
{edits_text}

Automatic checks (parse, AST rules, code-graph dangling calls) reported:
{problems}

Code available for SEARCH lines:
{_render_snippets(ctx.source + ctx.callers)}{_tail(ctx)}

If the edits fully perform the refactoring and the checks report nothing, answer exactly: ACCEPT
Otherwise answer with corrected edit blocks only (same format as the proposal), fixing every reported problem.

{EDIT_FORMAT}"""


def single_prompt(ctx: Context) -> str:
    return f"""Perform this Java refactoring.

Task: {ctx.task_type}
Description: {ctx.description}
What this means: {TYPE_HINTS.get(ctx.task_type, "")}

Source method(s):
{_render_snippets(ctx.source)}

Callers found in the code graph:
{_render_snippets(ctx.callers)}

Target class{f' ({ctx.target_file})' if ctx.target_file else ''} members:
{ctx.target_outline or '(same class as the source, or not yet existing)'}{_tail(ctx)}

{EDIT_FORMAT}"""

@dataclass
class Edit:
    path: str
    search: str
    replace: str


_BLOCK = re.compile(r"<{5,9} ?SEARCH[ \t]*([^\n]*)\n(.*?)\n?={5,9}[ \t]*\n(.*?)\n?>{5,9} ?REPLACE", re.S)
_THINK = re.compile(r"<think>.*?</think>", re.S)


def parse_plan(text: str) -> dict | None:
    text = _THINK.sub("", text)
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        plan = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return plan if isinstance(plan.get("steps"), list) else None


def parse_edits(text: str) -> list[Edit]:
    text = _THINK.sub("", text)
    out = []
    for p, s, r in _BLOCK.findall(text):
        p = p.strip().strip("`")
        if p and not re.fullmatch(r"[\w./\\$-]+", p):
            s, p = p + ("\n" + s if s else ""), ""
        out.append(Edit(p, s, r))
    return out


def is_accept(text: str) -> bool:
    return _THINK.sub("", text).strip().upper().startswith("ACCEPT")


def context_files(ctx: "Context") -> list[str]:
    seen = [s.file for s in ctx.source + ctx.callers]
    if ctx.target_file:
        seen.append(ctx.target_file)
    return list(dict.fromkeys(seen))


def _resolve(root: Path, e: "Edit", candidates: list[str], files: dict[str, str]) -> str | None:
    if e.path and (e.path in files or (root / e.path).is_file()):
        return e.path
    pool = list(dict.fromkeys(list(files) + candidates))
    if e.path:
        name = e.path.replace("\\", "/")
        if name.endswith(".java") and "/" not in name:
            name = name[:-5].replace(".", "/") + ".java"
        hits = [c for c in pool if c.endswith(name) or c.endswith("/" + Path(name).name)]
        if len(hits) == 1:
            return hits[0]
    if e.search.strip():
        hits = []
        for c in pool:
            text = files.get(c)
            if text is None:
                p = root / c
                text = p.read_text(errors="replace") if p.is_file() else ""
            if text.count(e.search) == 1:
                hits.append(c)
        if len(hits) == 1:
            return hits[0]
    return None


def apply_edits(root: Path, edits: list[Edit], base: dict[str, str] | None = None,
                candidates: list[str] | None = None) -> tuple[dict[str, str], list[str]]:
    files = dict(base or {})
    problems = []
    for e in edits:
        if e.path and not (root / e.path).resolve().is_relative_to(root.resolve()):
            problems.append(f"{e.path}: outside the repository")
            continue
        path = _resolve(root, e, candidates or [], files)
        if path is None:
            if e.path and e.search.strip() == "":
                files[e.path] = e.replace + "\n"
                continue
            problems.append(f"{e.path or '(no path)'}: could not tell which file this edit is for")
            continue
        if path not in files:
            files[path] = (root / path).read_text(errors="replace")
        cur = files[path]
        n = cur.count(e.search)
        if n == 1:
            files[path] = cur.replace(e.search, e.replace, 1)
            continue
        if n == 0:
            norm = lambda s: "\n".join(l.rstrip() for l in s.splitlines())
            nc, ns = norm(cur), norm(e.search)
            if ns and nc.count(ns) == 1:
                files[path] = nc.replace(ns, e.replace, 1) + ("\n" if cur.endswith("\n") else "")
                continue
        problems.append(f"{path}: SEARCH text found {n} times (must be exactly once)")
    return files, problems
